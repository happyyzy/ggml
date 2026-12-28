#include "htp-ctx.h"
#include "htp-tensor.h"
#include "hmx-fa-kernels.h"
#include "hvx-reduce.h"
#include "hvx-norm.h"
#include "hvx-rope.h"
#include "hex-dma.h"
#include <math.h>
#include <string.h>

// Video tiles hold 4x4x4 tokens. Work one head at a time; KV banks stay
// resident while the same set of keys is visited by all query tiles.
enum { BLOCK = 64, DIM = 128, TILE = 1024, ROW = BLOCK * DIM, BANK = 132, BATCH = 7, PAIRS = 144 };
struct vsa {
    struct htp_ops_context * op;
    unsigned head, blocks, prefix, keep, tiles, base, size;
    float epsilon;
    const int * order;
    uint16_t * valid;
    uint32_t * select;
    __fp16 * q;
    __fp16 * k;
    float * partial;
    __fp16 * unit;
    __fp16 * scale;
    __fp16 * bank;
    float * mean;
    float * coarse;
    __fp16 * maxima;
    float * sums;
    void * temp;
};

static inline const void * vsa_row(struct vsa * a, int j, int r) {
    const struct htp_tensor * x = a->op->src[j];
    return (const uint8_t *) x->data + r * x->nb[1] + a->head * x->nb[2];
}

static inline void vsa_prefetch(struct vsa * a, int j, int r) {
    const uint32_t bytes = DIM * a->op->src[j]->nb[0];
    hex_l2fetch(vsa_row(a, j, r), bytes, bytes, 1);
}

static inline void vsa_read(HVX_Vector x[4], const struct htp_tensor * src, const void * ptr) {
    if (src->type == HTP_TYPE_F16) {
        const HVX_UVector * p = ptr;
        for (int i = 0; i < 2; i++) {
            HVX_VectorPair v = hvx_vec_f16_to_f32(p[i]);
            x[2 * i] = Q6_V_lo_W(v);
            x[2 * i + 1] = Q6_V_hi_W(v);
        }
    } else {
        const HVX_UVector * p = ptr;
        for (int i = 0; i < 4; i++) x[i] = p[i];
    }
}

static void vsa_pack(unsigned nth, unsigned ith, void * data) {
    struct vsa * a = data;
    __fp16 * work = (__fp16 *) a->temp + ith * 3 * ROW;
    dma_queue * q = a->op->ctx->dma[ith];
    unsigned slot = 0;
    const HVX_Vector zero = Q6_V_vzero();
    for (unsigned b = ith; b < a->blocks; b += nth) {
        const int * idx = a->order + b * BLOCK;
        int n = a->valid[b];
        HVX_Vector inv = hvx_vec_splat_f32(1.f / n);
        for (int j = 0; j < 3; j++) {
            HVX_Vector sum[4] = { zero, zero, zero, zero };
            for (int i = 0; i < BLOCK; ++i) {
                HVX_Vector x[4] = { zero, zero, zero, zero };
                if (i < n) {
                    const void * p = vsa_row(a, j, idx[i]);
                    if (i + 8 < n)
                        vsa_prefetch(a, j, idx[i + 8]);
                    vsa_read(x, a->op->src[j], p);
                    if (j < 2 && a->op->src[8]) {
                        // Normalize and rotate at packing time, without full-length FP32 Q/K buffers.
                        const struct htp_tensor * pe = a->op->src[8];
                        const float * theta = (const float *) pe->data + (size_t) idx[i] * 4 * pe->ne[2];
                        if (i + 8 < n)
                            hex_l2fetch((const float *) pe->data + (size_t) idx[i + 8] * 4 * pe->ne[2], pe->nb[3], pe->nb[3], 1);
                        float norm[DIM] __attribute__((aligned(128)));
                        hvx_fast_rms_norm_mul_f32((const uint8_t *) x, (const uint8_t *) a->op->src[6 + j]->data,
                                                  (uint8_t *) norm, DIM, a->epsilon);
                        hvx_rope_neox_f32((float *) x, norm, theta, DIM, pe->ne[2]);
                    }
                    for (int d = 0; d < 4; d++) {
                        sum[d] = hvx_vec_add_f32_f32(sum[d], x[d]);
                    }
                }
                HVX_Vector * tmp = (HVX_Vector *) (work + i * DIM);
                tmp[0] = hvx_vec_f32_to_f16(x[0], x[1]);
                tmp[1] = hvx_vec_f32_to_f16(x[2], x[3]);
            }
            HVX_Vector * y = (HVX_Vector *) (a->mean + (j * a->tiles + b) * DIM);
            for (int d = 0; d < 4; ++d)
                y[d] = hvx_vec_mul_f32_f32(sum[d], inv);
            __fp16 * block = work + (1 + slot) * ROW;
            slot ^= 1;
            if (j == 0) {
                struct fastdiv_values div = init_fastdiv_values(1);
                hmx_fa_q_prep_fp16_d2(block, (const uint8_t *) work, 0, BLOCK, BLOCK, DIM, 1, BLOCK, &div, false);
            } else if (j == 1) {
                hmx_interleave_rows_to_tiles(block, work, BLOCK, DIM, DIM, 0, BLOCK);
                (void) *(const volatile HVX_Vector *) block;
            } else {
                hmx_interleave_cols_to_tiles(block, work, BLOCK, DIM, DIM, 2, 0, BLOCK);
            }
            __fp16 * dst = j == 0 ? a->q + b * ROW : a->k + b * 2 * ROW + (j - 1) * ROW;
            asm volatile("syncht" ::: "memory");
            dma_queue_flush(q);
            dma_queue_push_single_1d(q, dma_make_ptr(dst, block), ROW * 2);
        }
    }
    dma_queue_flush(q);
}

struct pool_job {
    __fp16 * q;
    __fp16 * k;
    __fp16 * s;
    __fp16 * scale;
    int rows;
};
static void vsa_scores(void * data) {
    const struct pool_job * p = data;
    asm volatile(HMX_SET_BIAS("%0")::"r"(p->scale));
    for (int i = 0; i < p->rows; ++i)
        for (int j = 0; j < p->rows; ++j)
            hmx_fa_qk_dot_tile(p->q + i * 4096, p->k + j * 4096, p->s + (i * p->rows + j) * TILE, 4);
}

// Select by radix on the monotonic representation of a half, then emit a
// bitset. Ties at the threshold are taken in order up to the exact budget.
static void vsa_choose(struct vsa * a, unsigned b, const __fp16 * row, uint16_t * keys) {
    uint32_t * bits = a->select + b * (a->tiles / 32);
    if (b < a->prefix) {
        memset(bits, 0xff, a->tiles / 8);
        return;
    }
    uint16_t hist[256] = { 0 };
    for (unsigned i = a->prefix; i < a->blocks; ++i) {
        uint16_t u;
        memcpy(&u, row + i, 2);
        keys[i] = u ^ ((u & 0x8000) ? 0xffff : 0x8000);
        ++hist[keys[i] >> 8];
    }
    unsigned top = a->keep;
    int hi = 255, lo = 255;
    while (hist[hi] < top)
        top -= hist[hi--];
    memset(hist, 0, sizeof(hist));
    for (unsigned i = a->prefix; i < a->blocks; ++i)
        if ((keys[i] >> 8) == hi)
            ++hist[keys[i] & 255];
    while (hist[lo] < top)
        top -= hist[lo--];
    int cutoff = (hi << 8) | lo;
    memset(bits, 0, a->tiles / 8);
    // Re-evaluate only near-tied candidates in FP32. Rounding the pooled
    // logits to FP16 can otherwise swap an entire 64-token block at the cut.
    unsigned left = a->keep, tied = 0;
    for (unsigned i = 0; i < a->blocks; ++i) {
        if (i < a->prefix || keys[i] > cutoff + 4) {
            bits[i / 32] |= 1u << (i % 32);
            if (i >= a->prefix)
                --left;
        } else if (keys[i] + 4 >= cutoff) {
            keys[tied++] = i;
        }
    }
    if (tied > left) {
        float exact[1024];
        const HVX_Vector * q = (const HVX_Vector *) (a->mean + b * DIM);
        for (unsigned j = 0; j < tied; j++) {
            const HVX_Vector * k = (const HVX_Vector *) (a->mean + (a->tiles + keys[j]) * DIM);
            HVX_Vector sum = Q6_V_vzero();
            for (unsigned d = 0; d < 4; d++)
                sum = hvx_vec_add_f32_f32(sum, hvx_vec_mul_f32_f32(q[d], k[d]));
            sum = hvx_vec_reduce_sum_f32(sum);
            uint32_t bits32 = Q6_R_vextract_VR(sum, 0);
            memcpy(&exact[j], &bits32, sizeof(float));
        }
        for (unsigned j = 0; j < left; j++) {
            unsigned best = j;
            for (unsigned k = j + 1; k < tied; k++)
                if (exact[k] > exact[best])
                    best = k;
            uint16_t index = keys[best];
            keys[best] = keys[j];
            keys[j] = index;
            exact[best] = exact[j];
        }
    }
    for (unsigned i = 0; i < left; i++)
        bits[keys[i] / 32] |= 1u << (keys[i] % 32);
}

static void vsa_pool(unsigned nth, unsigned ith, void * data) {
    struct vsa * a = data;
    unsigned t = a->tiles;
    __fp16 * scores = (__fp16 *) a->temp;
    __fp16 row[1024] __attribute__((aligned(128)));
    uint16_t keys[1024];
    for (unsigned b = ith; b < a->blocks; b += nth) {
        const __fp16 * s = scores + (b / 32) * 32 * t + (b % 32) / 2 * 64;
        HVX_Vector maximum = Q6_Vh_vsplat_R(0xfbff);
        for (unsigned i = 0; i < t; i += 64) {
            HVX_VectorPair pair = Q6_W_vdeal_VVR(hvx_vmem(s + (i / 32 + 1) * TILE), hvx_vmem(s + (i / 32) * TILE), -2);
            HVX_Vector v = (b & 1) ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair);
            if (i + 64 > a->blocks)
                v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2 * (a->blocks - i)), v, Q6_Vh_vsplat_R(0xfbff));
            hvx_vmem(row + i) = v;
            maximum = Q6_Vhf_vmax_VhfVhf(maximum, v);
        }
        vsa_choose(a, b, row, keys);
        maximum = hvx_vec_reduce_max_f16(maximum);
        HVX_Vector sum[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
        float den = 0;
        for (unsigned i = 0; i < t; i += 64) {
            HVX_Vector p = fa_exp2(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(hvx_vmem(row + i), maximum)));
            // Widen a whole vector before the per-key reduction.
            HVX_VectorPair wv = hvx_vec_f16_to_f32(p);
            float weights[64] __attribute__((aligned(128)));
            hvx_vmem(weights) = Q6_V_lo_W(wv);
            hvx_vmem(weights + 32) = Q6_V_hi_W(wv);
            unsigned len = hex_smin(64, a->blocks - i);
            const HVX_Vector * v = (const HVX_Vector *) (a->mean + (2 * t + i) * DIM);
#pragma unroll(2)
            for (unsigned k = 0; k < len; ++k) {
                float f = weights[k];
                den += f;
                HVX_Vector w = hvx_vec_splat_f32(f);
                for (int j = 0; j < 4; ++j)
                    sum[j] = hvx_vec_add_f32_f32(sum[j], hvx_vec_mul_f32_f32(v[4 * k + j], w));
            }
        }
        HVX_Vector inv = hvx_vec_splat_f32(1.f / den);
        for (int j = 0; j < 4; ++j)
            hvx_vmem(a->coarse + b * DIM + 32 * j) = hvx_vec_mul_f32_f32(sum[j], inv);
    }
}

// A compact list per query permits variable work for text, edge tiles
// and video. K and V are each packed only once per head.
struct vsa_batch {
    struct vsa * a;
    unsigned start, count;
    uint16_t off[BATCH + 1];
    uint16_t col[PAIRS];
    uint16_t tail[PAIRS];
    __fp16 * q;
    __fp16 * score;
    __fp16 * out;
    float * prior;
    float decay[BATCH * BLOCK];
};

// Prepare the next query list and fetch Q on the HMX queue while HVX
// processes the preceding batch. The caller consumes b->count after the queue pop.
static void vsa_qk(void * data) {
    struct vsa_batch * b = data;
    struct vsa * a = b->a;
    unsigned q = b->start;
    dma_queue * dma = a->op->ctx->dma[0];
    b->off[0] = 0;
    unsigned n = 0;
    for (b->count = 0; q < a->blocks && b->count < BATCH; ++q, ++b->count) {
        const uint32_t * bits = a->select + q * (a->tiles / 32);

        for (unsigned w = a->base & ~31u; w < a->base + a->size && n < PAIRS; w += 32) {
            unsigned v = bits[w / 32];
            if (w < a->base)
                v &= ~0u << (a->base - w);
            if (w + 32 > a->base + a->size)
                v &= (1u << (a->base + a->size - w)) - 1;
            while (v && n < PAIRS) {
                unsigned k = w + __builtin_ctz(v);
                v &= v - 1;
                b->col[n] = k - a->base;
                b->tail[n++] = a->valid[k];
            }
        }
        if (n == PAIRS && b->count)
            break;
        b->off[b->count + 1] = n;
    }

    dma_queue_push_single_1d(dma, dma_make_ptr(b->q, a->q + b->start * ROW), b->count * ROW * 2);
    dma_queue_flush(dma);

    asm volatile(HMX_SET_BIAS("%0")::"r"(b->a->scale));
    for (unsigned j = 0; j < b->count; j++) {
        __fp16 * s = b->score + b->off[j] * 4096;
        for (int i = 0; i * 32 < b->a->valid[b->start + j]; ++i) {
            __fp16 * q = b->q + j * ROW + i * 4096;
            for (unsigned k = b->off[j]; k < b->off[j + 1]; k++) {
                __fp16 * key = b->a->bank + b->col[k] * 2 * ROW;
                hmx_fa_qk_dot_tile(q, key, s, 4);
                if (b->tail[k] > 32) {
                    hmx_fa_qk_dot_tile(q, key + 4096, s + TILE, 4);
                }
                s += 2 * TILE;
            }
        }
    }
}

static void vsa_pv(void * data) {
    struct vsa_batch * b = data;
    dma_queue * dma = b->a->op->ctx->dma[0];
    // Fetch the previous KV bank's partial result in parallel with P x V.
    if (b->a->base)
        dma_queue_push_single_1d(dma, dma_make_ptr(b->prior, b->a->partial + b->start * ROW),
                                 b->count * ROW * sizeof(float));
    asm volatile(HMX_SET_BIAS("%0")::"r"(b->a->unit));
    for (unsigned j = 0; j < b->count; j++) {
        const int nk = b->off[j + 1] - b->off[j];
        const __fp16 * s = b->score + b->off[j] * 4096;
        for (int i = 0; i * 32 < b->a->valid[b->start + j]; i++, s += nk * 2 * TILE) {
            for (int d = 0; d < 4; ++d) {
                const __fp16 * v = b->a->bank + ROW + d * 2 * TILE;
                const __fp16 * p = s;
                asm volatile(HMX_CLRACC_F16());
                for (unsigned k = b->off[j]; k < b->off[j + 1]; ++k) {
                    const __fp16 * value = v + b->col[k] * 2 * ROW;
                    unsigned range = b->tail[k] > 32 ? 4095 : 2047;
                    asm volatile(HMX_LOAD_MPY_DEEP_F16("%0", "%1", "%2")::"r"(p), "r"(value), "r"(range));
                    p += 2 * TILE;
                }
                __fp16 * out = b->out + j * ROW + (i * 4 + d) * TILE;
                asm volatile(HMX_STORE_AFTER_F16("%0", "%1")::"r"(out), "r"(0) : "memory");
            }
        }
    }
    if (b->a->base)
        dma_queue_flush(dma);
}

static inline float vsa_lane(HVX_Vector x, int i) {
    uint32_t bits = Q6_R_vextract_VR(x, 4 * i);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
static inline void vsa_softmax(struct vsa_batch * b, unsigned j, unsigned pair) {
    struct vsa * a = b->a;
    if (2 * pair >= a->valid[b->start + j]) {
        return;
    }
    const unsigned start = b->off[j], nk = b->off[j + 1] - start;
    const unsigned r = (b->start + j) * BLOCK + 2 * pair;
    HVX_Vector * s = (HVX_Vector *) (b->score + start * 4096 + (pair / 16) * nk * 2 * TILE) + (pair % 16);
    const HVX_Vector low = Q6_Vh_vsplat_R(0xfbff);
    uint32_t prev = 0xfbfffbffu;
    if (a->base)
        memcpy(&prev, a->maxima + r, 4);
    HVX_Vector old = Q6_V_vsplat_R(prev);
    HVX_Vector m0 = old, m1 = old;
#pragma unroll(2)
    for (unsigned k = 0; k < nk; k++) {
        int n = b->tail[start + k];
        HVX_Vector v0 = s[k * 32];
        if (n < 32) {
            v0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(n * 4), v0, low);
            s[k * 32] = v0;
        }
        HVX_Vector v1 = n <= 32 ? low : s[k * 32 + 16];
        if (n < BLOCK) {
            v1 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(n * 4), v1, low);
            s[k * 32 + 16] = v1;
        }
        m0 = Q6_Vhf_vmax_VhfVhf(m0, v0);
        m1 = Q6_Vhf_vmax_VhfVhf(m1, v1);
    }
    HVX_Vector m = Q6_Vhf_vmax_VhfVhf(m0, m1);
#pragma unroll
    for (int shift = 64; shift >= 4; shift >>= 1)
        m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, shift));
    HVX_Vector sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero();
#pragma unroll(4)
    for (unsigned k = 0; k < nk * 2; k++) {
        HVX_Vector p = fa_exp2(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(s[k * 16], m)));
        s[k * 16] = p;
        HVX_VectorPair fp = Q6_Wqf32_vmpy_VhfVhf(p, Q6_Vh_vsplat_R(0x3c00));
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(fp));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(fp));
    }
    HVX_Vector sums = hvx_vec_reduce_sum_f32x2(Q6_Vsf_equals_Vqf32(sum0), Q6_Vsf_equals_Vqf32(sum1));
    if (a->base + a->size != a->blocks) {
        uint32_t mx = Q6_R_vextract_VR(m, 0);
        memcpy(a->maxima + r, &mx, 4);
    }
    if (!a->base) {
        a->sums[r] = vsa_lane(sums, 0);
        a->sums[r + 1] = vsa_lane(sums, 1);
        return;
    }
    HVX_Vector e = fa_exp2(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(old, m)));
    HVX_VectorPair d = hvx_vec_f16_to_f32_shuff(e);
    float d0 = vsa_lane(Q6_V_lo_W(d), 0), d1 = vsa_lane(Q6_V_hi_W(d), 0);
    b->decay[j * 64 + 2 * pair] = d0;
    b->decay[j * 64 + 2 * pair + 1] = d1;
    a->sums[r] = vsa_lane(sums, 0) + d0 * a->sums[r];
    a->sums[r + 1] = vsa_lane(sums, 1) + d1 * a->sums[r + 1];
}

static inline void vsa_store(struct vsa_batch * b, unsigned j, unsigned pair) {
    struct vsa * a = b->a;
    unsigned row = (b->start + j) * 64 + 2 * pair;
    unsigned valid = a->valid[b->start + j];
    if (2 * pair >= valid)
        return;
    bool last = a->base + a->size == a->blocks;
    if (last && 2 * pair + 2 < valid) {
        vsa_prefetch(a, 3, a->order[row + 2]);
        if (2 * pair + 3 < valid)
            vsa_prefetch(a, 3, a->order[row + 3]);
    }

    const HVX_Vector * prior = (const HVX_Vector *) (b->prior + j * ROW + 2 * pair * DIM);
    const HVX_Vector * src = (const HVX_Vector *) (b->out + j * ROW + (pair / 16) * 4 * TILE) + pair % 16;
    HVX_Vector v[2][4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        HVX_VectorPair x = hvx_vec_f16_to_f32_shuff(src[16 * k]);
        v[0][k] = Q6_V_lo_W(x);
        v[1][k] = Q6_V_hi_W(x);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        if (2 * pair + i >= valid)
            break;
        const unsigned r = row + i;
        if (a->base) {
            HVX_Vector decay = hvx_vec_splat_f32(b->decay[j * BLOCK + 2 * pair + i]);
#pragma unroll
            for (int k = 0; k < 4; k++)
                v[i][k] = hvx_vec_add_f32_f32(v[i][k], hvx_vec_mul_f32_f32(prior[4 * i + k], decay));
        }
        HVX_Vector * dst = (HVX_Vector *) (a->partial + r * DIM);
        if (last) {
            const int id = a->order[r];
            dst = (HVX_Vector *) ((uint8_t *) a->op->dst->data + id * a->op->dst->nb[2] + a->head * DIM * 4);
            HVX_Vector gate[4];
            vsa_read(gate, a->op->src[3], vsa_row(a, 3, id));
            HVX_Vector inv = hvx_vec_splat_f32(1.f / a->sums[r]);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                v[i][k] = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v[i][k], inv),
                                              hvx_vec_mul_f32_f32(gate[k],
                                                                  hvx_vmem(a->coarse + (b->start + j) * DIM + k * 32)));
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++)
            asm volatile("vmem(%0+#0):nt = %1" ::"r"(dst + k), "v"(v[i][k]) : "memory");
    }
}

struct vsa_post {
    struct vsa_batch * p;
    struct vsa_batch * store;
};
static void vsa_hvx(unsigned nth, unsigned ith, void * data) {
    const struct vsa_post * st = data;
    struct vsa_batch *p = st->p, *out = st->store;
    if (out)
        for (unsigned r = ith * out->count * 32 / nth; r < (ith + 1) * out->count * 32 / nth; r++)
            vsa_store(out, r / 32, r % 32);
    if (p)
        for (unsigned r = ith; r < p->count * 32; r += nth)
            vsa_softmax(p, r / 32, r % 32);
}

static void vsa_bank(struct vsa * a, struct vsa_batch * batch) {
    hmx_queue_t hmx = a->op->ctx->hmx_queue;
    // HMX consumes the previous probabilities and computes the next
    // scores while HVX updates online softmax state and retires outputs.
    unsigned step = 0;
    struct vsa_batch *prev = NULL, *pv = NULL, *store = NULL;
    for (unsigned q = 0; q < a->blocks || prev || pv || store; step++) {
        struct vsa_batch * b = q < a->blocks ? &batch[step & 3] : NULL;
        if (pv)
            hmx_queue_push(hmx, hmx_queue_make_desc(vsa_pv, pv));
        if (b) {
            b->a = a;
            b->start = q;
            hmx_queue_push(hmx, hmx_queue_make_desc(vsa_qk, b));
        }
        struct vsa_post post = { prev, store };
        if (prev || store)
            work_queue_run(a->op->ctx->work_queue, vsa_hvx, &post, a->op->n_threads);
        if (pv)
            hmx_queue_pop(hmx);
        if (b) {
            hmx_queue_pop(hmx);
            q += b->count;
        }
        store = pv;
        pv = prev;
        prev = b;
    }
}
int op_vsa(struct htp_ops_context * op) {
    if (op->flags & HTP_OPFLAGS_SKIP_COMPUTE)
        return HTP_STATUS_OK;
    unsigned n = op->src[4]->ne[1], t = (n + 63u) & ~63u;
    struct vsa a = { .op = op,
                     .blocks = n,
                     .tiles = t,
                     .prefix = op->op_params[0],
                     .keep = op->op_params[1],
                     .order = (const int *) op->src[4]->data,
                     .q = (__fp16 *) op->src[5]->data };
    memcpy(&a.epsilon, &op->op_params[2], sizeof(a.epsilon));
    a.k = a.q + n * ROW;
    a.partial = (float *) (a.k + 2 * n * ROW);
    uint8_t * base = op->ctx->vtcm_base;
    a.scale = (__fp16 *) base;
    a.unit = a.scale + 128;
    uint16_t valid[1024];
    a.valid = valid;
    for (unsigned b = 0; b < n; b++) {
        const int * idx = a.order + b * BLOCK;
        int len = BLOCK;
        while (len && idx[len - 1] < 0)
            --len;
        if (!len)
            return HTP_STATUS_INVAL_PARAMS;
        for (int i = 0; i < len; i++)
            if ((unsigned) idx[i] >= op->src[0]->ne[1])
                return HTP_STATUS_INVAL_PARAMS;
        valid[b] = len;
    }
    a.select = (uint32_t *) (a.unit + 128);
    a.maxima = (__fp16 *) (a.partial + ROW * n);
    a.sums = (float *) (a.maxima + BLOCK * n);
    a.coarse = (float *) (a.select + t * (t / 32));
    uint8_t * scratch = base + hex_align_up((uint8_t *) (a.coarse + t * DIM) - base, 2048);
    a.mean = (float *) scratch;
    __fp16 * pool = (__fp16 *) (a.mean + 3 * t * DIM);
    struct pool_job p = { .q = pool, .k = pool + t * DIM, .s = pool + 2 * t * DIM, .scale = a.scale, .rows = t / 32 };
    a.temp = p.s;
    a.bank = (__fp16 *) scratch;
    __fp16 * cursor = a.bank + BANK * 2 * ROW;
    struct vsa_batch batch[4];
    for (int s = 0; s < 2; s++) {
        batch[s].prior = (float *) cursor;
        cursor += 2 * BATCH * ROW;
        batch[s].q = cursor;
        cursor += BATCH * ROW;
        batch[s].out = cursor;
        cursor += BATCH * ROW;
        batch[s].score = cursor;
        cursor += PAIRS * 4096;
    }
    for (int i = 2; i < 4; i++) {
        batch[i].prior = batch[i - 2].prior;
        batch[i].q = batch[i - 2].q;
        batch[i].out = batch[i - 2].out;
        batch[i].score = batch[i - 2].score;
    }
    if ((uint8_t *) cursor - base > op->ctx->vtcm_size)
        return HTP_STATUS_VTCM_TOO_SMALL;
    // log2(e)/sqrt(128) in the low half. The high half is the HMX bias.
    hmx_init_column_scales(a.scale, Q6_V_vsplat_R(0x3015));
    hmx_init_column_scales(a.unit, Q6_V_vsplat_R(0x3c00));
    work_queue_t wp = op->ctx->work_queue;
    hmx_queue_t hmx = op->ctx->hmx_queue;
    struct fastdiv_values one = init_fastdiv_values(1);
    for (a.head = 0; a.head < op->src[0]->ne[2]; ++a.head) {
        memset(a.mean + n * DIM, 0, (t - n) * DIM * 4);
        memset(a.mean + (t + n) * DIM, 0, (t - n) * DIM * 4);
        work_queue_run(wp, vsa_pack, &a, op->n_threads);
        asm volatile("syncht" ::: "memory");
        hmx_fa_q_prep_fp32_d4(p.q, (const uint8_t *) a.mean, 0, t, t, DIM, 1, t, &one, false);
        __fp16 * tmp = p.s;
        for (unsigned j = 0; j < t * DIM; j += 64) {
            const HVX_Vector * in = (const HVX_Vector *) (a.mean + t * DIM + j);
            hvx_vmem(tmp + j) = hvx_vec_f32_to_f16(in[0], in[1]);
        }
        hmx_interleave_rows_to_tiles(p.k, tmp, t, DIM, DIM, 0, t);
        asm volatile("syncht" ::: "memory");
        hmx_queue_push(hmx, hmx_queue_make_desc(vsa_scores, &p));
        hmx_queue_pop(hmx);
        work_queue_run(wp, vsa_pool, &a, op->n_threads);
        dma_queue * dma = op->ctx->dma[0];
        for (a.base = 0; a.base < n; a.base += BANK) {
            a.size = hex_smin(BANK, n - a.base);
            dma_queue_push_single_1d(dma, dma_make_ptr(a.bank, a.k + a.base * 2 * ROW), a.size * 2 * ROW * 2);
            dma_queue_flush(dma);
            vsa_bank(&a, batch);
        }
    }
    return HTP_STATUS_OK;
}
