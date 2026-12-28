#include "htp-ctx.h"
#include "htp-tensor.h"
#include "hmx-utils.h"
#include "hvx-sin-cos.h"
#include <math.h>
#include <string.h>

typedef HVX_Vector vec;

// Rows are channels, adjacent samples occupy adjacent HVX lanes. A transposed
// convolution is a set of stride phases over the same input windows.
struct conv1d {
    struct hmx_f16_mm mm;
    const float * x;
    const float * w;
    const float * bias;
    float * dst;
    int t, ic, oc, width, stride, pad, dilation;
    int first, taps, col, start;
    bool transpose;
};

static void pack_filters(unsigned nth, unsigned ith, void * data) {
    const struct conv1d * s = data;
    const int count = s->mm.n * 16;
    for (int pair = ith; pair < count; pair += nth) {
        vec * dst = (vec *) s->mm.w + (pair / 16) * s->mm.k * 16 + pair % 16;
        int col = s->col + 2 * pair;
        int phase = col / s->oc, o = col % s->oc;
        float a[32] __attribute__((aligned(128)));
        float b[32] __attribute__((aligned(128)));
        for (int j = 0; j < s->mm.k; ++j) {
            int tap = j * 32 / s->ic;
            int ch = j * 32 % s->ic;
            for (int k = 0; k < 32; ++k) {
                int x = s->transpose ? phase + s->pad - (s->first + tap) * s->stride : tap;
                float l = 0, r = 0;
                if (col < s->oc * s->stride && tap < s->taps && (unsigned) x < s->width) {
                    int offset = s->transpose ? ch * s->oc + o : o * s->ic + ch;
                    const float * p = s->w + offset * s->width + x;
                    l = *p;
                    if (o + 1 < s->oc) r = p[s->transpose ? s->width : s->ic * s->width];
                }
                a[k] = l;
                b[k] = r;
                if (++ch == s->ic) { ch = 0; ++tap; }
            }
            dst[j * 16] = hvx_vec_f32_to_f16_shuff(hvx_vmem(a), hvx_vmem(b));
        }
    }
}

static inline vec load_pair(const float * x, int i, int len) {
    if ((unsigned) i >= len) return Q6_V_vzero();
    if (i + 32 <= len) return hvx_vec_f32_to_f16_shuff(hvx_vmemu(x + i), hvx_vmemu(x + len + i));
    float a[32] __attribute__((aligned(128))) = {0};
    float b[32] __attribute__((aligned(128))) = {0};
    memcpy(a, x + i, (len - i) * sizeof(float));
    memcpy(b, x + len + i, (len - i) * sizeof(float));
    return hvx_vec_f32_to_f16_shuff(hvx_vmem(a), hvx_vmem(b));
}

static void pack_windows(unsigned nth, unsigned ith, void * data) {
    const struct conv1d * s = data;
    const int pairs = s->ic / 2;
    for (int c = ith; c < pairs; c += nth) {
        const float * x = s->x + 2 * c * s->t;
        vec prev = load_pair(x, s->start - 32, s->t);
        vec curr = load_pair(x, s->start, s->t);
        for (int j = 0; j < s->mm.m; ++j) {
            vec next = load_pair(x, s->start + (j + 1) * 32, s->t);
            vec * dst = (vec *) s->mm.a + j * s->mm.k * 16 + c;
            for (int i = 0; i < s->taps; ++i) {
                int offset = (s->first + i * s->dilation) * 4;
                dst[i * pairs] = offset < 0 ? Q6_V_valign_VVR(curr, prev, 128 + offset)
                                            : Q6_V_valign_VVR(next, curr, offset);
            }
            prev = curr;
            curr = next;
        }
    }
    for (int j = ith; j < s->mm.m; j += nth) {
        vec * dst = (vec *) s->mm.a + j * s->mm.k * 16;
        for (int i = s->taps * pairs; i < s->mm.k * 16; ++i) dst[i] = Q6_V_vzero();
    }
}

static void store_samples(unsigned nth, unsigned ith, void * data) {
    const struct conv1d * s = data;
    const int cols = hex_smin(s->mm.n * 32, s->stride * s->oc - s->col);
    const int pitch = s->t * s->stride;
    for (int p = ith; 2 * p < cols; p += nth) {
        int col = s->col + 2 * p;
        int o = col % s->oc;
        vec bias0 = hvx_vec_splat_f32(s->bias ? s->bias[o] : 0.f);
        vec bias1 = hvx_vec_splat_f32(s->bias && o + 1 < s->oc ? s->bias[o + 1] : 0.f);
        const vec * src = (const vec *) s->mm.c + (p / 16) * s->mm.m * 16 + p % 16;
        for (int j = 0; j < s->mm.m; ++j) {
            int start = s->start + j * 32;
            int n = hex_smin(32, s->t - start);
            HVX_VectorPair v = hvx_vec_f16_to_f32_shuff(src[j * 16]);
            vec a = hvx_vec_add_f32_f32(Q6_V_lo_W(v), bias0);
            vec b = hvx_vec_add_f32_f32(Q6_V_hi_W(v), bias1);
            float * dst = s->dst + o * pitch + start * s->stride + col / s->oc;
            if (s->stride == 1) {
                hvx_vec_store_u(dst, n * 4, a);
                if (o + 1 < s->oc) hvx_vec_store_u(dst + pitch, n * 4, b);
            } else {
                float l[32] __attribute__((aligned(128))), r[32] __attribute__((aligned(128)));
                hvx_vmem(l) = a;
                hvx_vmem(r) = b;
                for (int i = 0; i < n; i++) {
                    dst[i * s->stride] = l[i];
                    dst[pitch + i * s->stride] = r[i];
                }
            }
        }
    }
}

int op_conv_1d_direct(struct htp_ops_context * op) {
    if (op->flags & HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    struct htp_context * ctx = op->ctx;
    struct conv1d s = {
        .w = (const float *) op->src[0]->data, .x = (const float *) op->src[1]->data,
        .bias = op->src[2] ? (const float *) op->src[2]->data : NULL, .dst = (float *) op->dst->data,
        .width = op->src[0]->ne[0], .t = op->src[1]->ne[0], .ic = op->src[1]->ne[1], .oc = op->dst->ne[1],
        .stride = op->op_params[0], .pad = op->op_params[1], .dilation = op->op_params[2], .transpose = op->op_params[3],
    };
    s.first = s.transpose ? -((s.width - 1 - s.pad) / s.stride) : -s.pad;
    s.taps = s.transpose ? (s.pad + s.stride - 1) / s.stride - s.first + 1 : s.width;
    struct hmx_f16_mm * mm = &s.mm;
    mm->k = (s.taps * s.ic + 31) / 32;
    mm->unit = (__fp16 *) ctx->vtcm_base;
    hmx_init_column_scales(mm->unit, Q6_V_vsplat_R(0x3c00));
    mm->w = mm->unit + HMX_FP16_TILE_N_ELMS;
    const int limit = ctx->vtcm_size / HMX_FP16_TILE_SIZE - 1;
    const int nb = limit / (2 * mm->k);
    if (nb < 1) return HTP_STATUS_VTCM_TOO_SMALL;
    for (s.col = 0; s.col < s.oc * s.stride; s.col += nb * 32) {
        mm->n = hex_smin(nb, (s.oc * s.stride - s.col + 31) / 32);
        mm->a = mm->w + mm->n * mm->k * HMX_FP16_TILE_N_ELMS;
        const int mb = (limit - mm->n * mm->k) / (mm->k + mm->n);
        if (mb < 1) return HTP_STATUS_VTCM_TOO_SMALL;
        work_queue_run(ctx->work_queue, pack_filters, &s, op->n_threads);
        for (s.start = 0; s.start < s.t; s.start += mb * 32) {
            mm->m = hex_smin(mb, (s.t - s.start + 31) / 32);
            mm->c = mm->a + mm->m * mm->k * HMX_FP16_TILE_N_ELMS;
            work_queue_run(ctx->work_queue, pack_windows, &s, op->n_threads);
            asm volatile("syncht" ::: "memory");
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_mm_worker, mm));
            hmx_queue_pop(ctx->hmx_queue);
            work_queue_run(ctx->work_queue, store_samples, &s, op->n_threads);
        }
    }
    return HTP_STATUS_OK;
}

// Polyphase 2x resampling. Only two neighboring phase rows are needed;
// there is no zero-inserted tensor or per-channel im2col.
static void antialias_snake(unsigned nth, unsigned ith, void * data) {
    struct htp_ops_context * op = data;
    const int time = op->src[0]->ne[0];
    const int channels = op->src[0]->ne[1];
    const float * alpha = (const float *) op->src[1]->data;
    const float * beta = (const float *) op->src[2]->data;
    const float * up = (const float *) op->src[3]->data;
    const float * down = (const float *) op->src[4]->data;
    float eps;
    memcpy(&eps, op->op_params, sizeof(eps));
    enum { BLOCK = 4096, HALO = 64, PITCH = BLOCK + 2 * HALO };
    float * x = (float *) op->ctx->vtcm_base + ith * 3 * PITCH + HALO;
    float * even = x + PITCH;
    float * odd = even + PITCH;
    for (int c = ith; c < channels; c += nth) {
        const vec a = hvx_vec_splat_f32(expf(alpha[c]));
        const vec inv = hvx_vec_splat_f32(1.f / (expf(beta[c]) + eps));
        for (int start = 0; start < time; start += BLOCK) {
            int len = hex_smin(BLOCK, time - start);
            const float * in = (const float *) op->src[0]->data + c * time + start;
            float * out = (float *) op->dst->data + c * time + start;
            int first = -hex_smin(start, HALO);
            int last = hex_smin(time - start, len + HALO);
            memcpy(x + first, in + first, (last - first) * sizeof(float));
            for (int i = -HALO; i < first; ++i) x[i] = x[first];
            for (int i = last; i < len + HALO; ++i) x[i] = x[last - 1];

            for (int i = -32; i < len + 3; i += 32) {
                vec u = Q6_V_vzero(), v = Q6_V_vzero();
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    u = hvx_vec_add_f32_f32(u, hvx_vec_mul_f32_f32(hvx_vmemu(x + i + 2 - k), hvx_vec_splat_f32(2 * up[2 * k + 1])));
                    v = hvx_vec_add_f32_f32(v, hvx_vec_mul_f32_f32(hvx_vmemu(x + i + 3 - k), hvx_vec_splat_f32(2 * up[2 * k])));
                }
                vec su = hvx_vec_sin_f32(hvx_vec_mul_f32_f32(u, a));
                vec sv = hvx_vec_sin_f32(hvx_vec_mul_f32_f32(v, a));
                hvx_vmem(even + i) = hvx_vec_add_f32_f32(u, hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(su, su), inv));
                hvx_vmem(odd + i) = hvx_vec_add_f32_f32(v, hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(sv, sv), inv));
            }
            // Replicate the endpoints of the upsampled waveform, across phases.
            if (!start) {
                for (int i = -3; i < 0; ++i) even[i] = odd[i] = even[0];
            }
            for (int i = time - start; i < len + 3; ++i) even[i] = odd[i] = odd[time - start - 1];
            for (int i = 0; i < len; i += 32) {
                vec y = Q6_V_vzero();
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    y = hvx_vec_add_f32_f32(y, hvx_vec_mul_f32_f32(hvx_vmemu(odd + i + k - 3), hvx_vec_splat_f32(down[2 * k])));
                    y = hvx_vec_add_f32_f32(y, hvx_vec_mul_f32_f32(hvx_vmemu(even + i + k - 2), hvx_vec_splat_f32(down[2 * k + 1])));
                }
                if (i + 32 <= len) hvx_vmemu(out + i) = y;
                else hvx_vec_store_u(out + i, (len - i) * 4, y);
            }
        }
    }
}

int op_antialias_snake(struct htp_ops_context * op) {
    if (!(op->flags & HTP_OPFLAGS_SKIP_COMPUTE))
        work_queue_run(op->ctx->work_queue, antialias_snake, op, op->n_threads);
    return HTP_STATUS_OK;
}
