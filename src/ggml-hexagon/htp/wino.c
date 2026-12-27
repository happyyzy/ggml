#include "htp-ctx.h"
#include "htp-tensor.h"
#include "hmx-utils.h"
#include "hvx-utils.h"
#include "conv2d-ops.h"

enum { TILE = 1024 };
// Cook-Toom F(4,3) on height and F(2,3) or F(4,3) on time. G, B^T
// and A^T below transform the filters, input and product respectively.
// Transform the temporal and vertical dimensions. The horizontal kernel
// stays in the reduction dimension; consecutive lanes are adjacent pixels.
struct winograd {
    struct htp_ops_context * op;
    unsigned w, h, ic, oc, icb, ocb, tx, tile0, tiles;
    __fp16 * W;
    __fp16 * A;
    __fp16 * C;
    const float * x;
    const float * history;
    const float * residual;
    float * dst;
    const float * bias;
    unsigned cached;
    unsigned T;
    unsigned bytes;
};

#define A(x, y) hvx_vec_add_f16_f16((x), (y))
#define S(x, y) hvx_vec_sub_f16_f16((x), (y))
#define M(x, z) hvx_vec_mul_f16_f16((x), hvx_vec_splat_f16((z)))
typedef HVX_Vector vec;
static inline void g6(vec * out, vec a, vec b, vec c) {
    vec s = A(a, c), r = A(a, M(c, 4)), v = M(b, 2);
    out[0] = M(a, 0.25f);
    out[1] = M(A(s, b), -1.f / 6);
    out[2] = M(S(s, b), -1.f / 6);
    out[3] = M(A(r, v), 1.f / 24);
    out[4] = M(S(r, v), 1.f / 24);
    out[5] = c;
}

static inline void bt6(vec * t) {
    vec a = t[0], b = t[1], c = t[2], d = t[3], e = t[4], f = t[5];
    vec s = S(e, M(c, 4)), v = S(d, M(b, 4)), p = S(e, c), q = M(S(d, b), 2);
    t[0] = A(M(S(a, c), 4), p);
    t[1] = A(s, v);
    t[2] = S(s, v);
    t[3] = A(p, q);
    t[4] = S(p, q);
    t[5] = A(M(S(b, d), 4), S(f, d));
}
static inline void at6(vec * t) {
    vec x = A(t[1], t[2]), y = S(t[1], t[2]), u = A(t[3], t[4]), v = S(t[3], t[4]);
    t[0] = A(A(t[0], x), u);
    t[1] = A(y, M(v, 2));
    t[2] = A(x, M(u, 4));
    t[3] = A(A(y, M(v, 8)), t[5]);
}
static inline void g4(vec * out, vec a, vec b, vec c) {
    out[0] = a;
    out[1] = M(A(A(a, c), b), .5f);
    out[2] = M(S(A(a, c), b), .5f);
    out[3] = c;
}
#undef A
#undef S
#undef M

static inline void wino_store(vec * ptr, vec v) {
    asm volatile("vmem(%0+#0):nt = %1" ::"r"(ptr), "v"(v) : "memory");
}

static void wino_weights(unsigned n, unsigned i, void * data) {
    struct winograd * s = data;
    unsigned span = s->icb * s->ocb * 3 * 16;
    const vec * base = (const vec *) s->op->src[0]->data;
    vec * out = (vec *) s->W;
    unsigned channel = s->icb * 3 * 16;
    for (unsigned j = i * span / n; j < (i + 1) * span / n; j++) {
        unsigned addr = j / channel * 3 * channel + j % channel;
        vec tmp[3][6];
        for (int t = 0; t < 3; t++) {
            const vec * p = base + t * span * 3 + addr;
            g6(tmp[t], p[0], p[channel], p[channel * 2]);
        }
        for (int y = 0; y < 6; y++) {
            vec x[6];
            if (s->T == 4)
                g6(x, tmp[0][y], tmp[1][y], tmp[2][y]);
            else
                g4(x, tmp[0][y], tmp[1][y], tmp[2][y]);
            for (unsigned t = 0; t < s->T + 2; t++)
                wino_store(out + (6 * t + y) * span + j, x[t]);
        }
    }
    asm volatile("syncht" ::: "memory");
}

static inline void wino_load(dma_queue * q, struct winograd * s, unsigned cp, unsigned g, int y, float * p) {
    const unsigned w = s->w, wh = s->w * s->h;
    unsigned y0 = y ? y - 1 : 0, count = hex_smin(y + 5, s->h) - y0;
    for (int f = 0; f < 2; f++) {
        unsigned depth = f ? s->T : s->cached;
        const uint8_t * src = (const uint8_t *) (f ? s->x : s->history) + (cp * 2 * depth * wh + y0 * w) * s->bytes;
        uint8_t * dst = (uint8_t *) p + ((f ? g * 4 : 0) * 6 * w + (!y ? w : 0)) * s->bytes;
        dma_queue_push(q, dma_make_ptr(dst, src), 6 * w * s->bytes, wh * s->bytes, w * count * s->bytes, depth * g * 2);
    }
}

static void wino_input(unsigned n, unsigned i, void * data) {
    struct winograd * s = data;
    const int w = s->w, h = s->h;
    const int ts = s->T + 2;
    const unsigned ch = s->ic / 2;
    unsigned rank = ts * 6;
    unsigned slots = s->op->ctx->vtcm_size / n / 128;
    unsigned g = 8;
    while (g > 1 && s->tx * (3 + s->bytes / 2) * rank * g * 2 + 128 > slots)
        g /= 2;
    const unsigned groups = ch / g;
    vec * base = (vec *) s->op->ctx->vtcm_base + i * slots;
    float * x0 = (float *) (base + 2 * s->tx * 3 * rank * g);
    unsigned plane = g * 2 * ts * 6 * w * s->bytes / 4;
    unsigned slot = 0;
    dma_queue * dma = s->op->ctx->dma[i];
    unsigned tasks = groups * (s->tiles / s->tx);
    if (i < tasks)
        wino_load(dma, s, i % groups * g, g, (i / groups + s->tile0 / s->tx) * 4, x0);
    for (unsigned task = i; task < tasks; task += n, slot ^= 1) {
        unsigned j0 = task / groups * s->tx, cp0 = task % groups * g;
        vec * buf = base + slot * s->tx * 3 * rank * g;
        float * xbuf = x0 + slot * plane;
        dma_queue_flush(dma);
        if (task + n < tasks)
            wino_load(dma, s, (task + n) % groups * g, g, ((task + n) / groups + s->tile0 / s->tx) * 4,
                      x0 + (1 - slot) * plane);
        for (unsigned cp = cp0; cp < cp0 + g; cp++) {
            vec left[36];
            for (unsigned j = j0; j < j0 + s->tx; j++) {
                const int tile = j + s->tile0;
                const int x = (j - j0) * 32, y = tile / s->tx * 4;
                vec tmp[6][6];
                for (int t = 0; t < ts; t++) {
                    int f = t - 2;
                    const int depth = f < 0 ? s->cached : s->T;
                    const uint8_t * base = (uint8_t *) xbuf + (f < 0 ? 0 : g * 4 * 6 * w * s->bytes);
                    if (f < 0)
                        f += s->cached;
                    const uint8_t * src = base + (2 * (cp - cp0) * depth + (f < 0 ? 0 : f)) * 6 * w * s->bytes;
                    for (int l = 0; l < 6; l++) {
                        int iy = y + l - 1;
                        vec v = Q6_V_vzero();
                        if (f >= 0 && iy >= 0 && iy < h) {
                            const uint8_t * p = src + (l * w + x) * s->bytes;
                            vec u = hvx_vmemu(p), a1 = hvx_vmemu(p + depth * 6 * w * s->bytes);
                            v = s->bytes == 2 ? Q6_V_lo_W(Q6_W_vshuff_VVR(a1, u, -2)) : hvx_vec_f32_to_f16_shuff(u, a1);
                            if (x + 32 > w)
                                v = Q6_V_vmux_QVV(Q6_Q_vsetq_R((w - x) * 4), v, Q6_V_vzero());
                        }
                        tmp[t][l] = v;
                    }
                    bt6(tmp[t]);
                }
                vec * a = buf + ((j - j0) * rank * 3 * g + cp - cp0);
                for (int ky = 0; ky < 6; ky++) {
                    vec u[6];
                    for (int t = 0; t < ts; t++)
                        u[t] = tmp[t][ky];
                    if (ts == 6)
                        bt6(u);
                    else {
                        vec p = hvx_vec_sub_f16_f16(u[0], u[2]), q = hvx_vec_add_f16_f16(u[1], u[2]);
                        u[3] = hvx_vec_sub_f16_f16(u[1], u[3]);
                        u[2] = hvx_vec_sub_f16_f16(u[2], u[1]);
                        u[0] = p;
                        u[1] = q;
                    }
                    for (int t = 0; t < ts; t++) {
                        int ix = t * 6 + ky;
                        vec v = u[t], z = Q6_V_vzero();
                        vec p = x ? left[ix] : z;
                        vec * col = a + ix * 3 * g;
                        col[0] = Q6_V_valign_VVR(v, p, 124);
                        col[g] = v;
                        if (x)
                            *(col + 2 * g - rank * 3 * g) = Q6_V_valign_VVR(v, p, 4);
                        if (x + 32 >= w)
                            col[g * 2] = Q6_V_valign_VVR(z, v, 4);
                        left[ix] = v;
                    }
                }
            }
        }
        asm volatile("syncht" ::: "memory");
        vec * target = (vec *) s->A + j0 * 3 * rank * ch + cp0;
        dma_queue_push(dma, dma_make_ptr(target, buf), ch * 128, g * 128, g * 128, s->tx * rank * 3);
    }
    dma_queue_flush(dma);
    asm volatile("syncht" ::: "memory");
}
static void wino_output(unsigned n, unsigned i, void * data) {
    struct winograd * s = data;
    unsigned ch = s->oc / 2;
    const unsigned w = s->w, h = s->h, wh = w * h;
    const unsigned span = s->tiles * ch;
    unsigned rank = (s->T + 2) * 6;
    unsigned slots = s->op->ctx->vtcm_size / n / 128;
    unsigned g = 16;
    while (g > 1 && s->tiles * rank * g > slots)
        g /= 2;
    vec * buffer = (vec *) s->op->ctx->vtcm_base + i * slots;
    dma_queue * dma = s->op->ctx->dma[i];
    for (unsigned cp0 = g * i; cp0 < ch; cp0 += g * n) {
        for (unsigned k = 0; k < rank; k++) {
            const vec * in = (const vec *) s->C + k * span + (cp0 / 16) * s->tiles * 16 + cp0 % 16;
            if (g == 16)
                dma_queue_push_single_1d(dma, dma_make_ptr(buffer + k * s->tiles * g, in), s->tiles * g * 128);
            else
                dma_queue_push(dma, dma_make_ptr(buffer + k * s->tiles * g, in), g * 128, 16 * 128, g * 128, s->tiles);
        }
        dma_queue_flush(dma);
        for (unsigned cp = cp0; cp < cp0 + g; cp++) {
            vec b0 = hvx_vec_splat_f32(s->bias ? s->bias[cp * 2] : 0);
            vec b1 = hvx_vec_splat_f32(s->bias ? s->bias[cp * 2 + 1] : 0);
            for (unsigned j = 0; j < s->tiles; j++) {
                unsigned tile = j + s->tile0;
                unsigned x = tile % s->tx * 32, y = tile / s->tx * 4;
                const vec * base = buffer + j * g + cp - cp0;
                vec tmp[6][6];
                for (unsigned t = 0; t < s->T + 2; t++) {
                    for (int l = 0; l < 6; l++)
                        tmp[t][l] = base[(6 * t + l) * s->tiles * g];
                    at6(tmp[t]);
                }
                for (int ky = 0; ky < 4 && y + ky < h; ky++) {
                    vec u[6];
                    for (unsigned t = 0; t < s->T + 2; t++)
                        u[t] = tmp[t][ky];
                    if (s->T == 4)
                        at6(u);
                    else {
                        u[0] = hvx_vec_add_f16_f16(u[0], hvx_vec_add_f16_f16(u[1], u[2]));
                        u[1] = hvx_vec_sub_f16_f16(hvx_vec_sub_f16_f16(u[1], u[2]), u[3]);
                    }
                    for (unsigned t = 0; t < s->T; t++) {
                        HVX_VectorPair pair = hvx_vec_f16_to_f32_shuff(u[t]);
                        size_t off = (2 * cp * s->T + t) * wh + (y + ky) * w + x;
                        vec l = hvx_vec_add_f32_f32(Q6_V_lo_W(pair), b0);
                        vec r = hvx_vec_add_f32_f32(Q6_V_hi_W(pair), b1);
                        if (s->residual) {
                            l = hvx_vec_add_f32_f32(l, hvx_vmemu(s->residual + off));
                            r = hvx_vec_add_f32_f32(r, hvx_vmemu(s->residual + off + s->T * wh));
                        }
                        if (x + 32 <= w) {
                            hvx_vmemu(s->dst + off) = l;
                            hvx_vmemu(s->dst + off + s->T * wh) = r;
                        } else {
                            hvx_vec_store_u(s->dst + off, 4 * (w - x), l);
                            hvx_vec_store_u(s->dst + off + s->T * wh, 4 * (w - x), r);
                        }
                    }
                }
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}
struct win_mm {
    __fp16 *w, *a, *c, *unit;
    unsigned m, k, n;
};
static void wino_mm(void * data) {
    const struct win_mm * job = data;
    asm volatile(HMX_SET_BIAS("%0")::"r"(job->unit));
    for (unsigned i = 0; i < job->n; i++)
        for (unsigned j = 0; j < job->m; j++) {
            const __fp16 * w = job->w + i * job->k * TILE;
            const __fp16 * a = job->a + j * job->k * TILE;
            __fp16 * c = job->c + (i * job->m + j) * TILE;
            unsigned n = job->k;
            while (n >= 32) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%0", "%1", "%2")::"r"(w), "r"(a), "r"(65535));
                w += 32 * TILE;
                a += 32 * TILE;
                n -= 32;
            }
            if (n)
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%0", "%1", "%2")::"r"(w), "r"(a), "r"(n * 2048 - 1));
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1")::"r"(c), "r"(0) : "memory");
        }
}
static void wino_gemm(struct winograd * s, int nstep) {
    struct htp_context * ctx = s->op->ctx;
    dma_queue * dma = ctx->dma[0];
    hmx_queue_t hmx = ctx->hmx_queue;
    struct win_mm jobs[2];
    unsigned m = s->tiles, k = s->icb * 3;
    __fp16 * base = (__fp16 *) ctx->vtcm_base;
    hmx_init_column_scales(base, Q6_V_vsplat_R(0x3c00));
    __fp16 * ptr = base + 1024;
    for (int i = 0; i < 2; i++) {
        struct win_mm * job = &jobs[i];
        job->unit = base;
        job->m = m;
        job->k = k;
        job->w = ptr;
        ptr += k * nstep * TILE;
        job->a = ptr;
        ptr += k * m * TILE;
        job->c = ptr;
        ptr += nstep * m * TILE;
    }
    const unsigned chunks = (s->ocb + nstep - 1) / nstep;
    const unsigned count = chunks * 6 * (s->T + 2);
    dma_queue_push_single_1d(dma, dma_make_ptr(jobs[0].w, s->W), k * nstep * 2048);
    dma_queue_push(dma, dma_make_ptr(jobs[0].a, s->A), k * 2048, k * 2048 * (s->T + 2) * 6, k * 2048, m);
    dma_queue_flush(dma);
    for (unsigned i = 0; i < count; i++) {
        unsigned b = i / chunks;
        unsigned n = i % chunks * nstep;
        struct win_mm * job = &jobs[i % 2];
        struct win_mm * next = &jobs[1 - i % 2];
        job->n = hex_smin(nstep, s->ocb - n);
        hmx_queue_push(hmx, hmx_queue_make_desc(wino_mm, job));
        if (i + 1 < count) {
            if (n + nstep < s->ocb)
                next->a = job->a;
            else {
                __fp16 * other = jobs[0].c + nstep * m * TILE;
                next->a = job->a < other ? other + nstep * k * TILE : base + (1 + nstep * k) * TILE;
                dma_queue_push(dma, dma_make_ptr(next->a, s->A + (b + 1) * k * TILE), k * 2048,
                               k * 2048 * (s->T + 2) * 6, k * 2048, m);
            }
            unsigned index = b * s->ocb + n + job->n;
            unsigned step = hex_smin(nstep, s->ocb - index % s->ocb);
            dma_queue_push_single_1d(dma, dma_make_ptr(next->w, s->W + index * k * TILE), k * step * 2048);
        }
        hmx_queue_pop(hmx);
        dma_queue_flush(dma);
        dma_queue_push_single_1d(dma, dma_make_ptr(s->C + (b * s->ocb + n) * m * TILE, job->c), job->n * m * 2048);
    }
    dma_queue_flush(dma);
}

int wino_conv(struct htp_ops_context * op, const struct htp_conv2d_kernel_params * kp) {
    struct htp_context * ctx = op->ctx;
    const struct htp_tensor *x = op->src[1], *past = op->src[3];
    struct winograd s = { .op = op,
                          .bytes = x->nb[0],
                          .w = x->ne[0],
                          .h = x->ne[1],
                          .ic = kp->ic,
                          .oc = kp->oc,
                          .icb = kp->ic / 32,
                          .ocb = kp->oc / 32,
                          .x = (const float *) x->data,
                          .T = x->ne[2],
                          .history = (const float *) past->data,
                          .cached = past->ne[2],
                          .bias = op->src[2] ? (const float *) op->src[2]->data : NULL,
                          .dst = (float *) op->dst->data,
                          .residual = op->src[5] ? (const float *) op->src[5]->data : NULL };
    s.tx = (s.w + 31) / 32;
    unsigned rank = 6 * (s.T + 2);
    if ((s.tx * (3 + s.bytes / 2) * rank * 2 + 128) * 128 * op->n_threads > ctx->vtcm_size)
        return HTP_STATUS_VTCM_TOO_SMALL;
    unsigned k = s.icb * 3, n = s.ocb;
    unsigned limit = (ctx->vtcm_size / 2048 - 1) / 2;
    while (n > 1 && k * n + (k + n) * s.tx > limit)
        n = (n + 1) / 2;
    if (k * n + (k + n) * s.tx * 2 > limit && n > 4)
        n /= 2;
    unsigned rows = (limit - k * n) / ((k + n) * s.tx);
    unsigned gy = (s.h + 3) / 4;
    if (rows > gy)
        rows = gy;
    unsigned cap = op->src[4]->ne[0] / 1024 / rank;
    if (cap <= s.ocb * k)
        return HTP_STATUS_VTCM_TOO_SMALL;
    rows = hex_smin(rows, (cap - s.ocb * k) / ((s.ocb + k) * s.tx));
    if (!rows)
        return HTP_STATUS_VTCM_TOO_SMALL;
    s.W = (__fp16 *) op->src[4]->data;
    s.A = s.W + rank * k * s.ocb * TILE;
    s.C = s.A + rank * k * rows * s.tx * TILE;
    work_queue_run(ctx->work_queue, wino_weights, &s, op->n_threads);
    for (unsigned r = 0; r < gy; r += rows) {
        s.tile0 = r * s.tx;
        s.tiles = hex_smin(gy - r, rows) * s.tx;
        work_queue_run(ctx->work_queue, wino_input, &s, op->n_threads);
        wino_gemm(&s, n);
        work_queue_run(ctx->work_queue, wino_output, &s, op->n_threads);
    }
    return HTP_STATUS_OK;
}

// Nearest-neighbour 2x followed by 3x3 convolution. For each of the
// four pixel phases two of the three taps on each axis share a source.
struct subpixel {
    struct htp_ops_context * op;
    unsigned w, h, ic, oc, tx, ty, frame, y, rows, oc0, nt;
    __fp16 *a, *b, *c, *unit, *weights;
};
static inline vec subpixel_sum(vec * v, int phase, int side) {
    if (!phase)
        return side ? hvx_vec_add_f16_f16(v[1], v[2]) : v[0];
    return side ? v[2] : hvx_vec_add_f16_f16(v[0], v[1]);
}
static void subpixel_weights(unsigned n, unsigned i, void * data) {
    struct subpixel * s = data;
    unsigned stride = s->ic / 2;
    unsigned count = s->oc / 32 * stride;
    const vec * w = (const vec *) s->op->src[0]->data;
    vec * dst = (vec *) s->weights;
    for (unsigned index = i * count / n; index < (i + 1) * count / n; ++index) {
        unsigned no = index / stride;
        unsigned lane = index % stride;
        vec k[3][3];
        for (int x = 0; x < 3; x++)
            for (int y = 0; y < 3; y++)
                k[x][y] = w[(no * 9 + y * 3 + x) * stride + lane];
        for (int py = 0; py < 2; py++)
            for (int y = 0; y < 2; y++) {
                vec v[3];
                for (int x = 0; x < 3; x++)
                    v[x] = subpixel_sum(k[x], py, y);
                for (int px = 0; px < 2; px++)
                    for (int x = 0; x < 2; x++)
                        wino_store(dst + ((no * 4 + py * 2 + px) * 4 + y * 2 + x) * stride + lane,
                                   subpixel_sum(v, px, x));
            }
    }
    asm volatile("syncht" ::: "memory");
}

static void subpixel_input(unsigned n, unsigned i, void * data) {
    const struct subpixel * s = data;
    const struct htp_tensor * x = s->op->src[1];
    unsigned w = s->w, h = s->h, icp = s->ic / 2;
    const uint8_t * src = (const uint8_t *) x->data + s->frame * x->nb[3];
    vec * a = (vec *) s->a;
    const vec z = Q6_V_vzero();
    for (unsigned cp = i * icp / n; cp < (i + 1) * icp / n; cp++) {
        unsigned sy = s->y ? s->y - 1 : 0;
        if (cp + 3 < icp)
            hex_l2fetch(src + (cp + 3) * 2 * x->nb[2] + sy * w * 4, x->nb[1], x->nb[1], hex_smin(h - sy, s->rows + 2));
        for (unsigned j = 0; j < s->rows + 2; j++) {
            unsigned iy = s->y + j - 1;
            const uint8_t * p = src + 2 * cp * x->nb[2] + (iy < h ? iy * x->nb[1] : 0);
            vec prev = z;
            for (unsigned k = 0; k < s->tx; k++) {
                vec v = z;
                if (iy < h) {
                    const uint8_t * row = p + 32 * k * x->nb[0];
                    vec v0 = hvx_vmemu(row), v1 = hvx_vmemu(row + x->nb[2]);
                    v = x->nb[0] == 2 ? Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -2)) : hvx_vec_f32_to_f16_shuff(v0, v1);
                    if ((k + 1) * 32 > w)
                        v = Q6_V_vmux_QVV(Q6_Q_vsetq_R((w - 32 * k) * 4), v, z);
                }
                vec * q = a + ((j * s->tx + k) * 3 * icp + cp);
                q[0] = Q6_V_valign_VVR(v, prev, 124);
                q[icp] = v;
                if (k)
                    *(q - icp) = Q6_V_valign_VVR(v, prev, 4);
                if (k == s->tx - 1)
                    q[icp * 2] = Q6_V_valign_VVR(z, v, 4);
                prev = v;
            }
        }
    }
}
static void subpixel_mm(void * data) {
    const struct subpixel * s = data;
    asm volatile(HMX_SET_BIAS("%0")::"r"(s->unit));
    unsigned pitch = s->ic * 32;
    unsigned m = s->rows * s->tx;
    for (unsigned r = 0; r < s->nt * 4; r++) {
        const __fp16 * wr = s->b + r * 4 * pitch;
        const __fp16 * ar = s->a + ((r % 4 / 2) * 3 * s->tx + (r % 2)) * pitch;
        for (unsigned j = 0; j < m; j++) {
            for (unsigned y = 0; y < 2; y++) {
                const __fp16 * w = wr + 2 * y * pitch;
                const __fp16 * x = ar + (j + y * s->tx) * 3 * pitch;
                for (unsigned kk = 0; kk < 2 * pitch; kk += 32768) {
                    unsigned range = hex_smin(32768, 2 * pitch - kk) * 2 - 1;
                    asm volatile(HMX_LOAD_MPY_DEEP_F16("%0", "%1", "%2")::"r"(w + kk), "r"(x + kk), "r"(range));
                }
            }
            __fp16 * dst = s->c + (r * m + j) * 1024;
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1")::"r"(dst), "r"(0) : "memory");
        }
    }
}
static void subpixel_store(unsigned n, unsigned i, void * data) {
    const struct subpixel * s = data;
    const struct htp_tensor * skip = s->op->src[3];
    const unsigned ft = s->op->op_params[7];
    const unsigned r = skip->ne[3] / s->oc;
    unsigned w = s->w, m = s->tx * s->rows;
    const float * bias = s->op->src[2] ? (const float *) s->op->src[2]->data : NULL;
    uint8_t * out = (uint8_t *) s->op->dst->data + s->frame * s->op->dst->nb[3];
    unsigned bytes = s->op->dst->nb[0];
    for (unsigned pair = i * s->nt * 16 / n; pair < (i + 1) * s->nt * 16 / n; pair++) {
        unsigned oc = s->oc0 + pair * 2;
        vec bv[2] = { hvx_vec_splat_f32(bias ? bias[oc] : 0.f), hvx_vec_splat_f32(bias ? bias[oc + 1] : 0.f) };
        for (unsigned dy = 0; dy < 2; dy++) {
            for (unsigned j = 0; j < m; j++) {
                const vec * p = (const vec *) s->c + ((pair / 16 * 4 + dy * 2) * m + j) * 16 + pair % 16;
                HVX_VectorPair lo = hvx_vec_f16_to_f32_shuff(p[0]);
                HVX_VectorPair hi = hvx_vec_f16_to_f32_shuff(p[m * 16]);
                unsigned x = j % s->tx * 32, y = j / s->tx + s->y;
                for (unsigned l = 0; l < 2; l++) {
                    unsigned c = (oc + l) * r + (r == 1 ? 0 : ft == 1 ? dy : s->frame % 2);
                    const float * base =
                            (const float *) skip->data + (c * skip->ne[2] + s->frame / ft) * w * s->h + y * w + x;
                    vec v = hvx_vec_add_f32_f32(hvx_vmemu(base), bv[l]);
                    vec x0 = hvx_vec_add_f32_f32(v, l ? Q6_V_hi_W(lo) : Q6_V_lo_W(lo));
                    vec x1 = hvx_vec_add_f32_f32(v, l ? Q6_V_hi_W(hi) : Q6_V_lo_W(hi));
                    HVX_VectorPair result = Q6_W_vshuff_VVR(x1, x0, -4);
                    float * dst = (float *) (out + (oc + l) * s->op->dst->nb[2] + ((2 * y + dy) * w + x) * 2 * bytes);
                    if (bytes == 2) {
                        vec fp = hvx_vec_f32_to_f16(Q6_V_lo_W(result), Q6_V_hi_W(result));
                        if (x + 32 <= w)
                            hvx_vmemu(dst) = fp;
                        else
                            hvx_vec_store_u(dst, (w - x) * 4, fp);
                    } else if (x + 32 <= w) {
                        hvx_vmemu(dst) = Q6_V_lo_W(result);
                        hvx_vmemu(dst + 32) = Q6_V_hi_W(result);
                    } else {
                        unsigned rem = (w - x) * 2;
                        hvx_vec_store_u(dst, hex_smin(32, rem) * 4, Q6_V_lo_W(result));
                        if (rem > 32)
                            hvx_vec_store_u(dst + 32, (rem - 32) * 4, Q6_V_hi_W(result));
                    }
                }
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}
int op_upscale_frames(struct htp_ops_context * op, const struct htp_conv2d_kernel_params * kp) {
    struct htp_context * ctx = op->ctx;
    struct subpixel s = { .op = op,
                          .w = op->src[1]->ne[0],
                          .h = op->src[1]->ne[1],
                          .ic = kp->ic,
                          .oc = kp->oc,
                          .weights = (__fp16 *) op->src[4]->data };
    s.tx = (s.w + 31) / 32;
    unsigned icb = s.ic / 32, ocb = s.oc / 32;
    unsigned step = 1;
    unsigned vt = ctx->vtcm_size / 2048 - 1;
    while (step * 2 <= ocb && 2 * step * 32 * icb + s.tx * (5 * 3 * icb + 80 * step) < vt)
        step *= 2;
    unsigned weight = 16 * step * icb;
    unsigned overhead = 2 * weight + s.tx * 2 * 3 * icb;
    if (vt < overhead + s.tx * (3 * icb + 8 * step))
        return HTP_STATUS_VTCM_TOO_SMALL;
    s.ty = hex_smin(s.h, (vt - overhead) / (s.tx * (3 * icb + 8 * step)));
    s.unit = (__fp16 *) ctx->vtcm_base;
    hmx_init_column_scales(s.unit, Q6_V_vsplat_R(0x3c00));
    s.a = s.unit + TILE;
    __fp16 * weights = s.a + 3 * icb * s.tx * (s.ty + 2) * TILE;
    __fp16 * results = weights + 2 * weight * TILE;
    dma_queue * dma = ctx->dma[0];
    work_queue_t wp = ctx->work_queue;
    work_queue_run(wp, subpixel_weights, &s, op->n_threads);
    for (s.frame = 0; s.frame < op->src[1]->ne[3]; s.frame++)
        for (s.y = 0; s.y < s.h; s.y += s.ty) {
            s.rows = hex_smin(s.ty, s.h - s.y);
            struct subpixel job[2];
            dma_queue_push_single_1d(dma, dma_make_ptr(weights, s.weights), weight * 2048);
            work_queue_run(wp, subpixel_input, &s, op->n_threads);
            dma_queue_flush(dma);
            unsigned slot = 0;
            for (unsigned oc = 0; oc < ocb; oc += step, slot ^= 1) {
                job[slot] = s;
                job[slot].nt = hex_smin(step, ocb - oc);
                job[slot].oc0 = oc * 32;
                job[slot].b = weights + slot * weight * TILE;
                job[slot].c = results + slot * 4 * s.tx * s.ty * step * TILE;
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(subpixel_mm, &job[slot]));
                if (oc + step < ocb)
                    dma_queue_push_single_1d(dma,
                                             dma_make_ptr(weights + (1 - slot) * weight * TILE,
                                                          s.weights + (oc + step) * 16 * icb * TILE),
                                             hex_smin(step, ocb - oc - step) * 16 * icb * 2048);
                if (oc)
                    work_queue_run(wp, subpixel_store, &job[1 - slot], op->n_threads);
                hmx_queue_pop(ctx->hmx_queue);
                dma_queue_flush(dma);
            }
            work_queue_run(wp, subpixel_store, &job[1 - slot], op->n_threads);
        }
    return HTP_STATUS_OK;
}
