#ifndef HVX_ROPE_H
#define HVX_ROPE_H

#include "hvx-base.h"

static inline HVX_VectorPair hvx_rope_pair(HVX_Vector x, HVX_Vector y, HVX_VectorPair cs) {
    const HVX_Vector c = Q6_V_lo_W(cs);
    const HVX_Vector s = Q6_V_hi_W(cs);
    const hvx_acc_t a = hvx_acc_sub(hvx_acc_mul_f32(x, c), hvx_acc_mul_f32(y, s));
    const hvx_acc_t b = hvx_acc_add(hvx_acc_mul_f32(x, s), hvx_acc_mul_f32(y, c));
    return Q6_W_vcombine_VV(hvx_acc_finish(b), hvx_acc_finish(a));
}

// Split-half rotary embedding. Theta has one [cos, -sin, sin, cos] matrix per pair.
// Each vector of coefficients covers eight pairs. Copy the unrotated suffix verbatim.
static inline void hvx_rope_neox_f32(float * dst, const float * src, const float * theta,
                                     uint32_t dim, uint32_t pairs) {
    for (uint32_t i = (2 * pairs) & ~31u; i < dim; i += 32) {
        hvx_vmem(dst + i) = hvx_vmemu(src + i);
    }
    // A three-vector prefix splits halfway through the middle vector. Use
    // two overlapping windows so all three stores are full, aligned vectors.
    if (2 * pairs == 3 * VLEN_FP32) {
        const HVX_UVector * t = (const HVX_UVector *) theta;
        HVX_Vector l = Q6_V_lo_W(Q6_W_vdeal_VVR(t[1], t[0], -4));
        HVX_Vector m = Q6_V_lo_W(Q6_W_vdeal_VVR(t[3], t[2], -4));
        HVX_Vector h = Q6_V_lo_W(Q6_W_vdeal_VVR(t[5], t[4], -4));
        HVX_Vector x = hvx_vmemu(src);
        HVX_Vector y = hvx_vmemu(src + VLEN_FP32);
        HVX_Vector z = hvx_vmemu(src + 2 * VLEN_FP32);
        HVX_VectorPair a = hvx_rope_pair(x, Q6_V_valign_VVR(z, y, 64), Q6_W_vdeal_VVR(m, l, -4));
        HVX_VectorPair b = hvx_rope_pair(Q6_V_valign_VVR(y, x, 64), z, Q6_W_vdeal_VVR(h, m, -4));
        hvx_vmem(dst) = Q6_V_lo_W(a);
        hvx_vmem(dst + VLEN_FP32) = Q6_V_valign_VVR(Q6_V_hi_W(a), Q6_V_lo_W(b), 64);
        hvx_vmem(dst + 2 * VLEN_FP32) = Q6_V_hi_W(b);
        return;
    }
    for (uint32_t i = 0; i < pairs; i += 32) {
        const uint32_t n = hex_smin(32, pairs - i);
        const HVX_UVector * t = (const HVX_UVector *) (theta + 4 * i);
        const HVX_Vector zero = Q6_V_vzero();
        HVX_VectorPair lo = Q6_W_vdeal_VVR(n > 8 ? t[1] : zero, t[0], -4);
        HVX_VectorPair hi = Q6_W_vdeal_VVR(n > 24 ? t[3] : zero, n > 16 ? t[2] : zero, -4);
        HVX_VectorPair cs = Q6_W_vdeal_VVR(Q6_V_lo_W(hi), Q6_V_lo_W(lo), -4);
        HVX_VectorPair out = hvx_rope_pair(hvx_vmemu(src + i), hvx_vmemu(src + pairs + i), cs);
        hvx_vec_store_a(dst + i, n * sizeof(float), Q6_V_lo_W(out));
        hvx_vec_store_u(dst + pairs + i, n * sizeof(float), Q6_V_hi_W(out));
    }
}

#endif
