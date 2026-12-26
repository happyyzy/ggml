#ifndef HTP_FLASH_ATTN_OPS_H
#define HTP_FLASH_ATTN_OPS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

#ifdef __cplusplus
extern "C" {
#endif

// Tile constants (mirrored from hmx-utils.h for use on host side if needed)
#define HTP_FA_HMX_TILE_SIZE   2048
#define HMX_FP16_TILE_SIZE     2048
#define HMX_FP16_TILE_N_ROWS   32
#define HMX_FP16_TILE_N_COLS   32
#define HMX_FP16_TILE_N_ELMS   1024

#define HVX_FA_DMA_CACHE_SIZE  128
#define HMX_FA_DMA_CACHE_SIZE  4
#define HMX_FA_SOFTMAX_TILES   4  // score tiles processed together by fa_softmax_pairs


#define HTP_FA_M_INITIAL_VAL  -10000.0f

enum htp_fa_kernel_type {
    HTP_FA_KERNEL_UNSUPPORTED = 0,
    HTP_FA_KERNEL_HVX,
    HTP_FA_KERNEL_HMX
};

struct htp_fa_kernel_params {
    uint8_t  kernel_type;        // enum htp_fa_kernel_type
    uint8_t  is_q_fp32;          // 1 = Q type is F32, 0 = F16
    uint8_t  is_dst_fp32;        // 1 = dst type is F32, 0 = F16
    uint8_t  n_threads;          // Number of threads to run

    // Common parameters
    uint16_t Br;
    uint16_t Bc;
    uint16_t n_kv_blocks;        // also HVX's n_blocks
    uint16_t G;                  // GQA factor (n_heads / n_kv_heads)

    float    scale;
    float    max_bias;
    float    logit_softcap;
    uint32_t vtcm_size;

    uint32_t qrows;
    uint32_t qrows_per_thread;
    uint32_t qrow_start;
    float    m0;
    float    m1;
    uint32_t n_head_log2;

    struct fastdiv_values src3_div2;
    struct fastdiv_values src3_div3;

    struct fastdiv_values broadcast_rk2;
    struct fastdiv_values broadcast_rk3;
    struct fastdiv_values broadcast_rv2;
    struct fastdiv_values broadcast_rv3;

    union {
        struct {
            uint32_t g_br;
            uint32_t inplace_softmax;
            uint32_t kv_cache_rows;  // 0 for streaming, otherwise padded K/V length
            int32_t  mask_broadcast;
            int32_t  pipeline;
            struct fastdiv_values div_G;
        } hmx;
        struct {
            uint32_t size_q_row_padded;
            uint32_t size_k_row_padded;
            uint32_t size_v_row_padded;
            struct fastdiv_values src0_div21;
            struct fastdiv_values src0_div1;
        } hvx;
    } u;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_fa_kernel_params) <= 128, "htp_fa_kernel_params is too large for kernel_params blob");
#endif

// VTCM region layout for the HMX flash-attention kernel.
//
// Single source of truth for both the host (which needs the total size to pick a
// (Br, Bc) tiling that fits the VTCM budget) and the device (which needs the actual
// byte offsets to place each scratch buffer). Building the layout once and reading
// offsets/total from it makes host estimate and device allocation impossible to
// desync -- previously they were duplicated formulas in two files and drifted.
//
// All fields are byte offsets / byte sizes -- no HVX_Vector type is named here so the
// header stays host-includable. The device casts (base + off_*) to the proper type.
// Unused optional buffers have offset zero and are mapped to NULL on the device.
struct hmx_fa_vtcm_layout {
    // Byte offsets from vtcm_base for each region.
    size_t off_q_tiles;
    size_t off_q_dma;
    size_t off_o_tiles[2];
    size_t off_k_fp16[2];
    size_t off_v_fp16[2];
    size_t off_k_tiles[2];
    size_t off_v_tiles[2];
    size_t off_s_tiles[2];
    size_t off_p_tiles[2];
    size_t off_d_tiles[2];
    size_t off_d_inv_l;
    size_t off_m_vec;
    size_t off_l_vec;
    size_t off_row_bufs;
    size_t off_hmx_scales_id;
    size_t off_hmx_scales_qk;
    size_t off_mask_buf;
    size_t off_slopes;

    // Region byte sizes reused by the device at runtime (not just for allocation).
    size_t q_tile_bytes;
    size_t o_tile_bytes;
    size_t s_tile_bytes;       // S and P tiles (same size)
    size_t d_tile_bytes;       // d_tiles[0..1] + d_inv_l, allocated back to back
    size_t m_line_bytes;       // one mask row
    size_t m_buf_slot_bytes;   // one dma_cache slot = align_up(Br * m_line_bytes, 4096)
    size_t col_vec_bytes;

    // Derived strides.
    size_t row_buf_stride;       // HVX vectors (128B) per row buffer
    size_t mask_buf_row_stride;  // __fp16 elements per row in the mask buffer

    bool   pipeline;
    size_t total_bytes;
};

// Build the VTCM layout.

static inline void hmx_fa_vtcm_layout_build(struct hmx_fa_vtcm_layout * L,
                                       size_t gqa_factor, size_t DK, size_t DV,
                                       size_t Br, size_t Bc, size_t n_threads, bool pipeline, bool is_q_fp32, bool inplace, size_t cache_rows) {
    const size_t g_br         = hex_align_up(gqa_factor * Br, HMX_FP16_TILE_N_ROWS);
    const size_t q_tile_size  = hex_align_up(g_br * DK   * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t o_tile_size  = hex_align_up(g_br * DV   * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t kv_rows      = cache_rows ? cache_rows : Bc;
    const size_t k_tile_size  = hex_align_up(kv_rows * DK   * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t v_tile_size  = hex_align_up(kv_rows * DV   * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t s_tile_size  = hex_align_up(g_br * Bc   * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);

    // The rescale matrices are diagonal: the HMX kernels only ever load the g_br/32
    // tiles that sit on the diagonal, so store just those, packed back to back with
    // a stride of one tile.  The old [g_br, g_br] square layout allocated g_br/32
    // times more than it used, which is also why a second D buffer was unaffordable.
    const size_t d_tile_size = (g_br / HMX_FP16_TILE_N_ROWS) * HTP_FA_HMX_TILE_SIZE;

    const size_t q_dma_size   = hex_align_up(g_br * DK * (is_q_fp32 ? sizeof(float) : sizeof(__fp16)), 128);
    const size_t k_dma_size   = hex_align_up(Bc * hex_round_up(DK * sizeof(__fp16), 128), 128);
    const size_t v_dma_size   = hex_align_up(Bc * hex_round_up(DV * sizeof(__fp16), 128), 128);
    const size_t col_vec_size = hex_align_up(g_br * sizeof(float),  256);
    const size_t row_vec_size = inplace ? 0 : hex_align_up(Bc * sizeof(__fp16), 256);
    const size_t m_line_size  = hex_align_up(Bc   * sizeof(__fp16), 128);
    const size_t m_buf_slot   = hex_align_up(Br * m_line_size, 256);
    const size_t m_buf_size   = inplace ? 0 : m_buf_slot * HMX_FA_DMA_CACHE_SIZE;
    const size_t slopes_size  = hex_align_up(g_br * sizeof(__fp16), 128);

    size_t off = 0;

    // Group A (Part 1 - HMX Tiled buffers)
    VTCM_LAYOUT_ALLOC(off, off_q_tiles,       q_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_o_tiles[0],    o_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_o_tiles[1],    o_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_d_tiles[0],    d_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_d_tiles[1], d_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off, off_d_inv_l,       d_tile_size);

    // Group B tiles must be 2KB aligned
    size_t off_group_b_c = hex_align_up(off, HTP_FA_HMX_TILE_SIZE);

    // Group B: Packed K/V and compute buffers
    size_t off_group_b = off_group_b_c;
    VTCM_LAYOUT_ALLOC(off_group_b, off_k_tiles[0], k_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_k_tiles[1], k_tile_size, pipeline && !cache_rows);
    VTCM_LAYOUT_ALLOC(off_group_b, off_v_tiles[0], v_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_v_tiles[1], v_tile_size, pipeline && !cache_rows);
    VTCM_LAYOUT_ALLOC(off_group_b, off_s_tiles[0],    s_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_s_tiles[1], s_tile_size, pipeline);
    // The HMX queue consumes P[i-1] before overwriting that slot with S[i+1].
    if (inplace) {
        L->off_p_tiles[0] = L->off_s_tiles[0];
        L->off_p_tiles[1] = L->off_s_tiles[1];
    } else {
        VTCM_LAYOUT_ALLOC(off_group_b, off_p_tiles[0],    s_tile_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_p_tiles[1], s_tile_size, pipeline);
    }
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_row_bufs, row_vec_size * 2 * n_threads, !inplace);

    const size_t group_b_size = off_group_b - off_group_b_c;

    // A cached head must survive the next Q DMA, so only S/P can be reused.
    size_t off_group_c = cache_rows ? L->off_s_tiles[0] : off_group_b_c;
    VTCM_LAYOUT_ALLOC(off_group_c, off_q_dma,         q_dma_size);

    const size_t group_c_size = off_group_c - off_group_b_c;

    off = off_group_b_c + hex_smax(group_b_size, group_c_size);

    // Group A (Part 2 - remaining non-HMX buffers)
    VTCM_LAYOUT_ALLOC(off, off_k_fp16[0],     k_dma_size);
    VTCM_LAYOUT_ALLOC(off, off_k_fp16[1],     k_dma_size);
    VTCM_LAYOUT_ALLOC(off, off_v_fp16[0],     v_dma_size);
    VTCM_LAYOUT_ALLOC(off, off_v_fp16[1],     v_dma_size);
    VTCM_LAYOUT_ALLOC(off, off_m_vec,         col_vec_size);
    VTCM_LAYOUT_ALLOC(off, off_l_vec,         col_vec_size);
    VTCM_LAYOUT_ALLOC(off, off_hmx_scales_id, 256);
    VTCM_LAYOUT_ALLOC(off, off_hmx_scales_qk, 256);
    VTCM_LAYOUT_ALLOC(off, off_mask_buf,      m_buf_size);
    VTCM_LAYOUT_ALLOC(off, off_slopes,        slopes_size);

    L->q_tile_bytes        = q_tile_size;
    L->o_tile_bytes        = o_tile_size;
    L->col_vec_bytes       = col_vec_size;
    L->s_tile_bytes        = s_tile_size;
    // Measured from the actual offsets rather than assumed to be N * d_tile_size, so
    // that inserting a region between them (or adding padding to VTCM_LAYOUT_ALLOC)
    // cannot silently leave the tail of the run unzeroed.
    L->d_tile_bytes        = (L->off_d_inv_l + d_tile_size) - L->off_d_tiles[0];
    L->m_line_bytes        = m_line_size;
    L->m_buf_slot_bytes    = m_buf_slot;
    L->row_buf_stride      = row_vec_size / 128;
    L->mask_buf_row_stride = m_line_size / sizeof(__fp16);
    L->pipeline            = pipeline;
    L->total_bytes         = off;
}

// Exact VTCM usage for a given (gqa_factor, DK, DV, Br, Bc) configuration.
static inline size_t hmx_fa_compute_vtcm_usage(size_t gqa_factor, size_t DK, size_t DV, size_t Br, size_t Bc, size_t n_threads,
                                               bool pipeline, bool is_q_fp32, bool inplace, size_t cache_rows) {
    struct hmx_fa_vtcm_layout L;
    hmx_fa_vtcm_layout_build(&L, gqa_factor, DK, DV, Br, Bc, n_threads, pipeline, is_q_fp32, inplace, cache_rows);
    return L.total_bytes;
}

#define FA_HVX_BLOCK_SIZE 64

static inline size_t hvx_fa_compute_vtcm_usage(size_t DK, size_t DV, bool is_q_fp32, bool has_mask, size_t n_threads) {
    const size_t size_q_row_padded = hex_round_up(DK * (is_q_fp32 ? 4 : 2), 128);
    const size_t size_k_row_padded = hex_round_up(DK * sizeof(__fp16), 128);
    const size_t size_v_row_padded = hex_round_up(DV * sizeof(__fp16), 128);

    const size_t size_q_block = size_q_row_padded * 1;
    const size_t size_k_block = size_k_row_padded * FA_HVX_BLOCK_SIZE;
    const size_t size_v_block = size_v_row_padded * FA_HVX_BLOCK_SIZE;
    const size_t size_m_block = hex_round_up(FA_HVX_BLOCK_SIZE * sizeof(__fp16), 128);
    const size_t size_vkq_acc = hex_round_up(DV * sizeof(float), 128);

    const size_t size_per_thread = size_q_block * 1
                                 + size_k_block * 2
                                 + size_v_block * 2
                                 + (has_mask ? size_m_block * HVX_FA_DMA_CACHE_SIZE : 0)
                                 + size_vkq_acc;

    return size_per_thread * n_threads;
}

#define FA_MIN_KV_BLOCKS 3

// Use four HMX column tiles per in-place softmax iteration. A row group
// covers 64 queries per HVX worker, including the heads expanded by GQA.
static inline int hmx_fa_find_chunk_size(struct htp_fa_kernel_params * p, size_t DK, size_t DV,
                                         size_t qo_len, size_t kv_len, size_t vtcm_budget, size_t n_threads) {
    const bool inplace = p->u.hmx.inplace_softmax;
    const size_t G = p->G;
    const size_t bc_unit = HMX_FP16_TILE_N_COLS * (inplace ? HMX_FA_SOFTMAX_TILES : 2);
    const size_t kv_groups = inplace ? hmx_ceil_div(kv_len, bc_unit) : hex_smax(1, kv_len / bc_unit);
    const bool pipeline = n_threads >= 2 && kv_groups >= FA_MIN_KV_BLOCKS;
    const size_t row_groups = hmx_ceil_div(qo_len * G, 64);
    // Even a single K/V block can use multiple HVX workers across its rows.
    const size_t workers = pipeline ? n_threads : (inplace && row_groups > 1 ? hex_smin(n_threads, row_groups) : 1);
    const size_t br_unit = inplace ? hex_smax(1, 64 / G) : hmx_ceil_div(HMX_FP16_TILE_N_ROWS, G);
    const size_t Br_max = inplace ? hex_align_up(qo_len, br_unit) : hex_smax(br_unit, hex_align_down(qo_len, br_unit));
    const size_t Bc_max = bc_unit * (pipeline ? kv_groups / FA_MIN_KV_BLOCKS : kv_groups);

    p->n_threads = workers;
    p->u.hmx.pipeline = pipeline;
    size_t best_cost = SIZE_MAX, best_mn = 0;
    for (size_t r = br_unit; r <= Br_max; r += br_unit) {
        const size_t Br = inplace ? hex_smin(r, qo_len) : r;
        const size_t q_blocks = hmx_ceil_div(qo_len, Br);
        const size_t vecs_per_t = hmx_ceil_div(Br * G, 64 * workers);
        const size_t last_rows = (qo_len - Br * (q_blocks - 1)) * G;
        const size_t waves = (q_blocks - 1) * vecs_per_t + hmx_ceil_div(last_rows, 64 * workers);
        for (size_t Bc = bc_unit; Bc <= Bc_max; Bc += bc_unit) {
            // The streaming layout grows monotonically with either block size.
            size_t bytes = hmx_fa_compute_vtcm_usage(G, DK, DV, Br, Bc, workers, pipeline, p->is_q_fp32, inplace, 0);
            if (bytes > vtcm_budget) {
                if (Bc == bc_unit) {
                    return best_mn ? 0 : -1;
                }
                break;
            }

            const size_t kv_blocks = hmx_ceil_div(kv_len, Bc);
            size_t cached = 0;
            size_t cost;
            if (inplace) {
                if (pipeline && q_blocks > 1) {
                    const size_t padded = kv_blocks * Bc;
                    const size_t full = hmx_fa_compute_vtcm_usage(G, DK, DV, Br, Bc, workers, pipeline,
                                                                 p->is_q_fp32, inplace, padded);
                    if (full <= vtcm_budget) {
                        cached = padded;
                        bytes = full;
                    }
                }
                // Charge Q/O and block launches, softmax work on the busiest
                // worker (including the pipeline ends), and K/V packing passes.
                const size_t passes = cached ? 1 : q_blocks;
                cost = q_blocks * (2 + kv_blocks) + waves * (kv_groups + kv_blocks + 2 * (Bc / bc_unit))
                     + 2 * passes * kv_groups;
            } else {
                // Original cost model for the row-buffer softmax.
                cost = q_blocks * (800 + kv_blocks * (200 + 600 * vecs_per_t));
            }

            const size_t mn = Br * Bc;
            if (cost < best_cost || (cost == best_cost && mn > best_mn)) {
                best_cost = cost;
                best_mn = mn;
                p->Br = Br;
                p->Bc = Bc;
                p->n_kv_blocks = kv_blocks;
                p->u.hmx.g_br = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);
                p->u.hmx.kv_cache_rows = cached;
                p->vtcm_size = bytes;
            }
        }
    }

    return best_mn ? 0 : -1;
}

#ifdef __cplusplus
}
#endif

#endif /* HTP_FLASH_ATTN_OPS_H */
