#include "common.cuh"

// Zero-copy Block-Bidirectional Full-Attention (head_dim=256, GQA 16:4)
// + Vision Bidirectional Varlen Attention (head_dim=72, 16 heads)
//
// BF16 Tensor Core FlashAttention-2 (sm_86 Ampere, sm_89 Ada, sm_120 Blackwell):
//   - Native PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` +
//     `ldmatrix.sync.aligned.m8n8.x2(.trans).shared.b16`
//   - 4:1 GQA head packing into MMA's M=16 dimension (`4 q_tokens x 4 GQA heads = 16 rows/warp`):
//       * Prefill: 4 warps/CTA = 16 q_tokens x 4 GQA heads = 64 rows/CTA (64 FLOPs/byte!)
//       * Suffix:  2 warps/CTA =  8 q_tokens x 4 GQA heads = 32 rows/CTA (high SM occupancy on Ada 142 SMs!)
//   - Vision D=72: 4 warps/CTA = 64 q_tokens/CTA, padded to D=80 (stride 88, 0 bank conflicts!)
//   - Padded shared memory strides (+8 bf16) -> 16B aligned `uint4` loads & ZERO bank conflicts on `ldmatrix`
//   - 100% branch-free warp reductions & deterministic per-branch execution -> 0.000e0 batch invariance!

static constexpr int ATTN_D = 256;
static constexpr int ATTN_D_STRIDE = 264; // +8 bf16 padding -> 16B aligned & 0 smem bank conflicts
static constexpr int ATTN_BK = 32;
static constexpr int ATTN_PREFILL_WARPS = 4; // 4 warps x 4 q_tokens = 16 q_tokens (x4 GQA = 64 rows)/CTA
static constexpr int ATTN_SUFFIX_WARPS  = 2; // 2 warps x 4 q_tokens =  8 q_tokens (x4 GQA = 32 rows)/CTA
static constexpr int ATTN_WARPS_GEN     = 4; // fallback for non-4:1 GQA

__device__ __forceinline__ uint32_t pack_bf162_u32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// Cooperative uint4 load of [tile_len, 256] K/V tile into padded smem[ATTN_BK][ATTN_D_STRIDE],
// zeroing any tail rows [tile_len .. ATTN_BK) so padded MMA lanes never touch NaN/garbage.
__device__ __forceinline__ void load_kv_tile_headmajor_d256(
    __nv_bfloat16 (&s_k)[ATTN_BK][ATTN_D_STRIDE],
    __nv_bfloat16 (&s_v)[ATTN_BK][ATTN_D_STRIDE],
    const __nv_bfloat16* __restrict__ kh_k,
    const __nv_bfloat16* __restrict__ kh_v,
    int k_base,
    int tile_len
) {
    constexpr int VEC_PER_ROW = ATTN_D / 8; // 32
    int total_vec = tile_len * VEC_PER_ROW;
    for (int idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
        int row = idx >> 5;
        int col8 = (idx & 31) << 3;
        int64_t off = (int64_t)(k_base + row) * ATTN_D + col8;
        *reinterpret_cast<uint4*>(&s_k[row][col8]) = *reinterpret_cast<const uint4*>(&kh_k[off]);
        *reinterpret_cast<uint4*>(&s_v[row][col8]) = *reinterpret_cast<const uint4*>(&kh_v[off]);
    }
    if (tile_len < ATTN_BK) {
        int full_vec = ATTN_BK * VEC_PER_ROW;
        uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = total_vec + threadIdx.x; idx < full_vec; idx += blockDim.x) {
            int row = idx >> 5;
            int col8 = (idx & 31) << 3;
            *reinterpret_cast<uint4*>(&s_k[row][col8]) = zero4;
            *reinterpret_cast<uint4*>(&s_v[row][col8]) = zero4;
        }
    }
}

__device__ __forceinline__ void load_kv_tile_tokmajor_d256(
    __nv_bfloat16 (&s_k)[ATTN_BK][ATTN_D_STRIDE],
    __nv_bfloat16 (&s_v)[ATTN_BK][ATTN_D_STRIDE],
    const __nv_bfloat16* __restrict__ k_suf,
    const __nv_bfloat16* __restrict__ v_suf,
    int s_start,
    int k_base,
    int tile_len,
    int num_kv_heads,
    int kh
) {
    constexpr int VEC_PER_ROW = ATTN_D / 8; // 32
    int total_vec = tile_len * VEC_PER_ROW;
    for (int idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
        int row = idx >> 5;
        int col8 = (idx & 31) << 3;
        int64_t off = ((int64_t)(s_start + k_base + row) * num_kv_heads + kh) * ATTN_D + col8;
        *reinterpret_cast<uint4*>(&s_k[row][col8]) = *reinterpret_cast<const uint4*>(&k_suf[off]);
        *reinterpret_cast<uint4*>(&s_v[row][col8]) = *reinterpret_cast<const uint4*>(&v_suf[off]);
    }
    if (tile_len < ATTN_BK) {
        int full_vec = ATTN_BK * VEC_PER_ROW;
        uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = total_vec + threadIdx.x; idx < full_vec; idx += blockDim.x) {
            int row = idx >> 5;
            int col8 = (idx & 31) << 3;
            *reinterpret_cast<uint4*>(&s_k[row][col8]) = zero4;
            *reinterpret_cast<uint4*>(&s_v[row][col8]) = zero4;
        }
    }
}

// Tensor Core FlashAttention-2 tile step for D=256, BK=32 (16 query rows per warp).
// Branch-free warp shuffles -> 100% safe under independent thread scheduling for causal & bidirectional!
__device__ __forceinline__ void attn_tc_tile_step_d256(
    const __nv_bfloat16 (&s_k)[ATTN_BK][ATTN_D_STRIDE],
    const __nv_bfloat16 (&s_v)[ATTN_BK][ATTN_D_STRIDE],
    const uint32_t q_frag[16][4],
    float o_acc[32][4],
    float& m_i0,
    float& l_i0,
    float& m_i1,
    float& l_i1,
    int lane,
    int k_base,
    int tile_len,
    int q_tok0,
    int q_tok1,
    int is_causal
) {
    int tid = lane & 3;
    float s_val[4][4];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        s_val[nb][0] = 0.0f; s_val[nb][1] = 0.0f;
        s_val[nb][2] = 0.0f; s_val[nb][3] = 0.0f;
    }

    // 1) S = Q @ K^T [16 x 32] via 64 mma.m16n8k16 instructions
    int k_row_lane = lane & 7;
    int k_col_hi = ((lane >> 3) & 1) << 3;
    #pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
        int k_col_off = kc * 16 + k_col_hi;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            uint32_t b0, b1;
            ldmatrix_x2(b0, b1, &s_k[nb * 8 + k_row_lane][k_col_off]);
            mma_m16n8k16_bf16(
                s_val[nb][0], s_val[nb][1], s_val[nb][2], s_val[nb][3],
                q_frag[kc][0], q_frag[kc][1], q_frag[kc][2], q_frag[kc][3],
                b0, b1,
                s_val[nb][0], s_val[nb][1], s_val[nb][2], s_val[nb][3]
            );
        }
    }

    // 2) Scale, mask, and branch-free online softmax (only 2 XOR shuffles per row!)
    constexpr float SCALE = 0.0625f; // 1 / sqrt(256)
    float rmax0 = -1e30f;
    float rmax1 = -1e30f;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        int c0 = nb * 8 + 2 * tid;
        int c1 = c0 + 1;
        bool v0_0 = (c0 < tile_len) && (!is_causal || (k_base + c0) <= q_tok0);
        bool v0_1 = (c1 < tile_len) && (!is_causal || (k_base + c1) <= q_tok0);
        bool v1_0 = (c0 < tile_len) && (!is_causal || (k_base + c0) <= q_tok1);
        bool v1_1 = (c1 < tile_len) && (!is_causal || (k_base + c1) <= q_tok1);

        s_val[nb][0] = v0_0 ? (s_val[nb][0] * SCALE) : -1e30f;
        s_val[nb][1] = v0_1 ? (s_val[nb][1] * SCALE) : -1e30f;
        s_val[nb][2] = v1_0 ? (s_val[nb][2] * SCALE) : -1e30f;
        s_val[nb][3] = v1_1 ? (s_val[nb][3] * SCALE) : -1e30f;

        rmax0 = fmaxf(rmax0, fmaxf(s_val[nb][0], s_val[nb][1]));
        rmax1 = fmaxf(rmax1, fmaxf(s_val[nb][2], s_val[nb][3]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

    bool has0 = (rmax0 > -1e29f);
    float m_new0 = has0 ? fmaxf(m_i0, rmax0) : m_i0;
    float alpha0 = (has0 && m_i0 > -1e29f) ? expf(m_i0 - m_new0) : (has0 ? 0.0f : 1.0f);
    float p0[4][2];
    float l_tile0 = 0.0f;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        p0[nb][0] = (has0 && s_val[nb][0] > -1e29f) ? expf(s_val[nb][0] - m_new0) : 0.0f;
        p0[nb][1] = (has0 && s_val[nb][1] > -1e29f) ? expf(s_val[nb][1] - m_new0) : 0.0f;
        l_tile0 += p0[nb][0] + p0[nb][1];
    }
    l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
    l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
    l_i0 = l_i0 * alpha0 + l_tile0;
    m_i0 = m_new0;

    bool has1 = (rmax1 > -1e29f);
    float m_new1 = has1 ? fmaxf(m_i1, rmax1) : m_i1;
    float alpha1 = (has1 && m_i1 > -1e29f) ? expf(m_i1 - m_new1) : (has1 ? 0.0f : 1.0f);
    float p1[4][2];
    float l_tile1 = 0.0f;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        p1[nb][0] = (has1 && s_val[nb][2] > -1e29f) ? expf(s_val[nb][2] - m_new1) : 0.0f;
        p1[nb][1] = (has1 && s_val[nb][3] > -1e29f) ? expf(s_val[nb][3] - m_new1) : 0.0f;
        l_tile1 += p1[nb][0] + p1[nb][1];
    }
    l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
    l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
    l_i1 = l_i1 * alpha1 + l_tile1;
    m_i1 = m_new1;

    #pragma unroll
    for (int db = 0; db < 32; ++db) {
        o_acc[db][0] *= alpha0;
        o_acc[db][1] *= alpha0;
        o_acc[db][2] *= alpha1;
        o_acc[db][3] *= alpha1;
    }

    // 3) Pack P in-register directly into MMA operand A (zero smem round-trip!) & accumulate O += P @ V
    uint32_t p_a0 = pack_bf162_u32(p0[0][0], p0[0][1]);
    uint32_t p_a1 = pack_bf162_u32(p1[0][0], p1[0][1]);
    uint32_t p_a2 = pack_bf162_u32(p0[1][0], p0[1][1]);
    uint32_t p_a3 = pack_bf162_u32(p1[1][0], p1[1][1]);
    int v_row0 = lane & 15;
    #pragma unroll
    for (int db = 0; db < 32; ++db) {
        uint32_t b0, b1;
        ldmatrix_x2_trans(b0, b1, &s_v[v_row0][db * 8]);
        mma_m16n8k16_bf16(
            o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
            p_a0, p_a1, p_a2, p_a3,
            b0, b1,
            o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3]
        );
    }

    // CTA-uniform skip when tile_len <= 16
    if (tile_len > 16) {
        uint32_t p_b0 = pack_bf162_u32(p0[2][0], p0[2][1]);
        uint32_t p_b1 = pack_bf162_u32(p1[2][0], p1[2][1]);
        uint32_t p_b2 = pack_bf162_u32(p0[3][0], p0[3][1]);
        uint32_t p_b3 = pack_bf162_u32(p1[3][0], p1[3][1]);
        int v_row1 = 16 + (lane & 15);
        #pragma unroll
        for (int db = 0; db < 32; ++db) {
            uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, &s_v[v_row1][db * 8]);
            mma_m16n8k16_bf16(
                o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                p_b0, p_b1, p_b2, p_b3,
                b0, b1,
                o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3]
            );
        }
    }
}

__device__ __forceinline__ void load_q_tc_gqa4_d256(
    const __nv_bfloat16* __restrict__ q,
    uint32_t q_frag[16][4],
    int q_glob0, bool act0, int qh0,
    int q_glob1, bool act1, int qh1,
    int num_q_heads,
    int tid
) {
    const __nv_bfloat16* qp0 = act0 ? (q + ((int64_t)q_glob0 * num_q_heads + qh0) * ATTN_D) : nullptr;
    const __nv_bfloat16* qp1 = act1 ? (q + ((int64_t)q_glob1 * num_q_heads + qh1) * ATTN_D) : nullptr;
    #pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
        int col0 = kc * 16 + 2 * tid;
        int col1 = col0 + 8;
        if (act0) {
            q_frag[kc][0] = *reinterpret_cast<const uint32_t*>(qp0 + col0);
            q_frag[kc][2] = *reinterpret_cast<const uint32_t*>(qp0 + col1);
        } else {
            q_frag[kc][0] = 0u;
            q_frag[kc][2] = 0u;
        }
        if (act1) {
            q_frag[kc][1] = *reinterpret_cast<const uint32_t*>(qp1 + col0);
            q_frag[kc][3] = *reinterpret_cast<const uint32_t*>(qp1 + col1);
        } else {
            q_frag[kc][1] = 0u;
            q_frag[kc][3] = 0u;
        }
    }
}

__device__ __forceinline__ void store_o_tc_gated_d256(
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    const float o_acc[32][4],
    float l_i0, int q_glob0, bool act0, int qh0,
    float l_i1, int q_glob1, bool act1, int qh1,
    int num_q_heads,
    int tid
) {
    if (act0) {
        float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
        int64_t base0 = ((int64_t)q_glob0 * num_q_heads + qh0) * ATTN_D;
        const __nv_bfloat16* gp0 = gate + base0;
        __nv_bfloat16* op0 = out + base0;
        #pragma unroll
        for (int db = 0; db < 32; ++db) {
            int col = db * 8 + 2 * tid;
            float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp0 + col));
            float y0 = (o_acc[db][0] * inv_l0) * sigmoid_f32(fg.x);
            float y1 = (o_acc[db][1] * inv_l0) * sigmoid_f32(fg.y);
            *reinterpret_cast<__nv_bfloat162*>(op0 + col) = __floats2bfloat162_rn(y0, y1);
        }
    }
    if (act1) {
        float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
        int64_t base1 = ((int64_t)q_glob1 * num_q_heads + qh1) * ATTN_D;
        const __nv_bfloat16* gp1 = gate + base1;
        __nv_bfloat16* op1 = out + base1;
        #pragma unroll
        for (int db = 0; db < 32; ++db) {
            int col = db * 8 + 2 * tid;
            float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp1 + col));
            float y0 = (o_acc[db][2] * inv_l1) * sigmoid_f32(fg.x);
            float y1 = (o_acc[db][3] * inv_l1) * sigmoid_f32(fg.y);
            *reinterpret_cast<__nv_bfloat162*>(op1 + col) = __floats2bfloat162_rn(y0, y1);
        }
    }
}

// 1) Prefix Prefill BF16 Tensor Core FlashAttention-2 (4:1 GQA)
//    Grid: (ceil(T / 16), num_kv_heads), blockDim.x = 128 (4 warps = 16 q_tokens x 4 GQA heads)
__global__ __launch_bounds__(128, 2) void attn_prefill_d256_gqa4_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache, // [num_kv_heads, T, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [num_kv_heads, T, 256]
    __nv_bfloat16* __restrict__ out,
    int T,
    int num_q_heads,
    int is_causal
) {
    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;    // 0..7
    int tid = lane & 3;          // 0..3
    int kh = blockIdx.y;

    // Each warp owns 4 query tokens x 4 GQA heads = 16 MMA rows
    int warp_q0 = (blockIdx.x * ATTN_PREFILL_WARPS + wid) * 4;
    int q_tok0 = warp_q0 + (group_id >> 2);      // +0 or +1
    int q_tok1 = warp_q0 + 2 + (group_id >> 2);  // +2 or +3
    int qh0 = kh * 4 + (group_id & 3);
    int qh1 = qh0;
    bool act0 = (q_tok0 < T);
    bool act1 = (q_tok1 < T);

    alignas(16) __shared__ __nv_bfloat16 s_k[ATTN_BK][ATTN_D_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_v[ATTN_BK][ATTN_D_STRIDE];

    uint32_t q_frag[16][4];
    load_q_tc_gqa4_d256(q, q_frag, q_tok0, act0, qh0, q_tok1, act1, qh1, num_q_heads, tid);

    float o_acc[32][4];
    #pragma unroll
    for (int db = 0; db < 32; ++db) {
        o_acc[db][0] = 0.0f; o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f; o_acc[db][3] = 0.0f;
    }
    float m_i0 = -1e30f, l_i0 = 0.0f;
    float m_i1 = -1e30f, l_i1 = 0.0f;

    const __nv_bfloat16* kh_k = k_cache + (int64_t)kh * T * ATTN_D;
    const __nv_bfloat16* kh_v = v_cache + (int64_t)kh * T * ATTN_D;
    int max_k = is_causal ? min(T, (blockIdx.x + 1) * (ATTN_PREFILL_WARPS * 4)) : T;

    for (int k_base = 0; k_base < max_k; k_base += ATTN_BK) {
        int tile_len = min(ATTN_BK, max_k - k_base);
        load_kv_tile_headmajor_d256(s_k, s_v, kh_k, kh_v, k_base, tile_len);
        __syncthreads();

        attn_tc_tile_step_d256(
            s_k, s_v, q_frag, o_acc,
            m_i0, l_i0, m_i1, l_i1,
            lane, k_base, tile_len, q_tok0, q_tok1, is_causal
        );
        __syncthreads();
    }

    store_o_tc_gated_d256(
        gate, out, o_acc,
        l_i0, q_tok0, act0, qh0,
        l_i1, q_tok1, act1, qh1,
        num_q_heads, tid
    );
}

// 2) Zero-Copy 2-Stage Split-KV Ragged Suffix BF16 Tensor Core FlashAttention-2 (4:1 GQA)
//    Grid: (ceil(max_branch_len / 8), num_branches * num_kv_heads), blockDim.x = 64 (2 warps)
__global__ __launch_bounds__(64, 2) void attn_suffix_splitkv_d256_gqa4_tc_kernel(
    const __nv_bfloat16* __restrict__ q_suf,
    const __nv_bfloat16* __restrict__ gate_suf,
    const __nv_bfloat16* __restrict__ k_suf,
    const __nv_bfloat16* __restrict__ v_suf,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ prefix_lens,
    const __nv_bfloat16* const* __restrict__ prefix_k_ptrs,
    const __nv_bfloat16* const* __restrict__ prefix_v_ptrs,
    __nv_bfloat16* __restrict__ out_suf,
    int num_branches,
    int num_q_heads,
    int num_kv_heads,
    int is_causal
) {
    int bk = blockIdx.y;
    int b = bk / num_kv_heads;
    int kh = bk % num_kv_heads;
    if (b >= num_branches) return;

    int s_start = cu_seqlens[b];
    int s_len = cu_seqlens[b + 1] - s_start;
    int q_block_start = blockIdx.x * (ATTN_SUFFIX_WARPS * 4);
    if (q_block_start >= s_len) return;

    int wid = threadIdx.x >> 5;  // 0..1
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;    // 0..7
    int tid = lane & 3;          // 0..3

    int warp_q0 = q_block_start + wid * 4;
    int q_loc0 = warp_q0 + (group_id >> 2);
    int q_loc1 = warp_q0 + 2 + (group_id >> 2);
    int qh0 = kh * 4 + (group_id & 3);
    int qh1 = qh0;
    bool act0 = (q_loc0 < s_len);
    bool act1 = (q_loc1 < s_len);
    int q_glob0 = s_start + q_loc0;
    int q_glob1 = s_start + q_loc1;

    alignas(16) __shared__ __nv_bfloat16 s_k[ATTN_BK][ATTN_D_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_v[ATTN_BK][ATTN_D_STRIDE];

    uint32_t q_frag[16][4];
    load_q_tc_gqa4_d256(q_suf, q_frag, q_glob0, act0, qh0, q_glob1, act1, qh1, num_q_heads, tid);

    float o_acc[32][4];
    #pragma unroll
    for (int db = 0; db < 32; ++db) {
        o_acc[db][0] = 0.0f; o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f; o_acc[db][3] = 0.0f;
    }
    float m_i0 = -1e30f, l_i0 = 0.0f;
    float m_i1 = -1e30f, l_i1 = 0.0f;

    // Stage 1: Shared read-only Prefix KV [0..P_b) (head-major [num_kv_heads, P_b, 256], never causally masked)
    int P_b = prefix_lens[b];
    const __nv_bfloat16* p_k_head = prefix_k_ptrs[b] + (int64_t)kh * P_b * ATTN_D;
    const __nv_bfloat16* p_v_head = prefix_v_ptrs[b] + (int64_t)kh * P_b * ATTN_D;

    for (int k_base = 0; k_base < P_b; k_base += ATTN_BK) {
        int tile_len = min(ATTN_BK, P_b - k_base);
        load_kv_tile_headmajor_d256(s_k, s_v, p_k_head, p_v_head, k_base, tile_len);
        __syncthreads();

        attn_tc_tile_step_d256(
            s_k, s_v, q_frag, o_acc,
            m_i0, l_i0, m_i1, l_i1,
            lane, k_base, tile_len, q_loc0, q_loc1, 0 /* prefix always fully visible */
        );
        __syncthreads();
    }

    // Stage 2: Own Suffix KV [s_start .. s_start + s_len) (token-major [total_T, num_kv_heads, 256])
    int max_sk = is_causal ? min(s_len, q_block_start + ATTN_SUFFIX_WARPS * 4) : s_len;
    for (int k_base = 0; k_base < max_sk; k_base += ATTN_BK) {
        int tile_len = min(ATTN_BK, max_sk - k_base);
        load_kv_tile_tokmajor_d256(s_k, s_v, k_suf, v_suf, s_start, k_base, tile_len, num_kv_heads, kh);
        __syncthreads();

        attn_tc_tile_step_d256(
            s_k, s_v, q_frag, o_acc,
            m_i0, l_i0, m_i1, l_i1,
            lane, k_base, tile_len, q_loc0, q_loc1, is_causal
        );
        __syncthreads();
    }

    store_o_tc_gated_d256(
        gate_suf, out_suf, o_acc,
        l_i0, q_glob0, act0, qh0,
        l_i1, q_glob1, act1, qh1,
        num_q_heads, tid
    );
}

// Generic vectorized fallback helpers for non-4:1 GQA ratios
__device__ __forceinline__ void attn_online_step_d256_gen(
    const __nv_bfloat16 (&s_k)[ATTN_BK][ATTN_D],
    const __nv_bfloat16 (&s_v)[ATTN_BK][ATTN_D],
    const float q_reg[8],
    float acc[8],
    float& m_i,
    float& l_i,
    int lane,
    int limit
) {
    for (int kk = 0; kk < limit; ++kk) {
        uint4 kv4 = *reinterpret_cast<const uint4*>(&s_k[kk][lane * 8]);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv4);
        float dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fk = __bfloat1622float2(k2[p]);
            dot += q_reg[2 * p] * fk.x + q_reg[2 * p + 1] * fk.y;
        }
        dot = warp_reduce_sum(dot);

        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i > -1e29f) ? expf(m_i - m_new) : 0.0f;
        float p_val = expf(dot - m_new);
        l_i = l_i * alpha + p_val;

        uint4 vv4 = *reinterpret_cast<const uint4*>(&s_v[kk][lane * 8]);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fv = __bfloat1622float2(v2[p]);
            acc[2 * p]     = acc[2 * p]     * alpha + p_val * fv.x;
            acc[2 * p + 1] = acc[2 * p + 1] * alpha + p_val * fv.y;
        }
        m_i = m_new;
    }
}

__device__ __forceinline__ void load_q_vec8_scaled(const __nv_bfloat16* ptr, float q_reg[8]) {
    uint4 qv4 = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fq = __bfloat1622float2(q2[p]);
        q_reg[2 * p]     = fq.x * 0.0625f;
        q_reg[2 * p + 1] = fq.y * 0.0625f;
    }
}

__device__ __forceinline__ void store_gated_out_vec8(
    const __nv_bfloat16* g_ptr, __nv_bfloat16* o_ptr, const float acc[8], float l_i
) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 gv4 = *reinterpret_cast<const uint4*>(g_ptr);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv4);
    uint4 ov4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fg = __bfloat1622float2(g2[p]);
        float y0 = (acc[2 * p]     * inv_l) * sigmoid_f32(fg.x);
        float y1 = (acc[2 * p + 1] * inv_l) * sigmoid_f32(fg.y);
        o2[p] = __floats2bfloat162_rn(y0, y1);
    }
    *reinterpret_cast<uint4*>(o_ptr) = ov4;
}

__global__ void attn_prefill_d256_gen_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int is_causal
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_idx = blockIdx.x * ATTN_WARPS_GEN + wid;
    int qh = blockIdx.y;
    int kh = qh / (num_q_heads / num_kv_heads);

    alignas(16) __shared__ __nv_bfloat16 s_k[ATTN_BK][ATTN_D];
    alignas(16) __shared__ __nv_bfloat16 s_v[ATTN_BK][ATTN_D];

    bool active = (q_idx < T);
    float q_reg[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        load_q_vec8_scaled(q + ((int64_t)q_idx * num_q_heads + qh) * ATTN_D + lane * 8, q_reg);
    }

    float m_i = -1e30f, l_i = 0.0f;
    const __nv_bfloat16* kh_k = k_cache + (int64_t)kh * T * ATTN_D;
    const __nv_bfloat16* kh_v = v_cache + (int64_t)kh * T * ATTN_D;
    int max_k = is_causal ? min(T, (blockIdx.x + 1) * ATTN_WARPS_GEN) : T;

    for (int k_base = 0; k_base < max_k; k_base += ATTN_BK) {
        int tile_len = min(ATTN_BK, max_k - k_base);
        int total_vec = tile_len * (ATTN_D / 8);
        for (int idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
            int row = idx >> 5;
            int col8 = (idx & 31) << 3;
            *reinterpret_cast<uint4*>(&s_k[row][col8]) =
                *reinterpret_cast<const uint4*>(&kh_k[(int64_t)(k_base + row) * ATTN_D + col8]);
            *reinterpret_cast<uint4*>(&s_v[row][col8]) =
                *reinterpret_cast<const uint4*>(&kh_v[(int64_t)(k_base + row) * ATTN_D + col8]);
        }
        __syncthreads();
        if (active) {
            int limit = is_causal ? min(tile_len, q_idx - k_base + 1) : tile_len;
            attn_online_step_d256_gen(s_k, s_v, q_reg, acc, m_i, l_i, lane, limit);
        }
        __syncthreads();
    }

    if (active) {
        int64_t off = ((int64_t)q_idx * num_q_heads + qh) * ATTN_D + lane * 8;
        store_gated_out_vec8(gate + off, out + off, acc, l_i);
    }
}

__global__ void attn_suffix_splitkv_d256_gen_kernel(
    const __nv_bfloat16* __restrict__ q_suf,
    const __nv_bfloat16* __restrict__ gate_suf,
    const __nv_bfloat16* __restrict__ k_suf,
    const __nv_bfloat16* __restrict__ v_suf,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ prefix_lens,
    const __nv_bfloat16* const* __restrict__ prefix_k_ptrs,
    const __nv_bfloat16* const* __restrict__ prefix_v_ptrs,
    __nv_bfloat16* __restrict__ out_suf,
    int num_branches,
    int num_q_heads,
    int num_kv_heads,
    int is_causal
) {
    int bh = blockIdx.y;
    int b = bh / num_q_heads;
    int qh = bh % num_q_heads;
    if (b >= num_branches) return;

    int s_start = cu_seqlens[b];
    int s_len = cu_seqlens[b + 1] - s_start;
    int q_block_start = blockIdx.x * ATTN_WARPS_GEN;
    if (q_block_start >= s_len) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_loc = q_block_start + wid;
    bool active = (q_loc < s_len);
    int q_glob = s_start + q_loc;
    int kh = qh / (num_q_heads / num_kv_heads);

    alignas(16) __shared__ __nv_bfloat16 s_k[ATTN_BK][ATTN_D];
    alignas(16) __shared__ __nv_bfloat16 s_v[ATTN_BK][ATTN_D];

    float q_reg[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        load_q_vec8_scaled(q_suf + ((int64_t)q_glob * num_q_heads + qh) * ATTN_D + lane * 8, q_reg);
    }

    float m_i = -1e30f, l_i = 0.0f;
    int P_b = prefix_lens[b];
    const __nv_bfloat16* p_k_head = prefix_k_ptrs[b] + (int64_t)kh * P_b * ATTN_D;
    const __nv_bfloat16* p_v_head = prefix_v_ptrs[b] + (int64_t)kh * P_b * ATTN_D;

    for (int k_base = 0; k_base < P_b; k_base += ATTN_BK) {
        int tile_len = min(ATTN_BK, P_b - k_base);
        int total_vec = tile_len * (ATTN_D / 8);
        for (int idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
            int row = idx >> 5;
            int col8 = (idx & 31) << 3;
            *reinterpret_cast<uint4*>(&s_k[row][col8]) =
                *reinterpret_cast<const uint4*>(&p_k_head[(int64_t)(k_base + row) * ATTN_D + col8]);
            *reinterpret_cast<uint4*>(&s_v[row][col8]) =
                *reinterpret_cast<const uint4*>(&p_v_head[(int64_t)(k_base + row) * ATTN_D + col8]);
        }
        __syncthreads();
        if (active) attn_online_step_d256_gen(s_k, s_v, q_reg, acc, m_i, l_i, lane, tile_len);
        __syncthreads();
    }

    int max_sk = is_causal ? min(s_len, q_block_start + ATTN_WARPS_GEN) : s_len;
    for (int k_base = 0; k_base < max_sk; k_base += ATTN_BK) {
        int tile_len = min(ATTN_BK, max_sk - k_base);
        int total_vec = tile_len * (ATTN_D / 8);
        for (int idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
            int row = idx >> 5;
            int col8 = (idx & 31) << 3;
            int64_t src_off = ((int64_t)(s_start + k_base + row) * num_kv_heads + kh) * ATTN_D + col8;
            *reinterpret_cast<uint4*>(&s_k[row][col8]) = *reinterpret_cast<const uint4*>(&k_suf[src_off]);
            *reinterpret_cast<uint4*>(&s_v[row][col8]) = *reinterpret_cast<const uint4*>(&v_suf[src_off]);
        }
        __syncthreads();
        if (active) {
            int limit = is_causal ? min(tile_len, q_loc - k_base + 1) : tile_len;
            attn_online_step_d256_gen(s_k, s_v, q_reg, acc, m_i, l_i, lane, limit);
        }
        __syncthreads();
    }

    if (active) {
        int64_t off = ((int64_t)q_glob * num_q_heads + qh) * ATTN_D + lane * 8;
        store_gated_out_vec8(gate_suf + off, out_suf + off, acc, l_i);
    }
}

// 3) Vision Bidirectional Varlen BF16 Tensor Core FlashAttention-2 (head_dim=72, padded to 80)
//    Grid: (ceil(max_seg_len / 64), num_segs * num_heads), blockDim.x = 128 (4 warps x 16 q_tokens = 64 tokens/CTA!)
static constexpr int VIS_D        = 72;
static constexpr int VIS_D_STRIDE = 88; // padded from 72 -> 80 (5x16 MMA) + 8 bf16 -> 176B = 44 banks (0 conflicts!)
static constexpr int VIS_VEC8     = VIS_D / 8; // 9
static constexpr int VIS_BK       = 32;
static constexpr int VIS_WARPS    = 4;
static constexpr int VIS_BQ       = VIS_WARPS * 16; // 64 query tokens per CTA!

__global__ __launch_bounds__(128, 4) void vision_attn_varlen_d72_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out,
    int num_segs,
    int num_heads
) {
    int sh = blockIdx.y;
    int seg = sh / num_heads;
    int h = sh % num_heads;
    if (seg >= num_segs) return;

    int s_start = cu_seqlens[seg];
    int s_len = cu_seqlens[seg + 1] - s_start;
    int q_block_start = blockIdx.x * VIS_BQ;
    if (q_block_start >= s_len) return;

    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;    // 0..7
    int tid = lane & 3;          // 0..3

    int q_loc0 = q_block_start + wid * 16 + group_id;
    int q_loc1 = q_loc0 + 8;
    bool act0 = (q_loc0 < s_len);
    bool act1 = (q_loc1 < s_len);
    int q_glob0 = s_start + q_loc0;
    int q_glob1 = s_start + q_loc1;

    // Load Q[16, 72] into 5 k-chunks of 16 (chunk 4 cols 72..79 = 0!)
    uint32_t q_frag[5][4];
    const __nv_bfloat16* qp0 = act0 ? (q + ((int64_t)q_glob0 * num_heads + h) * VIS_D) : nullptr;
    const __nv_bfloat16* qp1 = act1 ? (q + ((int64_t)q_glob1 * num_heads + h) * VIS_D) : nullptr;
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        int col0 = kc * 16 + 2 * tid;
        int col1 = col0 + 8;
        q_frag[kc][0] = act0 ? *reinterpret_cast<const uint32_t*>(qp0 + col0) : 0u;
        q_frag[kc][1] = act1 ? *reinterpret_cast<const uint32_t*>(qp1 + col0) : 0u;
        q_frag[kc][2] = act0 ? *reinterpret_cast<const uint32_t*>(qp0 + col1) : 0u;
        q_frag[kc][3] = act1 ? *reinterpret_cast<const uint32_t*>(qp1 + col1) : 0u;
    }
    // kc == 4 covers cols 64..71 (valid) and 72..79 (zero-padded!)
    q_frag[4][0] = act0 ? *reinterpret_cast<const uint32_t*>(qp0 + 64 + 2 * tid) : 0u;
    q_frag[4][1] = act1 ? *reinterpret_cast<const uint32_t*>(qp1 + 64 + 2 * tid) : 0u;
    q_frag[4][2] = 0u;
    q_frag[4][3] = 0u;

    alignas(16) __shared__ __nv_bfloat16 s_k[VIS_BK][VIS_D_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_v[VIS_BK][VIS_D_STRIDE];

    float o_acc[9][4]; // 9 x 8 = 72 exact output columns!
    #pragma unroll
    for (int db = 0; db < 9; ++db) {
        o_acc[db][0] = 0.0f; o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f; o_acc[db][3] = 0.0f;
    }
    float m_i0 = -1e30f, l_i0 = 0.0f;
    float m_i1 = -1e30f, l_i1 = 0.0f;
    constexpr float SCALE = 0.11785113019775793f; // 1 / sqrt(72)

    int k_row_lane = lane & 7;
    int k_col_hi = ((lane >> 3) & 1) << 3;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k_base = 0; k_base < s_len; k_base += VIS_BK) {
        int tile_len = min(VIS_BK, s_len - k_base);
        // Load [tile_len, 72] via uint4 (9 vec8 per row)
        int total_vec = tile_len * VIS_VEC8;
        for (int idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
            int row = idx / VIS_VEC8;
            int col8 = (idx - row * VIS_VEC8) * 8;
            int64_t off = ((int64_t)(s_start + k_base + row) * num_heads + h) * VIS_D + col8;
            *reinterpret_cast<uint4*>(&s_k[row][col8]) = *reinterpret_cast<const uint4*>(&k[off]);
            *reinterpret_cast<uint4*>(&s_v[row][col8]) = *reinterpret_cast<const uint4*>(&v[off]);
        }
        // Zero cols [72..79] for all 32 rows (1 uint4 per row)
        if (threadIdx.x < VIS_BK) {
            *reinterpret_cast<uint4*>(&s_k[threadIdx.x][72]) = zero4;
            *reinterpret_cast<uint4*>(&s_v[threadIdx.x][72]) = zero4;
        }
        // Zero padded rows [tile_len..31] cols [0..71] on tail tile
        if (tile_len < VIS_BK) {
            int full_vec = VIS_BK * VIS_VEC8;
            for (int idx = total_vec + threadIdx.x; idx < full_vec; idx += blockDim.x) {
                int row = idx / VIS_VEC8;
                int col8 = (idx - row * VIS_VEC8) * 8;
                *reinterpret_cast<uint4*>(&s_k[row][col8]) = zero4;
                *reinterpret_cast<uint4*>(&s_v[row][col8]) = zero4;
            }
        }
        __syncthreads();

        // 1) S = Q @ K^T [16 x 32]
        float s_val[4][4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            s_val[nb][0] = 0.0f; s_val[nb][1] = 0.0f;
            s_val[nb][2] = 0.0f; s_val[nb][3] = 0.0f;
        }
        #pragma unroll
        for (int kc = 0; kc < 5; ++kc) {
            int k_col_off = kc * 16 + k_col_hi;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &s_k[nb * 8 + k_row_lane][k_col_off]);
                mma_m16n8k16_bf16(
                    s_val[nb][0], s_val[nb][1], s_val[nb][2], s_val[nb][3],
                    q_frag[kc][0], q_frag[kc][1], q_frag[kc][2], q_frag[kc][3],
                    b0, b1,
                    s_val[nb][0], s_val[nb][1], s_val[nb][2], s_val[nb][3]
                );
            }
        }

        // 2) Online softmax (bidirectional, masked only on c >= tile_len)
        float rmax0 = -1e30f;
        float rmax1 = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int c0 = nb * 8 + 2 * tid;
            int c1 = c0 + 1;
            s_val[nb][0] = (c0 < tile_len) ? (s_val[nb][0] * SCALE) : -1e30f;
            s_val[nb][1] = (c1 < tile_len) ? (s_val[nb][1] * SCALE) : -1e30f;
            s_val[nb][2] = (c0 < tile_len) ? (s_val[nb][2] * SCALE) : -1e30f;
            s_val[nb][3] = (c1 < tile_len) ? (s_val[nb][3] * SCALE) : -1e30f;
            rmax0 = fmaxf(rmax0, fmaxf(s_val[nb][0], s_val[nb][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_val[nb][2], s_val[nb][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        float m_new0 = fmaxf(m_i0, rmax0);
        float alpha0 = (m_i0 > -1e29f) ? expf(m_i0 - m_new0) : 0.0f;
        float p0[4][2];
        float l_tile0 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            p0[nb][0] = (s_val[nb][0] > -1e29f) ? expf(s_val[nb][0] - m_new0) : 0.0f;
            p0[nb][1] = (s_val[nb][1] > -1e29f) ? expf(s_val[nb][1] - m_new0) : 0.0f;
            l_tile0 += p0[nb][0] + p0[nb][1];
        }
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
        l_i0 = l_i0 * alpha0 + l_tile0;
        m_i0 = m_new0;

        float m_new1 = fmaxf(m_i1, rmax1);
        float alpha1 = (m_i1 > -1e29f) ? expf(m_i1 - m_new1) : 0.0f;
        float p1[4][2];
        float l_tile1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            p1[nb][0] = (s_val[nb][2] > -1e29f) ? expf(s_val[nb][2] - m_new1) : 0.0f;
            p1[nb][1] = (s_val[nb][3] > -1e29f) ? expf(s_val[nb][3] - m_new1) : 0.0f;
            l_tile1 += p1[nb][0] + p1[nb][1];
        }
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
        l_i1 = l_i1 * alpha1 + l_tile1;
        m_i1 = m_new1;

        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            o_acc[db][0] *= alpha0;
            o_acc[db][1] *= alpha0;
            o_acc[db][2] *= alpha1;
            o_acc[db][3] *= alpha1;
        }

        // 3) O += P @ V [16 x 72]
        uint32_t p_a0 = pack_bf162_u32(p0[0][0], p0[0][1]);
        uint32_t p_a1 = pack_bf162_u32(p1[0][0], p1[0][1]);
        uint32_t p_a2 = pack_bf162_u32(p0[1][0], p0[1][1]);
        uint32_t p_a3 = pack_bf162_u32(p1[1][0], p1[1][1]);
        int v_row0 = lane & 15;
        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, &s_v[v_row0][db * 8]);
            mma_m16n8k16_bf16(
                o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                p_a0, p_a1, p_a2, p_a3,
                b0, b1,
                o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3]
            );
        }

        if (tile_len > 16) {
            uint32_t p_b0 = pack_bf162_u32(p0[2][0], p0[2][1]);
            uint32_t p_b1 = pack_bf162_u32(p1[2][0], p1[2][1]);
            uint32_t p_b2 = pack_bf162_u32(p0[3][0], p0[3][1]);
            uint32_t p_b3 = pack_bf162_u32(p1[3][0], p1[3][1]);
            int v_row1 = 16 + (lane & 15);
            #pragma unroll
            for (int db = 0; db < 9; ++db) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, &s_v[v_row1][db * 8]);
                mma_m16n8k16_bf16(
                    o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                    p_b0, p_b1, p_b2, p_b3,
                    b0, b1,
                    o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3]
                );
            }
        }
        __syncthreads();
    }

    if (act0) {
        float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
        __nv_bfloat16* op0 = out + ((int64_t)q_glob0 * num_heads + h) * VIS_D;
        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            int col = db * 8 + 2 * tid;
            *reinterpret_cast<__nv_bfloat162*>(op0 + col) =
                __floats2bfloat162_rn(o_acc[db][0] * inv_l0, o_acc[db][1] * inv_l0);
        }
    }
    if (act1) {
        float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
        __nv_bfloat16* op1 = out + ((int64_t)q_glob1 * num_heads + h) * VIS_D;
        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            int col = db * 8 + 2 * tid;
            *reinterpret_cast<__nv_bfloat162*>(op1 + col) =
                __floats2bfloat162_rn(o_acc[db][2] * inv_l1, o_acc[db][3] * inv_l1);
        }
    }
}

extern "C" {

cudaError_t tusk_attn_prefill_d256(
    const void* q_bf16,
    const void* gate_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    void* out_bf16,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int is_causal,
    cudaStream_t stream
) {
    if (T <= 0) return cudaSuccess;
    if (num_kv_heads <= 0 || num_q_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return cudaErrorInvalidValue;
    }
    if (num_q_heads == num_kv_heads * 4) {
        constexpr int BQ = ATTN_PREFILL_WARPS * 4; // 16 q_tokens/CTA
        dim3 grid((T + BQ - 1) / BQ, num_kv_heads);
        attn_prefill_d256_gqa4_tc_kernel<<<grid, ATTN_PREFILL_WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            T, num_q_heads, is_causal
        );
    } else {
        dim3 grid((T + ATTN_WARPS_GEN - 1) / ATTN_WARPS_GEN, num_q_heads);
        attn_prefill_d256_gen_kernel<<<grid, ATTN_WARPS_GEN * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            T, num_q_heads, num_kv_heads, is_causal
        );
    }
    return cudaGetLastError();
}

cudaError_t tusk_attn_suffix_splitkv_d256(
    const void* q_suf,
    const void* gate_suf,
    const void* k_suf,
    const void* v_suf,
    const int32_t* cu_seqlens,
    const int32_t* prefix_lens,
    const void* const* prefix_k_ptrs,
    const void* const* prefix_v_ptrs,
    void* out_suf,
    int num_branches,
    int max_branch_len,
    int num_q_heads,
    int num_kv_heads,
    int is_causal,
    cudaStream_t stream
) {
    if (num_branches <= 0 || max_branch_len <= 0) return cudaSuccess;
    if (num_kv_heads <= 0 || num_q_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return cudaErrorInvalidValue;
    }
    if (num_q_heads == num_kv_heads * 4) {
        constexpr int BQ = ATTN_SUFFIX_WARPS * 4; // 8 q_tokens/CTA
        dim3 grid((max_branch_len + BQ - 1) / BQ, num_branches * num_kv_heads);
        attn_suffix_splitkv_d256_gqa4_tc_kernel<<<grid, ATTN_SUFFIX_WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_suf),
            reinterpret_cast<const __nv_bfloat16*>(gate_suf),
            reinterpret_cast<const __nv_bfloat16*>(k_suf),
            reinterpret_cast<const __nv_bfloat16*>(v_suf),
            cu_seqlens,
            prefix_lens,
            reinterpret_cast<const __nv_bfloat16* const*>(prefix_k_ptrs),
            reinterpret_cast<const __nv_bfloat16* const*>(prefix_v_ptrs),
            reinterpret_cast<__nv_bfloat16*>(out_suf),
            num_branches, num_q_heads, num_kv_heads, is_causal
        );
    } else {
        dim3 grid((max_branch_len + ATTN_WARPS_GEN - 1) / ATTN_WARPS_GEN, num_branches * num_q_heads);
        attn_suffix_splitkv_d256_gen_kernel<<<grid, ATTN_WARPS_GEN * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_suf),
            reinterpret_cast<const __nv_bfloat16*>(gate_suf),
            reinterpret_cast<const __nv_bfloat16*>(k_suf),
            reinterpret_cast<const __nv_bfloat16*>(v_suf),
            cu_seqlens,
            prefix_lens,
            reinterpret_cast<const __nv_bfloat16* const*>(prefix_k_ptrs),
            reinterpret_cast<const __nv_bfloat16* const*>(prefix_v_ptrs),
            reinterpret_cast<__nv_bfloat16*>(out_suf),
            num_branches, num_q_heads, num_kv_heads, is_causal
        );
    }
    return cudaGetLastError();
}

cudaError_t tusk_vision_attn_varlen_d72(
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const int32_t* cu_seqlens,
    void* out_bf16,
    int num_segs,
    int max_seg_len,
    int num_heads,
    cudaStream_t stream
) {
    if (num_segs <= 0 || max_seg_len <= 0) return cudaSuccess;
    dim3 grid((max_seg_len + VIS_BQ - 1) / VIS_BQ, num_segs * num_heads);
    vision_attn_varlen_d72_tc_kernel<<<grid, VIS_WARPS * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        cu_seqlens,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        num_segs, num_heads
    );
    return cudaGetLastError();
}

} // extern "C"
