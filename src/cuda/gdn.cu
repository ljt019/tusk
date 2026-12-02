#include "common.cuh"

// Static, deterministic GatedDeltaNet kernels (ZERO Triton autotuning!)
// Exact match to transformers==5.19.0 Qwen3_5GatedDeltaNet (modeling_qwen3_5.py:428-653).

// 0) Fused batch-invariant GDN gate projections: computes BOTH in_proj_a [T, V] and in_proj_b [T, V]
//    from normed [T, H] in ONE kernel launch with exact fixed-order fp32 reduction (0.0 batch drift!).
//    Kept separate from FP8/INT8 qkvz_proj intentionally so GDN decay/beta stay strictly batch-invariant.
__global__ void gdn_ab_proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,   // [T, H]
    const __nv_bfloat16* __restrict__ wa,  // [V, H]
    const __nv_bfloat16* __restrict__ wb,  // [V, H]
    __nv_bfloat16* __restrict__ out_a,     // [T, V]
    __nv_bfloat16* __restrict__ out_b,     // [T, V]
    int T,
    int V,
    int H
) {
    // Grid: (T, V), blockDim.x = 128 (4 warps)
    int t = blockIdx.x;
    int vh = blockIdx.y;
    if (t >= T || vh >= V) return;

    const __nv_bfloat16* x_row = x + (int64_t)t * H;
    const __nv_bfloat16* wa_row = wa + (int64_t)vh * H;
    const __nv_bfloat16* wb_row = wb + (int64_t)vh * H;

    float acc_a = 0.0f;
    float acc_b = 0.0f;

    if ((H & 7) == 0) {
        int vec = H >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        const uint4* wa4 = reinterpret_cast<const uint4*>(wa_row);
        const uint4* wb4 = reinterpret_cast<const uint4*>(wb_row);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 xv = x4[i];
            uint4 av = wa4[i];
            uint4 bv = wb4[i];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fx = __bfloat1622float2(x2[p]);
                float2 fa = __bfloat1622float2(a2[p]);
                float2 fb = __bfloat1622float2(b2[p]);
                acc_a += fx.x * fa.x + fx.y * fa.y;
                acc_b += fx.x * fb.x + fx.y * fb.y;
            }
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float fx = bf16_to_f32(x_row[i]);
            acc_a += fx * bf16_to_f32(wa_row[i]);
            acc_b += fx * bf16_to_f32(wb_row[i]);
        }
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    acc_a = warp_reduce_sum(acc_a);
    acc_b = warp_reduce_sum(acc_b);

    __shared__ float sa[4];
    __shared__ float sb[4];
    if (lane == 0) {
        sa[wid] = acc_a;
        sb[wid] = acc_b;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        out_a[(int64_t)t * V + vh] = f32_to_bf16((sa[0] + sa[1]) + (sa[2] + sa[3]));
        out_b[(int64_t)t * V + vh] = f32_to_bf16((sb[0] + sb[1]) + (sb[2] + sb[3]));
    }
}

// 1) Causal depthwise conv1d (kernel_size=4) + SiLU + split QKV from fused qkvz [T, conv_dim + value_dim]
//    NOTE: tokens `t` are on `grid.x` (2^31-1 limit) and channel tiles on `grid.y` (<= 48) so T >= 65536 works!
__global__ void gdn_conv1d_prefix_kernel(
    const __nv_bfloat16* __restrict__ qkvz,       // [T, conv_dim + value_dim]
    const __nv_bfloat16* __restrict__ conv_w,     // [conv_dim, 4]
    __nv_bfloat16* __restrict__ conv_state_out,   // [conv_dim, 3] (optional)
    __nv_bfloat16* __restrict__ q_out,            // [T, key_dim]
    __nv_bfloat16* __restrict__ k_out,            // [T, key_dim]
    __nv_bfloat16* __restrict__ v_out,            // [T, value_dim]
    __nv_bfloat16* __restrict__ z_out,            // [T, value_dim]
    int T,
    int key_dim,
    int value_dim
) {
    int conv_dim = 2 * key_dim + value_dim;
    int total_stride = conv_dim + value_dim;
    int t = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= T) return;

    if (c < conv_dim) {
        const __nv_bfloat16* w = conv_w + c * 4;
        float w0 = bf16_to_f32(w[0]);
        float w1 = bf16_to_f32(w[1]);
        float w2 = bf16_to_f32(w[2]);
        float w3 = bf16_to_f32(w[3]);

        float x0 = (t >= 3) ? bf16_to_f32(qkvz[(int64_t)(t - 3) * total_stride + c]) : 0.0f;
        float x1 = (t >= 2) ? bf16_to_f32(qkvz[(int64_t)(t - 2) * total_stride + c]) : 0.0f;
        float x2 = (t >= 1) ? bf16_to_f32(qkvz[(int64_t)(t - 1) * total_stride + c]) : 0.0f;
        float x3 = bf16_to_f32(qkvz[(int64_t)t * total_stride + c]);

        float y = silu_f32(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
        __nv_bfloat16 y_bf = f32_to_bf16(y);

        if (c < key_dim) {
            q_out[(int64_t)t * key_dim + c] = y_bf;
        } else if (c < 2 * key_dim) {
            k_out[(int64_t)t * key_dim + (c - key_dim)] = y_bf;
        } else {
            v_out[(int64_t)t * value_dim + (c - 2 * key_dim)] = y_bf;
        }

        if (conv_state_out != nullptr && t == T - 1) {
            conv_state_out[c * 3 + 0] = (T >= 3) ? qkvz[(int64_t)(T - 3) * total_stride + c] : f32_to_bf16(0.0f);
            conv_state_out[c * 3 + 1] = (T >= 2) ? qkvz[(int64_t)(T - 2) * total_stride + c] : f32_to_bf16(0.0f);
            conv_state_out[c * 3 + 2] = qkvz[(int64_t)(T - 1) * total_stride + c];
        }
    } else if (c < total_stride) {
        int zc = c - conv_dim;
        z_out[(int64_t)t * value_dim + zc] = qkvz[(int64_t)t * total_stride + c];
    }
}

// Ragged multi-branch suffix conv1d + SiLU + split reading shared read-only prefix conv_states!
__global__ void gdn_conv1d_suffix_ragged_kernel(
    const __nv_bfloat16* __restrict__ qkvz,          // [total_T, conv_dim + value_dim]
    const __nv_bfloat16* __restrict__ conv_w,        // [conv_dim, 4]
    const int32_t* __restrict__ cu_seqlens,          // [num_branches + 1]
    const int32_t* __restrict__ token_to_branch,     // [total_T]
    const __nv_bfloat16* const* __restrict__ prefix_conv_ptrs, // [num_branches] -> [conv_dim, 3]
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ z_out,
    int total_T,
    int key_dim,
    int value_dim
) {
    int conv_dim = 2 * key_dim + value_dim;
    int total_stride = conv_dim + value_dim;
    int t_glob = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (t_glob >= total_T) return;

    if (c < conv_dim) {
        int b = token_to_branch[t_glob];
        int b_start = cu_seqlens[b];
        int t_loc = t_glob - b_start;
        const __nv_bfloat16* p_conv = prefix_conv_ptrs[b];

        const __nv_bfloat16* w = conv_w + c * 4;
        float w0 = bf16_to_f32(w[0]);
        float w1 = bf16_to_f32(w[1]);
        float w2 = bf16_to_f32(w[2]);
        float w3 = bf16_to_f32(w[3]);

        auto get_x = [&](int dt) -> float {
            int loc = t_loc - dt;
            if (loc >= 0) {
                return bf16_to_f32(qkvz[(int64_t)(b_start + loc) * total_stride + c]);
            }
            return p_conv ? bf16_to_f32(p_conv[c * 3 + (3 + loc)]) : 0.0f;
        };

        float y = silu_f32(get_x(3) * w0 + get_x(2) * w1 + get_x(1) * w2 + get_x(0) * w3);
        __nv_bfloat16 y_bf = f32_to_bf16(y);

        if (c < key_dim) {
            q_out[(int64_t)t_glob * key_dim + c] = y_bf;
        } else if (c < 2 * key_dim) {
            k_out[(int64_t)t_glob * key_dim + (c - key_dim)] = y_bf;
        } else {
            v_out[(int64_t)t_glob * value_dim + (c - 2 * key_dim)] = y_bf;
        }
    } else if (c < total_stride) {
        int zc = c - conv_dim;
        z_out[(int64_t)t_glob * value_dim + zc] = qkvz[(int64_t)t_glob * total_stride + c];
    }
}

// 2) Transposed Register-Resident Exact FP32 GatedDeltaNet Recurrence!
//    Geometry: head_k_dim = 128, head_v_dim = 128, V_TILE = 32 -> 4 CTAs per value head.
//    Thread mapping:
//      blockDim.x = 128 (4 warps):
//        lane = threadIdx.x & 31 (0..31) -> contiguous `v_col = v0 + lane`!
//        wid  = threadIdx.x >> 5 (0..3)  -> `k_chunk = wid * 32 .. wid * 32 + 31`!
//    Wins vs old non-transposed kernel:
//      - 100% contiguous 128-byte coalesced HBM loads/stores on S[128, 128] (was 512B-strided!)
//      - ZERO inner-loop warp shuffles (was 160 shuffles/CTA = 1,280 shuffles/head/token!)
//      - 2x fewer CTAs (4/head instead of 8/head) -> halves redundant Q/K/gate work
//      - 4 CTA barriers/step instead of 5 (verified zero smem hazards between iterations)
//      - 100% deterministic, fixed-order FP32 summation across warps `(s0+s1)+(s2+s3)`!
static constexpr int GDN_K_DIM  = 128;
static constexpr int GDN_V_TILE = 32;
static_assert(GDN_K_DIM == 128 && GDN_V_TILE == 32, "elephant-1 GDN head_dim=128");

__global__ void gdn_recurrence_kernel(
    const __nv_bfloat16* __restrict__ q,          // [total_T, num_k_heads, 128]
    const __nv_bfloat16* __restrict__ k,          // [total_T, num_k_heads, 128]
    const __nv_bfloat16* __restrict__ v,          // [total_T, num_v_heads, 128]
    const __nv_bfloat16* __restrict__ a_proj,     // [total_T, num_v_heads]
    const __nv_bfloat16* __restrict__ b_proj,     // [total_T, num_v_heads]
    const __nv_bfloat16* __restrict__ A_log,      // [num_v_heads]
    const __nv_bfloat16* __restrict__ dt_bias,    // [num_v_heads]
    const int32_t* __restrict__ cu_seqlens,       // [num_branches + 1]
    const float* const* __restrict__ init_state_ptrs, // optional [num_branches] -> [num_v_heads, 128, 128]
    float* __restrict__ final_state_out,          // optional [num_branches, num_v_heads, 128, 128]
    __nv_bfloat16* __restrict__ out,              // [total_T, num_v_heads, 128]
    int num_branches,
    int num_k_heads,
    int num_v_heads
) {
    int bh = blockIdx.x;
    int v_tile = blockIdx.y; // 0..3
    int b = bh / num_v_heads;
    int vh = bh % num_v_heads;
    if (b >= num_branches) return;

    int kh = vh / (num_v_heads / num_k_heads); // repeat_interleave(2)
    int tid = threadIdx.x;                     // 0..127
    int wid = tid >> 5;                        // 0..3 -> k_chunk
    int lane = tid & 31;                       // 0..31 -> contiguous v_col
    int v0 = v_tile * GDN_V_TILE;              // 0, 32, 64, 96
    int v_col = v0 + lane;
    int k_base = wid * 32;

    __shared__ float s_q[GDN_K_DIM];           // raw q_t[0..127]
    __shared__ float s_k[GDN_K_DIM];           // raw k_t[0..127]
    __shared__ float s_qnorm[4];
    __shared__ float s_knorm[4];
    __shared__ float s_red[4][GDN_V_TILE];     // 4 warps x 32 contiguous v-cols (zero bank conflicts!)
    __shared__ float s_delta[GDN_V_TILE];

    // Load initial state tile S[k_base..k_base+31, v_col] into registers: 100% coalesced 128B transactions!
    float s[32];
    const float* init_ptr = init_state_ptrs ? init_state_ptrs[b] : nullptr;
    if (init_ptr != nullptr) {
        const float* head_base = init_ptr + (int64_t)vh * (GDN_K_DIM * GDN_K_DIM) + v_col;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = head_base[(int64_t)(k_base + r) * GDN_K_DIM];
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = 0.0f;
        }
    }

    float neg_exp_A = -expf(bf16_to_f32(A_log[vh]));
    float dt_b = bf16_to_f32(dt_bias[vh]);
    constexpr float Q_SCALE = 0.08838834764831845f; // 1.0 / sqrt(128.0)

    int t_start = cu_seqlens[b];
    int t_end = cu_seqlens[b + 1];

    for (int t = t_start; t < t_end; ++t) {
        // Phase 1: Load q_t[tid], k_t[tid] into smem & compute per-warp L2 norms.
        // Safe without end-of-loop barrier because prior iteration's epilogue only reads `s_red`,
        // while this phase only writes `s_q`, `s_k`, `s_qnorm`, `s_knorm`.
        float qt = bf16_to_f32(q[((int64_t)t * num_k_heads + kh) * GDN_K_DIM + tid]);
        float kt = bf16_to_f32(k[((int64_t)t * num_k_heads + kh) * GDN_K_DIM + tid]);
        s_q[tid] = qt;
        s_k[tid] = kt;

        float q_sq = warp_reduce_sum(qt * qt);
        float k_sq = warp_reduce_sum(kt * kt);
        if (lane == 0) {
            s_qnorm[wid] = q_sq;
            s_knorm[wid] = k_sq;
        }
        __syncthreads(); // Barrier 1: s_q, s_k, s_qnorm, s_knorm ready; prior s_red read complete

        float q_scale = rsqrtf((s_qnorm[0] + s_qnorm[1]) + (s_qnorm[2] + s_qnorm[3]) + 1e-6f) * Q_SCALE;
        float k_inv   = rsqrtf((s_knorm[0] + s_knorm[1]) + (s_knorm[2] + s_knorm[3]) + 1e-6f);

        float a_val = bf16_to_f32(a_proj[(int64_t)t * num_v_heads + vh]);
        float b_val = bf16_to_f32(b_proj[(int64_t)t * num_v_heads + vh]);
        float decay = expf(neg_exp_A * softplus_f32(a_val + dt_b));
        float beta  = sigmoid_f32(b_val);

        // Phase 2: Decay state & compute partial kv_mem[v_col] purely in registers (ZERO warp shuffles!)
        // s_k[k_base + r] broadcasts uniformly to all 32 lanes of warp `wid` in 1 cycle!
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] *= decay;
            kv_part += s[r] * (s_k[k_base + r] * k_inv);
        }
        s_red[wid][lane] = kv_part;
        __syncthreads(); // Barrier 2: s_red[0..3][0..31] ready

        // Phase 3: Warp 0 reduces 4 partial sums -> delta[v_col] = (v_t[v_col] - kv_mem) * beta
        if (wid == 0) {
            float kv_mem = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            float vt = bf16_to_f32(v[((int64_t)t * num_v_heads + vh) * GDN_K_DIM + v_col]);
            s_delta[lane] = (vt - kv_mem) * beta;
        }
        __syncthreads(); // Barrier 3: s_delta[0..31] ready

        // Phase 4: Rank-1 state update + partial output o_t[v_col] purely in registers (ZERO shuffles!)
        float d_val = s_delta[lane];
        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float kn = s_k[k_base + r] * k_inv;
            float qn = s_q[k_base + r] * q_scale;
            s[r] += kn * d_val;
            o_part += s[r] * qn;
        }
        s_red[wid][lane] = o_part;
        __syncthreads(); // Barrier 4: s_red[0..3][0..31] ready, all warps done reading s_q/s_k/s_delta

        if (wid == 0) {
            float o_val = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            out[((int64_t)t * num_v_heads + vh) * GDN_K_DIM + v_col] = f32_to_bf16(o_val);
        }
    }

    // Store final recurrent state (prefix prefill only): 100% coalesced 128B transactions!
    if (final_state_out != nullptr) {
        float* dst_base = final_state_out
            + ((int64_t)b * num_v_heads + vh) * (GDN_K_DIM * GDN_K_DIM) + v_col;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            dst_base[(int64_t)(k_base + r) * GDN_K_DIM] = s[r];
        }
    }
}

extern "C" {

cudaError_t tusk_gdn_ab_proj_bf16(
    const void* x_bf16,
    const void* wa_bf16,
    const void* wb_bf16,
    void* out_a_bf16,
    void* out_b_bf16,
    int T,
    int V,
    int H,
    cudaStream_t stream
) {
    if (T <= 0 || V <= 0 || H <= 0) return cudaSuccess;
    dim3 grid(T, V);
    gdn_ab_proj_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(wa_bf16),
        reinterpret_cast<const __nv_bfloat16*>(wb_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_a_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_b_bf16),
        T, V, H
    );
    return cudaGetLastError();
}

cudaError_t tusk_gdn_conv1d_prefix(
    const void* qkvz_bf16,
    const void* conv_w_bf16,
    void* conv_state_out_bf16,
    void* q_out,
    void* k_out,
    void* v_out,
    void* z_out,
    int T,
    int key_dim,
    int value_dim,
    cudaStream_t stream
) {
    int conv_dim = 2 * key_dim + value_dim;
    if (T <= 0) {
        if (conv_state_out_bf16 != nullptr && conv_dim > 0) {
            return cudaMemsetAsync(conv_state_out_bf16, 0, (size_t)conv_dim * 3 * sizeof(__nv_bfloat16), stream);
        }
        return cudaSuccess;
    }
    int total_stride = conv_dim + value_dim;
    int threads = 256;
    // T on grid.x (2^31-1 limit), channel tiles on grid.y (<= 48)
    dim3 grid(T, (total_stride + threads - 1) / threads);
    gdn_conv1d_prefix_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvz_bf16),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(conv_state_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        reinterpret_cast<__nv_bfloat16*>(z_out),
        T, key_dim, value_dim
    );
    return cudaGetLastError();
}

cudaError_t tusk_gdn_conv1d_suffix_ragged(
    const void* qkvz_bf16,
    const void* conv_w_bf16,
    const int32_t* cu_seqlens,
    const int32_t* token_to_branch,
    const void* const* prefix_conv_ptrs,
    void* q_out,
    void* k_out,
    void* v_out,
    void* z_out,
    int total_T,
    int key_dim,
    int value_dim,
    cudaStream_t stream
) {
    if (total_T <= 0) return cudaSuccess;
    int total_stride = 2 * key_dim + 2 * value_dim;
    int threads = 256;
    dim3 grid(total_T, (total_stride + threads - 1) / threads);
    gdn_conv1d_suffix_ragged_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvz_bf16),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_bf16),
        cu_seqlens,
        token_to_branch,
        reinterpret_cast<const __nv_bfloat16* const*>(prefix_conv_ptrs),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        reinterpret_cast<__nv_bfloat16*>(z_out),
        total_T, key_dim, value_dim
    );
    return cudaGetLastError();
}

cudaError_t tusk_gdn_recurrence(
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const void* a_proj_bf16,
    const void* b_proj_bf16,
    const void* A_log_bf16,
    const void* dt_bias_bf16,
    const int32_t* cu_seqlens,
    const float* const* init_state_ptrs,
    float* final_state_out,
    void* out_bf16,
    int num_branches,
    int num_k_heads,
    int num_v_heads,
    cudaStream_t stream
) {
    if (num_branches <= 0) return cudaSuccess;
    if (num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(num_branches * num_v_heads, GDN_K_DIM / GDN_V_TILE);
    gdn_recurrence_kernel<<<grid, GDN_K_DIM, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        reinterpret_cast<const __nv_bfloat16*>(a_proj_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_proj_bf16),
        reinterpret_cast<const __nv_bfloat16*>(A_log_bf16),
        reinterpret_cast<const __nv_bfloat16*>(dt_bias_bf16),
        cu_seqlens,
        init_state_ptrs,
        final_state_out,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        num_branches,
        num_k_heads,
        num_v_heads
    );
    return cudaGetLastError();
}

} // extern "C"
