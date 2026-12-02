#include "common.cuh"

// Single-pass register-resident uint4 SwiGLU from concatenated gate_up [M, 2 * inter]
// + optional per-token FP8/INT8 quantization + in-place [M..M_pad) zero-padding!
// At inter=12288 and blockDim.x=512, each thread owns exactly 24 elements (3 x uint4)
// in registers -> reads gate_up ONCE and evaluates silu_f32 (expf) ONCE!
__global__ void swiglu_quant_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [M, 2 * inter]
    __nv_bfloat16* __restrict__ out_bf16,      // [M, inter] (optional if quant_mode != BF16)
    void* __restrict__ out_q,                  // [M_pad, inter] (optional)
    float* __restrict__ out_scales,            // [M_pad] (optional)
    int M,
    int M_pad,
    int inter,
    int quant_mode
) {
    int row = blockIdx.x;
    if (row >= M_pad) return;

    if (row >= M) {
        if (quant_mode != TUSK_QUANT_BF16) {
            if (threadIdx.x == 0) out_scales[row] = 0.0f;
            uint8_t* q_row = static_cast<uint8_t*>(out_q) + (int64_t)row * inter;
            if ((inter & 7) == 0) {
                int vec = inter >> 3;
                uint2* q2 = reinterpret_cast<uint2*>(q_row);
                uint2 zero = make_uint2(0u, 0u);
                for (int i = threadIdx.x; i < vec; i += blockDim.x) q2[i] = zero;
            } else {
                for (int i = threadIdx.x; i < inter; i += blockDim.x) q_row[i] = 0;
            }
        }
        return;
    }

    __shared__ float smem[32];
    const __nv_bfloat16* g_row = gate_up + (int64_t)row * (2 * inter);
    const __nv_bfloat16* u_row = g_row + inter;
    __nv_bfloat16* o_row = out_bf16 ? (out_bf16 + (int64_t)row * inter) : nullptr;

    // Fast single-pass register-resident path for inter <= 12288 (inter % 8 == 0, blockDim.x == 512)
    if ((inter & 7) == 0 && inter <= 12288 && blockDim.x == 512) {
        int vec = inter >> 3; // 1536 for inter=12288 -> exactly 3 iterations of 512!
        const uint4* g4 = reinterpret_cast<const uint4*>(g_row);
        const uint4* u4 = reinterpret_cast<const uint4*>(u_row);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);

        float y_reg[3][8];
        float amax = 0.0f;

        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            int idx = threadIdx.x + s * 512;
            if (idx < vec) {
                uint4 gv = g4[idx];
                uint4 uv = u4[idx];
                const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
                uint4 ov;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fg = __bfloat1622float2(g2[p]);
                    float2 fu = __bfloat1622float2(u2[p]);
                    __nv_bfloat162 y2 = __floats2bfloat162_rn(silu_f32(fg.x) * fu.x,
                                                              silu_f32(fg.y) * fu.y);
                    o2[p] = y2;
                    if (quant_mode != TUSK_QUANT_BF16) {
                        float2 fy = __bfloat1622float2(y2);
                        y_reg[s][2 * p]     = fy.x;
                        y_reg[s][2 * p + 1] = fy.y;
                        amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
                    }
                }
                if (o4 != nullptr) o4[idx] = ov;
            }
        }

        if (quant_mode == TUSK_QUANT_BF16) return;

        amax = block_reduce_max(amax, smem);
        float qmax = (quant_mode == TUSK_QUANT_FP8) ? TUSK_FP8_E4M3_MAX : TUSK_INT8_MAX_F;
        float scale = fmaxf(amax, 1e-12f) * (1.0f / qmax);
        float inv_scale = 1.0f / scale;
        if (threadIdx.x == 0) out_scales[row] = scale;

        uint2* q2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(out_q) + (int64_t)row * inter);
        if (quant_mode == TUSK_QUANT_FP8) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                int idx = threadIdx.x + s * 512;
                if (idx < vec) q2[idx] = quantize_pack8<TUSK_QUANT_FP8>(y_reg[s], inv_scale);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                int idx = threadIdx.x + s * 512;
                if (idx < vec) q2[idx] = quantize_pack8<TUSK_QUANT_INT8>(y_reg[s], inv_scale);
            }
        }
        return;
    }

    // Generic fallback for inter > 12288 or non-multiple of 8
    if (quant_mode == TUSK_QUANT_BF16) {
        for (int i = threadIdx.x; i < inter; i += blockDim.x) {
            o_row[i] = f32_to_bf16(silu_f32(bf16_to_f32(g_row[i])) * bf16_to_f32(u_row[i]));
        }
        return;
    }

    float amax = 0.0f;
    for (int i = threadIdx.x; i < inter; i += blockDim.x) {
        __nv_bfloat16 y_bf = f32_to_bf16(silu_f32(bf16_to_f32(g_row[i])) * bf16_to_f32(u_row[i]));
        if (o_row != nullptr) o_row[i] = y_bf;
        amax = fmaxf(amax, fabsf(bf16_to_f32(y_bf)));
    }
    amax = block_reduce_max(amax, smem);

    float qmax = (quant_mode == TUSK_QUANT_FP8) ? TUSK_FP8_E4M3_MAX : TUSK_INT8_MAX_F;
    float scale = fmaxf(amax, 1e-12f) * (1.0f / qmax);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) out_scales[row] = scale;

    if (quant_mode == TUSK_QUANT_FP8) {
        __nv_fp8_e4m3* q_row = reinterpret_cast<__nv_fp8_e4m3*>(out_q) + (int64_t)row * inter;
        for (int i = threadIdx.x; i < inter; i += blockDim.x) {
            float y = (o_row != nullptr)
                ? bf16_to_f32(o_row[i])
                : bf16_to_f32(f32_to_bf16(silu_f32(bf16_to_f32(g_row[i])) * bf16_to_f32(u_row[i])));
            q_row[i] = __nv_fp8_e4m3(fminf(fmaxf(y * inv_scale, -TUSK_FP8_E4M3_MAX), TUSK_FP8_E4M3_MAX));
        }
    } else {
        int8_t* q_row = reinterpret_cast<int8_t*>(out_q) + (int64_t)row * inter;
        for (int i = threadIdx.x; i < inter; i += blockDim.x) {
            float y = (o_row != nullptr)
                ? bf16_to_f32(o_row[i])
                : bf16_to_f32(f32_to_bf16(silu_f32(bf16_to_f32(g_row[i])) * bf16_to_f32(u_row[i])));
            q_row[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(y * inv_scale, -TUSK_INT8_MAX_F), TUSK_INT8_MAX_F)));
        }
    }
}

__device__ __forceinline__ float gelu_tanh_f32(float v) {
    constexpr float K_SQRT_2_OVER_PI = 0.7978845608028654f;
    return 0.5f * v * (1.0f + tanhf(K_SQRT_2_OVER_PI * (v + 0.044715f * v * v * v)));
}

__device__ __forceinline__ float gelu_exact_f32(float v) {
    constexpr float INV_SQRT2 = 0.7071067811865475f;
    return 0.5f * v * (1.0f + erff(v * INV_SQRT2));
}

// 2D vectorized Vision GELU + bias (eliminates 64-bit `/` and `%`)
template <bool EXACT>
__global__ void gelu_bias_vec8_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M,
    int N
) {
    int m = blockIdx.x;
    int col8 = blockIdx.y * blockDim.x + threadIdx.x;
    int n_vec = N >> 3;
    if (m >= M || col8 >= n_vec) return;
    uint4* x4 = reinterpret_cast<uint4*>(x + (int64_t)m * N);
    const uint4* b4 = bias ? reinterpret_cast<const uint4*>(bias) : nullptr;
    uint4 xv = x4[col8];
    uint4 bv = b4 ? b4[col8] : make_uint4(0u, 0u, 0u, 0u);
    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(&xv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fx = __bfloat1622float2(x2[p]);
        if (b4 != nullptr) {
            float2 fb = __bfloat1622float2(b2[p]);
            fx.x += fb.x;
            fx.y += fb.y;
        }
        float y0 = EXACT ? gelu_exact_f32(fx.x) : gelu_tanh_f32(fx.x);
        float y1 = EXACT ? gelu_exact_f32(fx.y) : gelu_tanh_f32(fx.y);
        x2[p] = __floats2bfloat162_rn(y0, y1);
    }
    x4[col8] = xv;
}

template <bool EXACT>
__global__ void gelu_bias_scalar_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M,
    int N
) {
    int m = blockIdx.x;
    int n = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= M || n >= N) return;
    int64_t idx = (int64_t)m * N + n;
    float v = bf16_to_f32(x[idx]) + (bias ? bf16_to_f32(bias[n]) : 0.0f);
    x[idx] = f32_to_bf16(EXACT ? gelu_exact_f32(v) : gelu_tanh_f32(v));
}

// GPU embed_tokens gather with vocab_size bounds check + clean scalar tail for H % 8 != 0
__global__ void embed_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ table,
    const uint32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H,
    int vocab_size
) {
    int t = blockIdx.x;
    if (t >= T) return;
    uint32_t tid = token_ids[t];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    if (tid >= static_cast<uint32_t>(vocab_size)) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = f32_to_bf16(0.0f);
        return;
    }
    const __nv_bfloat16* src = table + (int64_t)tid * H;
    if ((H & 7) == 0) {
        int vec = H >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
    }
}

// Scatter merged visual features [N_vis, H] into prefix embeddings [P, H] at vis_positions[i]
__global__ void scatter_vision_embeds_kernel(
    __nv_bfloat16* __restrict__ prefix_embeds,
    const __nv_bfloat16* __restrict__ vis_embeds,
    const int32_t* __restrict__ vis_positions,
    int N_vis,
    int H
) {
    int i = blockIdx.x;
    if (i >= N_vis) return;
    int dst_pos = vis_positions[i];
    const __nv_bfloat16* src = vis_embeds + (int64_t)i * H;
    __nv_bfloat16* dst = prefix_embeds + (int64_t)dst_pos * H;
    if ((H & 7) == 0) {
        int vec = H >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int d = threadIdx.x; d < vec; d += blockDim.x) d4[d] = s4[d];
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] = src[d];
    }
}

// Gather readout rows `end_indices[b]` (applying optional residual add + final zero-centered RMSNorm)
// and emit fp32 hidden states [B, H] for the fp32 slot_w readout.
__global__ void gather_final_norm_f32_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ end_indices,
    float* __restrict__ out_f32,
    int B,
    int H,
    float eps
) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float smem[32];

    int pos = end_indices[b];
    const __nv_bfloat16* r_row = residual + (int64_t)pos * H;
    const __nv_bfloat16* d_row = delta ? (delta + (int64_t)pos * H) : nullptr;
    float* o_row = out_f32 + (int64_t)b * H;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float x = bf16_to_f32(r_row[i]);
        if (d_row != nullptr) {
            x = bf16_to_f32(f32_to_bf16(x + bf16_to_f32(d_row[i])));
        }
        sum_sq += x * x;
    }
    float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(H) + eps);

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float x = bf16_to_f32(r_row[i]);
        if (d_row != nullptr) {
            x = bf16_to_f32(f32_to_bf16(x + bf16_to_f32(d_row[i])));
        }
        float w = bf16_to_f32(norm_w[i]);
        o_row[i] = bf16_to_f32(f32_to_bf16((x * inv_rms) * (1.0f + w)));
    }
}

// Batch-invariant fp32 slot readout with 4-branch weight reuse:
//   logits[b, s] = dot(h[b, :], slot_w[s, :])
// Reads each slot_w row ONCE across up to 4 branches while preserving exact per-branch
// fixed-order FP32 reduction (0.000e0 diff between B=1 and B=32!).
static constexpr int READOUT_BTILE = 4;

__global__ void slot_readout_f32_kernel(
    const float* __restrict__ h,       // [B, H]
    const float* __restrict__ slot_w,  // [N_slots, H]
    float* __restrict__ logits,        // [B, N_slots]
    int B,
    int N_slots,
    int H
) {
    // Grid: (N_slots, ceil(B / 4)), blockDim.x = 128 (4 warps)
    int s = blockIdx.x;
    int b0 = blockIdx.y * READOUT_BTILE;
    if (s >= N_slots || b0 >= B) return;

    int nb = min(READOUT_BTILE, B - b0);
    const float* w_row = slot_w + (int64_t)s * H;

    float acc[READOUT_BTILE] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((H & 3) == 0) {
        int vec = H >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* h4[READOUT_BTILE];
        #pragma unroll
        for (int k = 0; k < READOUT_BTILE; ++k) {
            h4[k] = (k < nb) ? reinterpret_cast<const float4*>(h + (int64_t)(b0 + k) * H) : nullptr;
        }
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            float4 wv = w4[i];
            #pragma unroll
            for (int k = 0; k < READOUT_BTILE; ++k) {
                if (k < nb) {
                    float4 hv = h4[k][i];
                    acc[k] += (hv.x * wv.x + hv.y * wv.y) + (hv.z * wv.z + hv.w * wv.w);
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float wv = w_row[i];
            #pragma unroll
            for (int k = 0; k < READOUT_BTILE; ++k) {
                if (k < nb) acc[k] += h[(int64_t)(b0 + k) * H + i] * wv;
            }
        }
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    __shared__ float smem[READOUT_BTILE][4];
    #pragma unroll
    for (int k = 0; k < READOUT_BTILE; ++k) {
        if (k < nb) {
            float v = warp_reduce_sum(acc[k]);
            if (lane == 0) smem[k][wid] = v;
        }
    }
    __syncthreads();

    if (threadIdx.x < nb) {
        int k = threadIdx.x;
        logits[(int64_t)(b0 + k) * N_slots + s] =
            (smem[k][0] + smem[k][1]) + (smem[k][2] + smem[k][3]);
    }
}

// Convert fp32 pixel_values [N, D] -> bf16 on GPU
__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

extern "C" {

cudaError_t tusk_swiglu_quant(
    const void* gate_up_bf16,
    void* out_bf16,
    void* out_q,
    float* out_scales,
    int M,
    int M_pad,
    int inter,
    int quant_mode,
    cudaStream_t stream
) {
    if (M_pad < M) M_pad = M;
    if (M_pad <= 0 || inter <= 0) return cudaSuccess;
    int threads = ((inter & 7) == 0 && inter <= 12288) ? 512 : 256;
    swiglu_quant_kernel<<<M_pad, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        out_q, out_scales, M, M_pad, inter, quant_mode
    );
    return cudaGetLastError();
}

cudaError_t tusk_gelu_tanh_bias_bf16(
    void* x_bf16, const void* bias_bf16, int M, int N, cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if ((N & 7) == 0) {
        int n_vec = N >> 3;
        dim3 grid(M, (n_vec + 255) / 256);
        gelu_bias_vec8_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            M, N
        );
    } else {
        dim3 grid(M, (N + 255) / 256);
        gelu_bias_scalar_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            M, N
        );
    }
    return cudaGetLastError();
}

cudaError_t tusk_gelu_exact_bias_bf16(
    void* x_bf16, const void* bias_bf16, int M, int N, cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if ((N & 7) == 0) {
        int n_vec = N >> 3;
        dim3 grid(M, (n_vec + 255) / 256);
        gelu_bias_vec8_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            M, N
        );
    } else {
        dim3 grid(M, (N + 255) / 256);
        gelu_bias_scalar_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            M, N
        );
    }
    return cudaGetLastError();
}

cudaError_t tusk_embed_gather_bf16(
    const void* table_bf16, const uint32_t* token_ids, void* out_bf16,
    int T, int H, int vocab_size, cudaStream_t stream
) {
    if (T <= 0 || H <= 0) return cudaSuccess;
    embed_gather_bf16_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(table_bf16),
        token_ids,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        T, H, vocab_size
    );
    return cudaGetLastError();
}

cudaError_t tusk_scatter_vision_embeds(
    void* prefix_embeds_bf16, const void* vis_embeds_bf16, const int32_t* vis_positions,
    int N_vis, int H, cudaStream_t stream
) {
    if (N_vis <= 0 || H <= 0) return cudaSuccess;
    scatter_vision_embeds_kernel<<<N_vis, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(prefix_embeds_bf16),
        reinterpret_cast<const __nv_bfloat16*>(vis_embeds_bf16),
        vis_positions, N_vis, H
    );
    return cudaGetLastError();
}

cudaError_t tusk_gather_final_norm_f32(
    const void* residual_bf16, const void* delta_bf16, const void* norm_w_bf16,
    const int32_t* end_indices, float* out_f32, int B, int H, float eps, cudaStream_t stream
) {
    if (B <= 0 || H <= 0) return cudaSuccess;
    gather_final_norm_f32_kernel<<<B, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<const __nv_bfloat16*>(delta_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        end_indices, out_f32, B, H, eps
    );
    return cudaGetLastError();
}

cudaError_t tusk_slot_readout_f32(
    const float* h_f32, const float* slot_w_f32, float* logits_f32,
    int B, int N_slots, int H, cudaStream_t stream
) {
    if (B <= 0 || N_slots <= 0 || H <= 0) return cudaSuccess;
    dim3 grid(N_slots, (B + READOUT_BTILE - 1) / READOUT_BTILE);
    slot_readout_f32_kernel<<<grid, 128, 0, stream>>>(
        h_f32, slot_w_f32, logits_f32, B, N_slots, H
    );
    return cudaGetLastError();
}

cudaError_t tusk_f32_to_bf16(const float* src, void* dst_bf16, int64_t n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        src, reinterpret_cast<__nv_bfloat16*>(dst_bf16), n
    );
    return cudaGetLastError();
}

} // extern "C"
