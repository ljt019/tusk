#include "common.cuh"

// Zero-centered Qwen3_5RMSNorm: out = bf16((x_f32 * rsqrt(mean(x_f32^2) + eps)) * (1.0f + w_f32))
// Optional fused residual add (if delta != nullptr: residual[m,i] += delta[m,i] in-place)
// Optional fused dynamic per-token FP8 or INT8 quantization directly into (out_q, out_scales)
// Single-pass register-resident uint4 path for H <= 4096 (H % 8 == 0, blockDim.x == 256 -> 16 floats/thread!)
// Also zeroes padding rows [M .. M_pad) in-place so cuBLASLt runs with zero D2D pad copies!
__global__ void rmsnorm_zc_fused_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_bf16,
    void* __restrict__ out_q,
    float* __restrict__ out_scales,
    int M,
    int M_pad,
    int H,
    float eps,
    int quant_mode
) {
    int row = blockIdx.x;
    if (row >= M_pad) return;

    // Zero padding rows [M .. M_pad) of out_q / out_scales in-place
    if (row >= M) {
        if (quant_mode != TUSK_QUANT_BF16) {
            if (threadIdx.x == 0) out_scales[row] = 0.0f;
            uint8_t* q_row = static_cast<uint8_t*>(out_q) + (int64_t)row * H;
            if ((H & 7) == 0) {
                int vec = H >> 3;
                uint2* q2 = reinterpret_cast<uint2*>(q_row);
                uint2 zero = make_uint2(0u, 0u);
                for (int i = threadIdx.x; i < vec; i += blockDim.x) q2[i] = zero;
            } else {
                for (int i = threadIdx.x; i < H; i += blockDim.x) q_row[i] = 0;
            }
        }
        return;
    }

    __shared__ float smem[32];
    __nv_bfloat16* r_row = residual + (int64_t)row * H;
    const __nv_bfloat16* d_row = delta ? (delta + (int64_t)row * H) : nullptr;
    __nv_bfloat16* o_row = out_bf16 ? (out_bf16 + (int64_t)row * H) : nullptr;

    // Fast single-pass register-resident uint4 path (H = 4096, 256 threads -> 2 uint4s = 16 floats/thread)
    if ((H & 7) == 0 && H <= 4096 && blockDim.x == 256) {
        int vec = H >> 3;
        uint4* r4 = reinterpret_cast<uint4*>(r_row);
        const uint4* d4 = reinterpret_cast<const uint4*>(d_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);

        float x_reg[2][8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = threadIdx.x + u * 256;
            if (idx < vec) {
                uint4 rv = r4[idx];
                __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
                if (d4 != nullptr) {
                    uint4 dv = d4[idx];
                    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 fr = __bfloat1622float2(r2[p]);
                        float2 fd = __bfloat1622float2(d2[p]);
                        __nv_bfloat162 s2 = __floats2bfloat162_rn(fr.x + fd.x, fr.y + fd.y);
                        r2[p] = s2;
                        float2 fs = __bfloat1622float2(s2);
                        x_reg[u][2 * p]     = fs.x;
                        x_reg[u][2 * p + 1] = fs.y;
                        sum_sq += fs.x * fs.x + fs.y * fs.y;
                    }
                    r4[idx] = rv;
                } else {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 fr = __bfloat1622float2(r2[p]);
                        x_reg[u][2 * p]     = fr.x;
                        x_reg[u][2 * p + 1] = fr.y;
                        sum_sq += fr.x * fr.x + fr.y * fr.y;
                    }
                }
            }
        }

        float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(H) + eps);

        float amax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = threadIdx.x + u * 256;
            if (idx < vec) {
                uint4 wv = w4[idx];
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                uint4 ov;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fw = __bfloat1622float2(w2[p]);
                    float y0 = (x_reg[u][2 * p]     * inv_rms) * (1.0f + fw.x);
                    float y1 = (x_reg[u][2 * p + 1] * inv_rms) * (1.0f + fw.y);
                    __nv_bfloat162 y2 = __floats2bfloat162_rn(y0, y1);
                    o2[p] = y2;
                    if (quant_mode != TUSK_QUANT_BF16) {
                        float2 fy = __bfloat1622float2(y2);
                        x_reg[u][2 * p]     = fy.x;
                        x_reg[u][2 * p + 1] = fy.y;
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

        uint2* q2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(out_q) + (int64_t)row * H);
        if (quant_mode == TUSK_QUANT_FP8) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int idx = threadIdx.x + u * 256;
                if (idx < vec) q2[idx] = quantize_pack8<TUSK_QUANT_FP8>(x_reg[u], inv_scale);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int idx = threadIdx.x + u * 256;
                if (idx < vec) q2[idx] = quantize_pack8<TUSK_QUANT_INT8>(x_reg[u], inv_scale);
            }
        }
        return;
    }

    // Generic fallback for H > 4096 or H % 8 != 0
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float x = bf16_to_f32(r_row[i]);
        if (d_row != nullptr) {
            __nv_bfloat16 s = f32_to_bf16(x + bf16_to_f32(d_row[i]));
            r_row[i] = s;
            x = bf16_to_f32(s);
        }
        sum_sq += x * x;
    }
    float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(H) + eps);

    if (quant_mode == TUSK_QUANT_BF16) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float y = (bf16_to_f32(r_row[i]) * inv_rms) * (1.0f + bf16_to_f32(weight[i]));
            o_row[i] = f32_to_bf16(y);
        }
        return;
    }

    float amax = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        __nv_bfloat16 y_bf = f32_to_bf16((bf16_to_f32(r_row[i]) * inv_rms) * (1.0f + bf16_to_f32(weight[i])));
        if (o_row != nullptr) o_row[i] = y_bf;
        amax = fmaxf(amax, fabsf(bf16_to_f32(y_bf)));
    }
    amax = block_reduce_max(amax, smem);

    float qmax = (quant_mode == TUSK_QUANT_FP8) ? TUSK_FP8_E4M3_MAX : TUSK_INT8_MAX_F;
    float scale = fmaxf(amax, 1e-12f) * (1.0f / qmax);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) out_scales[row] = scale;

    if (quant_mode == TUSK_QUANT_FP8) {
        __nv_fp8_e4m3* q_row = reinterpret_cast<__nv_fp8_e4m3*>(out_q) + (int64_t)row * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float y = (o_row != nullptr)
                ? bf16_to_f32(o_row[i])
                : bf16_to_f32(f32_to_bf16((bf16_to_f32(r_row[i]) * inv_rms) * (1.0f + bf16_to_f32(weight[i]))));
            q_row[i] = __nv_fp8_e4m3(fminf(fmaxf(y * inv_scale, -TUSK_FP8_E4M3_MAX), TUSK_FP8_E4M3_MAX));
        }
    } else {
        int8_t* q_row = reinterpret_cast<int8_t*>(out_q) + (int64_t)row * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float y = (o_row != nullptr)
                ? bf16_to_f32(o_row[i])
                : bf16_to_f32(f32_to_bf16((bf16_to_f32(r_row[i]) * inv_rms) * (1.0f + bf16_to_f32(weight[i]))));
            q_row[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(y * inv_scale, -TUSK_INT8_MAX_F), TUSK_INT8_MAX_F)));
        }
    }
}

// Qwen3_5RMSNormGated (modeling_qwen3_5.py) — PLAIN `weight` (NOT 1 + w) * SiLU(z).
// In FP8/INT8 mode (`out_bf16 == nullptr`), stages results in shared memory (8 KiB for H=4096)
// so we never write or re-read unused global BF16 `normed`, and uses packed uint2 stores!
__global__ void rmsnorm_gated_quant_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, V_HEADS * D]
    const __nv_bfloat16* __restrict__ z,      // [M, V_HEADS * D]
    const __nv_bfloat16* __restrict__ weight, // [D]
    __nv_bfloat16* __restrict__ out_bf16,     // optional when quant_mode != BF16
    void* __restrict__ out_q,                 // optional [M_pad, V_HEADS * D]
    float* __restrict__ out_scales,           // optional [M_pad]
    int M,
    int M_pad,
    int num_v_heads,
    int head_v_dim,
    float eps,
    int quant_mode
) {
    int row = blockIdx.x;
    if (row >= M_pad) return;
    int H = num_v_heads * head_v_dim;

    if (row >= M) {
        if (quant_mode != TUSK_QUANT_BF16) {
            if (threadIdx.x == 0) out_scales[row] = 0.0f;
            uint8_t* q_row = static_cast<uint8_t*>(out_q) + (int64_t)row * H;
            if ((H & 7) == 0) {
                int vec = H >> 3;
                uint2* q2 = reinterpret_cast<uint2*>(q_row);
                uint2 zero = make_uint2(0u, 0u);
                for (int i = threadIdx.x; i < vec; i += blockDim.x) q2[i] = zero;
            } else {
                for (int i = threadIdx.x; i < H; i += blockDim.x) q_row[i] = 0;
            }
        }
        return;
    }

    __shared__ float smem[32];
    alignas(16) __shared__ __nv_bfloat16 s_y[4096];

    const __nv_bfloat16* x_row = x + (int64_t)row * H;
    const __nv_bfloat16* z_row = z + (int64_t)row * H;
    __nv_bfloat16* o_row = out_bf16 ? (out_bf16 + (int64_t)row * H) : nullptr;
    bool use_smem = (quant_mode != TUSK_QUANT_BF16 && H <= 4096);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;

    float row_amax = 0.0f;
    for (int h = wid; h < num_v_heads; h += nwarps) {
        int base = h * head_v_dim;
        float sq = 0.0f;
        for (int d = lane; d < head_v_dim; d += 32) {
            float xv = bf16_to_f32(x_row[base + d]);
            sq += xv * xv;
        }
        float inv_rms = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_v_dim) + eps);
        for (int d = lane; d < head_v_dim; d += 32) {
            float xv = bf16_to_f32(x_row[base + d]);
            float normed = bf16_to_f32(f32_to_bf16(xv * inv_rms));
            float w = bf16_to_f32(weight[d]);
            float zv = bf16_to_f32(z_row[base + d]);
            __nv_bfloat16 y_bf = f32_to_bf16(bf16_to_f32(f32_to_bf16(w * normed)) * silu_f32(zv));
            if (o_row != nullptr) o_row[base + d] = y_bf;
            if (use_smem) s_y[base + d] = y_bf;
            row_amax = fmaxf(row_amax, fabsf(bf16_to_f32(y_bf)));
        }
    }

    if (quant_mode == TUSK_QUANT_BF16) return;

    // block_reduce_max has 2 barriers so s_y is 100% visible across all warps afterward
    row_amax = block_reduce_max(row_amax, smem);
    float qmax = (quant_mode == TUSK_QUANT_FP8) ? TUSK_FP8_E4M3_MAX : TUSK_INT8_MAX_F;
    float scale = fmaxf(row_amax, 1e-12f) * (1.0f / qmax);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) out_scales[row] = scale;

    const __nv_bfloat16* src_y = use_smem ? s_y : o_row;
    if ((H & 7) == 0) {
        int vec = H >> 3;
        const uint4* y4 = reinterpret_cast<const uint4*>(src_y);
        uint2* q2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(out_q) + (int64_t)row * H);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 v = y4[i];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            float vals[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(v2[p]);
                vals[2 * p]     = f.x;
                vals[2 * p + 1] = f.y;
            }
            if (quant_mode == TUSK_QUANT_FP8) {
                q2[i] = quantize_pack8<TUSK_QUANT_FP8>(vals, inv_scale);
            } else {
                q2[i] = quantize_pack8<TUSK_QUANT_INT8>(vals, inv_scale);
            }
        }
    } else if (quant_mode == TUSK_QUANT_FP8) {
        __nv_fp8_e4m3* q_row = reinterpret_cast<__nv_fp8_e4m3*>(out_q) + (int64_t)row * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float v = fminf(fmaxf(bf16_to_f32(src_y[i]) * inv_scale, -TUSK_FP8_E4M3_MAX), TUSK_FP8_E4M3_MAX);
            q_row[i] = __nv_fp8_e4m3(v);
        }
    } else {
        int8_t* q_row = reinterpret_cast<int8_t*>(out_q) + (int64_t)row * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float v = fminf(fmaxf(bf16_to_f32(src_y[i]) * inv_scale, -TUSK_INT8_MAX_F), TUSK_INT8_MAX_F);
            q_row[i] = static_cast<int8_t>(__float2int_rn(v));
        }
    }
}

// Standard LayerNorm with weight and bias (for Vision blocks H=1152 and PatchMerger H=4608)
__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float smem[32];

    const __nv_bfloat16* x_row = x + (int64_t)row * H;
    __nv_bfloat16* o_row = out + (int64_t)row * H;

    float sum = 0.0f;
    if ((H & 7) == 0) {
        int vec = H >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 v = x4[i];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(v2[p]);
                sum += f.x + f.y;
            }
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) sum += bf16_to_f32(x_row[i]);
    }
    float mean = block_reduce_sum(sum, smem) / static_cast<float>(H);

    float var_sum = 0.0f;
    if ((H & 7) == 0) {
        int vec = H >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 v = x4[i];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(v2[p]);
                float d0 = f.x - mean;
                float d1 = f.y - mean;
                var_sum += d0 * d0 + d1 * d1;
            }
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float d = bf16_to_f32(x_row[i]) - mean;
            var_sum += d * d;
        }
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(H) + eps);

    if ((H & 7) == 0) {
        int vec = H >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        const uint4* b4 = reinterpret_cast<const uint4*>(bias);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 xv = x4[i], wv = w4[i], bv = b4[i], ov;
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fx = __bfloat1622float2(x2[p]);
                float2 fw = __bfloat1622float2(w2[p]);
                float2 fb = __bfloat1622float2(b2[p]);
                o2[p] = __floats2bfloat162_rn(
                    (fx.x - mean) * inv_std * fw.x + fb.x,
                    (fx.y - mean) * inv_std * fw.y + fb.y
                );
            }
            o4[i] = ov;
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float n = (bf16_to_f32(x_row[i]) - mean) * inv_std;
            o_row[i] = f32_to_bf16(n * bf16_to_f32(weight[i]) + bf16_to_f32(bias[i]));
        }
    }
}

__global__ void add_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
    }
}

// 2D vectorized bias add (eliminates 64-bit `/` and `%`)
__global__ void add_bias_bf16_vec8_kernel(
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
    const uint4* b4 = reinterpret_cast<const uint4*>(bias);
    uint4 xv = x4[col8];
    uint4 bv = b4[col8];
    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(&xv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fx = __bfloat1622float2(x2[p]);
        float2 fb = __bfloat1622float2(b2[p]);
        x2[p] = __floats2bfloat162_rn(fx.x + fb.x, fx.y + fb.y);
    }
    x4[col8] = xv;
}

__global__ void add_bias_bf16_scalar_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M,
    int N
) {
    int m = blockIdx.x;
    int n = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= M || n >= N) return;
    int64_t idx = (int64_t)m * N + n;
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(bias[n]));
}

extern "C" {

cudaError_t tusk_rmsnorm_zc_fused(
    void* residual_bf16,
    const void* delta_bf16,
    const void* weight_bf16,
    void* out_bf16,
    void* out_q,
    float* out_scales,
    int M,
    int M_pad,
    int H,
    float eps,
    int quant_mode,
    cudaStream_t stream
) {
    if (M_pad < M) M_pad = M;
    if (M_pad <= 0 || H <= 0) return cudaSuccess;
    rmsnorm_zc_fused_kernel<<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(residual_bf16),
        reinterpret_cast<const __nv_bfloat16*>(delta_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        out_q, out_scales, M, M_pad, H, eps, quant_mode
    );
    return cudaGetLastError();
}

cudaError_t tusk_rmsnorm_gated_quant(
    const void* x_bf16,
    const void* z_bf16,
    const void* weight_bf16,
    void* out_bf16,
    void* out_q,
    float* out_scales,
    int M,
    int M_pad,
    int num_v_heads,
    int head_v_dim,
    float eps,
    int quant_mode,
    cudaStream_t stream
) {
    if (M_pad < M) M_pad = M;
    if (M_pad <= 0) return cudaSuccess;
    rmsnorm_gated_quant_kernel<<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(z_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        out_q, out_scales, M, M_pad, num_v_heads, head_v_dim, eps, quant_mode
    );
    return cudaGetLastError();
}

cudaError_t tusk_layernorm_bf16(
    const void* x_bf16,
    const void* weight_bf16,
    const void* bias_bf16,
    void* out_bf16,
    int M,
    int H,
    float eps,
    cudaStream_t stream
) {
    if (M <= 0 || H <= 0) return cudaSuccess;
    layernorm_bf16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, H, eps
    );
    return cudaGetLastError();
}

cudaError_t tusk_add_inplace_bf16(void* dst_bf16, const void* src_bf16, int64_t n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    add_inplace_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        n
    );
    return cudaGetLastError();
}

cudaError_t tusk_add_bias_bf16(void* x_bf16, const void* bias_bf16, int M, int N, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if ((N & 7) == 0) {
        int n_vec = N >> 3;
        dim3 grid(M, (n_vec + 255) / 256);
        add_bias_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            M, N
        );
    } else {
        dim3 grid(M, (N + 255) / 256);
        add_bias_bf16_scalar_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            M, N
        );
    }
    return cudaGetLastError();
}

} // extern "C"
