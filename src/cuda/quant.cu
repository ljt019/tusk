#include "common.cuh"

// Deterministic per-row weight quantization — bit-identical to qev/fp8.py:quantize_rows
// scale = clamp(amax(abs(w)), min=1e-12) * (1.0 / qmax)
// q = quant(clamp(w / scale, -qmax, qmax))
template <TuskQuantMode MODE>
__global__ void quantize_rows_kernel(
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ q,
    float* __restrict__ scales,
    int N,
    int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const __nv_bfloat16* w_row = w + (int64_t)row * K;
    constexpr float QMAX = (MODE == TUSK_QUANT_FP8) ? TUSK_FP8_E4M3_MAX : TUSK_INT8_MAX_F;

    float amax = 0.0f;
    if ((K & 7) == 0) {
        int vec = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 v = w4[i];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(v2[p]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            amax = fmaxf(amax, fabsf(bf16_to_f32(w_row[k])));
        }
    }
    amax = block_reduce_max(amax, smem);

    float scale = fmaxf(amax, 1e-12f) * (1.0f / QMAX);
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    if ((K & 7) == 0) {
        int vec = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        uint2* q2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(q) + (int64_t)row * K);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 v = w4[i];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            float vals[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(v2[p]);
                // Keep exact IEEE division `w / scale` to match qev/fp8.py:quantize_rows
                vals[2 * p]     = f.x / scale;
                vals[2 * p + 1] = f.y / scale;
            }
            // Already divided by scale, pass inv_scale = 1.0f for clamp + pack
            q2[i] = quantize_pack8<MODE>(vals, 1.0f);
        }
    } else if constexpr (MODE == TUSK_QUANT_FP8) {
        __nv_fp8_e4m3* q_row = reinterpret_cast<__nv_fp8_e4m3*>(q) + (int64_t)row * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            float val = fminf(fmaxf(bf16_to_f32(w_row[k]) / scale, -QMAX), QMAX);
            q_row[k] = __nv_fp8_e4m3(val);
        }
    } else {
        int8_t* q_row = reinterpret_cast<int8_t*>(q) + (int64_t)row * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            float val = fminf(fmaxf(bf16_to_f32(w_row[k]) / scale, -QMAX), QMAX);
            q_row[k] = static_cast<int8_t>(__float2int_rn(val));
        }
    }
}

// Fused dynamic per-token activation quantization with vectorized uint4 loads + uint2 packed stores.
// Supports optional padding rows `[M, M_pad)` zeroed in-place so cuBLASLt never needs D2D pad copies!
template <TuskQuantMode MODE>
__global__ void quantize_tokens_kernel(
    const __nv_bfloat16* __restrict__ x,
    void* __restrict__ xq,
    float* __restrict__ scales,
    int M,
    int M_pad,
    int K
) {
    int row = blockIdx.x;
    if (row >= M_pad) return;

    // Zero padding rows [M .. M_pad) in-place so cuBLASLt runs directly on xq/scales with zero copies
    if (row >= M) {
        if (threadIdx.x == 0) scales[row] = 0.0f;
        uint8_t* q_row = static_cast<uint8_t*>(xq) + (int64_t)row * K;
        if ((K & 7) == 0) {
            int vec = K >> 3;
            uint2* q2 = reinterpret_cast<uint2*>(q_row);
            uint2 zero = make_uint2(0u, 0u);
            for (int i = threadIdx.x; i < vec; i += blockDim.x) q2[i] = zero;
        } else {
            for (int k = threadIdx.x; k < K; k += blockDim.x) q_row[k] = 0;
        }
        return;
    }

    __shared__ float smem[32];
    const __nv_bfloat16* x_row = x + (int64_t)row * K;
    constexpr float QMAX = (MODE == TUSK_QUANT_FP8) ? TUSK_FP8_E4M3_MAX : TUSK_INT8_MAX_F;

    // Fast single-pass register-resident path for H <= 4096 (K % 8 == 0, blockDim.x == 256 -> <= 2 uint4s/thread!)
    if ((K & 7) == 0 && K <= 4096 && blockDim.x == 256) {
        int vec = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        float reg[2][8];
        float amax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = threadIdx.x + u * 256;
            if (idx < vec) {
                uint4 v = x4[idx];
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(v2[p]);
                    reg[u][2 * p]     = f.x;
                    reg[u][2 * p + 1] = f.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        }
        amax = block_reduce_max(amax, smem);
        float scale = fmaxf(amax, 1e-12f) * (1.0f / QMAX);
        float inv_scale = 1.0f / scale;
        if (threadIdx.x == 0) scales[row] = scale;

        uint2* q2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(xq) + (int64_t)row * K);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = threadIdx.x + u * 256;
            if (idx < vec) {
                q2[idx] = quantize_pack8<MODE>(reg[u], inv_scale);
            }
        }
        return;
    }

    float amax = 0.0f;
    if ((K & 7) == 0) {
        int vec = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 v = x4[i];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(v2[p]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            amax = fmaxf(amax, fabsf(bf16_to_f32(x_row[k])));
        }
    }
    amax = block_reduce_max(amax, smem);

    float scale = fmaxf(amax, 1e-12f) * (1.0f / QMAX);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scales[row] = scale;

    if ((K & 7) == 0) {
        int vec = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        uint2* q2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(xq) + (int64_t)row * K);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            uint4 v = x4[i];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            float vals[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(v2[p]);
                vals[2 * p]     = f.x;
                vals[2 * p + 1] = f.y;
            }
            q2[i] = quantize_pack8<MODE>(vals, inv_scale);
        }
    } else if constexpr (MODE == TUSK_QUANT_FP8) {
        __nv_fp8_e4m3* q_row = reinterpret_cast<__nv_fp8_e4m3*>(xq) + (int64_t)row * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            float v = fminf(fmaxf(bf16_to_f32(x_row[k]) * inv_scale, -QMAX), QMAX);
            q_row[k] = __nv_fp8_e4m3(v);
        }
    } else {
        int8_t* q_row = reinterpret_cast<int8_t*>(xq) + (int64_t)row * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            float v = fminf(fmaxf(bf16_to_f32(x_row[k]) * inv_scale, -QMAX), QMAX);
            q_row[k] = static_cast<int8_t>(__float2int_rn(v));
        }
    }
}

// 2D vectorized epilogue: C[m, n] -> bf16(float(C) * sx[m] * sw[n])
// Eliminates 64-bit `/` and `%` completely; puts `m` on `grid.x` (2^31-1 limit) and `n`-tiles on `grid.y`!
template <typename AccT>
__global__ void dequant_to_bf16_vec4_kernel(
    const AccT* __restrict__ acc,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N
) {
    int m = blockIdx.x;
    int n4 = blockIdx.y * blockDim.x + threadIdx.x;
    int n_vec = N >> 2;
    if (m >= M || n4 >= n_vec) return;

    float sm = sx[m];
    float4 w4 = reinterpret_cast<const float4*>(sw)[n4];
    int64_t base4 = (int64_t)m * n_vec + n4;

    __nv_bfloat162 p0, p1;
    if constexpr (sizeof(AccT) == 4 && static_cast<AccT>(0.5f) == 0) {
        // int32_t accumulator
        int4 a4 = reinterpret_cast<const int4*>(acc)[base4];
        p0 = __floats2bfloat162_rn(static_cast<float>(a4.x) * sm * w4.x,
                                   static_cast<float>(a4.y) * sm * w4.y);
        p1 = __floats2bfloat162_rn(static_cast<float>(a4.z) * sm * w4.z,
                                   static_cast<float>(a4.w) * sm * w4.w);
    } else {
        // float accumulator
        float4 a4 = reinterpret_cast<const float4*>(acc)[base4];
        p0 = __floats2bfloat162_rn(a4.x * sm * w4.x, a4.y * sm * w4.y);
        p1 = __floats2bfloat162_rn(a4.z * sm * w4.z, a4.w * sm * w4.w);
    }
    uint2 out_pack;
    out_pack.x = *reinterpret_cast<uint32_t*>(&p0);
    out_pack.y = *reinterpret_cast<uint32_t*>(&p1);
    reinterpret_cast<uint2*>(out)[base4] = out_pack;
}

template <typename AccT>
__global__ void dequant_to_bf16_scalar_kernel(
    const AccT* __restrict__ acc,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N
) {
    int m = blockIdx.x;
    int n = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= M || n >= N) return;
    int64_t idx = (int64_t)m * N + n;
    out[idx] = f32_to_bf16(static_cast<float>(acc[idx]) * sx[m] * sw[n]);
}

extern "C" {

cudaError_t tusk_quantize_rows_fp8(
    const void* w_bf16, void* q_fp8, float* scales, int N, int K, cudaStream_t stream
) {
    if (N <= 0 || K <= 0) return cudaSuccess;
    quantize_rows_kernel<TUSK_QUANT_FP8><<<N, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16), q_fp8, scales, N, K
    );
    return cudaGetLastError();
}

cudaError_t tusk_quantize_rows_int8(
    const void* w_bf16, void* q_int8, float* scales, int N, int K, cudaStream_t stream
) {
    if (N <= 0 || K <= 0) return cudaSuccess;
    quantize_rows_kernel<TUSK_QUANT_INT8><<<N, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16), q_int8, scales, N, K
    );
    return cudaGetLastError();
}

cudaError_t tusk_quantize_tokens_fp8(
    const void* x_bf16, void* xq_fp8, float* scales, int M, int M_pad, int K, cudaStream_t stream
) {
    if (M_pad < M) M_pad = M;
    if (M_pad <= 0 || K <= 0) return cudaSuccess;
    quantize_tokens_kernel<TUSK_QUANT_FP8><<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), xq_fp8, scales, M, M_pad, K
    );
    return cudaGetLastError();
}

cudaError_t tusk_quantize_tokens_int8(
    const void* x_bf16, void* xq_int8, float* scales, int M, int M_pad, int K, cudaStream_t stream
) {
    if (M_pad < M) M_pad = M;
    if (M_pad <= 0 || K <= 0) return cudaSuccess;
    quantize_tokens_kernel<TUSK_QUANT_INT8><<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), xq_int8, scales, M, M_pad, K
    );
    return cudaGetLastError();
}

cudaError_t tusk_dequant_i32_to_bf16(
    const int32_t* acc, const float* sx, const float* sw, void* out_bf16, int M, int N, cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if ((N & 3) == 0) {
        int n_vec = N >> 2;
        dim3 grid(M, (n_vec + 255) / 256);
        dequant_to_bf16_vec4_kernel<int32_t><<<grid, 256, 0, stream>>>(
            acc, sx, sw, reinterpret_cast<__nv_bfloat16*>(out_bf16), M, N
        );
    } else {
        dim3 grid(M, (N + 255) / 256);
        dequant_to_bf16_scalar_kernel<int32_t><<<grid, 256, 0, stream>>>(
            acc, sx, sw, reinterpret_cast<__nv_bfloat16*>(out_bf16), M, N
        );
    }
    return cudaGetLastError();
}

cudaError_t tusk_dequant_f32_to_bf16(
    const float* acc, const float* sx, const float* sw, void* out_bf16, int M, int N, cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if ((N & 3) == 0) {
        int n_vec = N >> 2;
        dim3 grid(M, (n_vec + 255) / 256);
        dequant_to_bf16_vec4_kernel<float><<<grid, 256, 0, stream>>>(
            acc, sx, sw, reinterpret_cast<__nv_bfloat16*>(out_bf16), M, N
        );
    } else {
        dim3 grid(M, (N + 255) / 256);
        dequant_to_bf16_scalar_kernel<float><<<grid, 256, 0, stream>>>(
            acc, sx, sw, reinterpret_cast<__nv_bfloat16*>(out_bf16), M, N
        );
    }
    return cudaGetLastError();
}

} // extern "C"
