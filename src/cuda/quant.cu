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

// INT8 with a Hadamard rotation (QuaRot-style): each row is multiplied by a block-diagonal
// orthonormal Hadamard matrix (blocks of `block` along K) before per-row symmetric
// quantization. Applied to both weight rows (once, at load) and activation rows (per GEMM), it
// leaves x·wᵀ unchanged but spreads activation outlier channels evenly, so the per-token INT8 scale
// is no longer set by a few channels 30-50x larger than the rest. One block per row, the whole row
// staged in shared memory (fp32, K <= TUSK_HADAMARD_MAX_K); the butterfly order is fixed, so results
// are deterministic and independent of the batch. Padding rows [M, M_pad) are zeroed.
__global__ void hadamard_quantize_rows_int8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ scales,
    int M,
    int M_pad,
    int K,
    int block
) {
    extern __shared__ float row_buf[];
    __shared__ float red[32];
    int row = blockIdx.x;
    if (row >= M_pad) return;
    int8_t* q_row = q + (int64_t)row * K;
    if (row >= M) {
        if (threadIdx.x == 0) scales[row] = 0.0f;
        for (int k = threadIdx.x; k < K; k += blockDim.x) q_row[k] = 0;
        return;
    }
    const __nv_bfloat16* x_row = x + (int64_t)row * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) row_buf[k] = bf16_to_f32(x_row[k]);
    __syncthreads();

    // In-place fast Walsh-Hadamard transform within each block.
    const int B = block;
    int pairs = K >> 1;
    for (int h = 1; h < B; h <<= 1) {
        for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
            int blk = p / (B >> 1);
            int r = p % (B >> 1);
            int a = blk * B + (r / h) * (2 * h) + (r % h);
            float u = row_buf[a];
            float v = row_buf[a + h];
            row_buf[a] = u + v;
            row_buf[a + h] = u - v;
        }
        __syncthreads();
    }

    // 1/sqrt(B): exact when B is a power of four (4096 -> 1/64, the engine's case).
    const float norm = 1.0f / sqrtf(static_cast<float>(B));
    float amax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(row_buf[k] * norm));
    amax = block_reduce_max(amax, red);
    float scale = fmaxf(amax, 1e-12f) * (1.0f / TUSK_INT8_MAX_F);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scales[row] = scale;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float v = fminf(fmaxf(row_buf[k] * norm * inv_scale, -TUSK_INT8_MAX_F), TUSK_INT8_MAX_F);
        q_row[k] = static_cast<int8_t>(__float2int_rn(v));
    }
}

// Fast path of the same rotation for K = NB * 4096 (every elephant-1 GEMM input), 256 threads per row.
// Per 4096-block: each thread loads 16 consecutive values and runs the butterfly stages over index
// bits 0-3 in registers and bits 4-8 with warp shuffles; one transpose through (bank-conflict-free,
// padded) shared memory then gives each thread two groups of 8 values 512 apart, so bits 9-11 also
// run in registers. Same stages, same order, same operations as the generic kernel: bit-identical.
template <int NB>
__global__ __launch_bounds__(256) void hadamard4096_quantize_rows_int8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ scales,
    int M,
    int M_pad
) {
    constexpr int K = NB * 4096;
    __shared__ float xbuf[4096 + 128];  // index i stored at i + i/32 (no bank conflicts)
    __shared__ float red[32];
    int row = blockIdx.x;
    if (row >= M_pad) return;
    const int t = threadIdx.x;
    int8_t* q_row = q + (int64_t)row * K;
    if (row >= M) {
        if (t == 0) scales[row] = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            reinterpret_cast<uint4*>(q_row + nb * 4096)[t] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const int lane = t & 31;
    const __nv_bfloat16* x_row = x + (int64_t)row * K;
    // After the transpose: out[nb][g * 8 + j] holds element (t + 256 * g) + 512 * j of block nb.
    float out[NB][16];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        float v[16];
        const uint4* src = reinterpret_cast<const uint4*>(x_row + nb * 4096 + t * 16);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 raw = src[half];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(p2[p]);
                v[half * 8 + 2 * p] = f.x;
                v[half * 8 + 2 * p + 1] = f.y;
            }
        }
        // Index bits 0-3: within the thread.
        #pragma unroll
        for (int h = 1; h < 16; h <<= 1) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (!(j & h)) {
                    float a = v[j], b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
        }
        // Index bits 4-8: lane bits 0-4. The lower element of a pair keeps a + b, the upper a - b.
        #pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float other = __shfl_xor_sync(0xffffffffu, v[j], m);
                v[j] = (lane & m) ? (other - v[j]) : (v[j] + other);
            }
        }
        // Transpose through shared memory (the previous block's reads must finish first).
        if (nb > 0) __syncthreads();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int i = t * 16 + j;
            xbuf[i + (i >> 5)] = v[j];
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int i = t + 256 * g + 512 * j;
                out[nb][g * 8 + j] = xbuf[i + (i >> 5)];
            }
            // Index bits 9-11: bits 0-2 of j, now within the thread.
            #pragma unroll
            for (int h = 1; h < 8; h <<= 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (!(j & h)) {
                        float a = out[nb][g * 8 + j], b = out[nb][g * 8 + j + h];
                        out[nb][g * 8 + j] = a + b;
                        out[nb][g * 8 + j + h] = a - b;
                    }
                }
            }
        }
    }

    constexpr float norm = 1.0f / 64.0f;  // 1/sqrt(4096), exact
    float amax = 0.0f;
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(out[nb][j] * norm));
    }
    amax = block_reduce_max(amax, red);
    float scale = fmaxf(amax, 1e-12f) * (1.0f / TUSK_INT8_MAX_F);
    float inv_scale = 1.0f / scale;
    if (t == 0) scales[row] = scale;
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = fminf(fmaxf(out[nb][g * 8 + j] * norm * inv_scale, -TUSK_INT8_MAX_F), TUSK_INT8_MAX_F);
                q_row[nb * 4096 + t + 256 * g + 512 * j] = static_cast<int8_t>(__float2int_rn(val));
            }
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

cudaError_t tusk_hadamard_quantize_rows_int8(
    const void* x_bf16, void* q_int8, float* scales, int M, int M_pad, int K, cudaStream_t stream
) {
    if (M_pad < M) M_pad = M;
    if (M_pad <= 0 || K <= 0) return cudaSuccess;
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    int8_t* qb = static_cast<int8_t*>(q_int8);
    static_assert(TUSK_HADAMARD_BLOCK == 4096, "the fast kernel assumes 4096-wide blocks");
    switch (K) {
        case 4096:
            hadamard4096_quantize_rows_int8_kernel<1><<<M_pad, 256, 0, stream>>>(xb, qb, scales, M, M_pad);
            return cudaGetLastError();
        case 8192:
            hadamard4096_quantize_rows_int8_kernel<2><<<M_pad, 256, 0, stream>>>(xb, qb, scales, M, M_pad);
            return cudaGetLastError();
        case 12288:
            hadamard4096_quantize_rows_int8_kernel<3><<<M_pad, 256, 0, stream>>>(xb, qb, scales, M, M_pad);
            return cudaGetLastError();
        default:
            break;
    }
    // Generic path: blocks of TUSK_HADAMARD_BLOCK; a narrower K must be a power of two and is one block.
    int block = K < TUSK_HADAMARD_BLOCK ? K : TUSK_HADAMARD_BLOCK;
    if ((block & (block - 1)) != 0 || K % block != 0 || K > TUSK_HADAMARD_MAX_K) return cudaErrorInvalidValue;
    size_t smem = static_cast<size_t>(K) * sizeof(float);
    // A 12288-wide row needs 48 KiB of dynamic shared memory, which together with the static
    // reduction buffer exceeds the default per-block limit; opt in (sm_80+ allow ~99 KiB).
    // Once, at the largest size this kernel is ever launched with (not per launch: driver call).
    static const cudaError_t attr = cudaFuncSetAttribute(
        hadamard_quantize_rows_int8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(TUSK_HADAMARD_MAX_K * sizeof(float))
    );
    if (attr != cudaSuccess) return attr;
    hadamard_quantize_rows_int8_kernel<<<M_pad, 512, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int8_t*>(q_int8), scales, M, M_pad, K, block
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
