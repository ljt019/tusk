#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

enum TuskQuantMode : int32_t {
    TUSK_QUANT_BF16 = 0,
    TUSK_QUANT_FP8  = 1,
    TUSK_QUANT_INT8 = 2,
};

static constexpr float TUSK_FP8_E4M3_MAX = 448.0f;
static constexpr float TUSK_INT8_MAX_F   = 127.0f;
// Hadamard rotation for INT8 (quant.cu): block size along K, and the widest row staged in shared
// memory (12288 fp32 = 48 KiB; the launcher opts in past the default limit).
static constexpr int   TUSK_HADAMARD_BLOCK = 4096;
static constexpr int   TUSK_HADAMARD_MAX_K = 12288;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16(x);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Race-free 2-barrier block reduction (requires blockDim.x % 32 == 0, blockDim.x <= 1024).
// Every warp loads `smem[lane]` into a register BEFORE the second barrier, so `smem` is
// completely dead on return and can be immediately reused in back-to-back reductions with
// zero WAR race across warps.
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (lane < nwarps) ? smem[lane] : 0.0f;
    __syncthreads();
    return warp_reduce_sum(out);
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (lane < nwarps) ? smem[lane] : -FLT_MAX;
    __syncthreads();
    return warp_reduce_max(out);
}

// Helper: pack 8 fp32 values into 8 FP8_E4M3 or INT8 bytes (returned as uint2 for a single 8B store)
template <TuskQuantMode MODE>
__device__ __forceinline__ uint2 quantize_pack8(const float v[8], float inv_scale) {
    uint32_t lo = 0, hi = 0;
    if constexpr (MODE == TUSK_QUANT_FP8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float q0 = fminf(fmaxf(v[i] * inv_scale, -TUSK_FP8_E4M3_MAX), TUSK_FP8_E4M3_MAX);
            float q1 = fminf(fmaxf(v[i + 4] * inv_scale, -TUSK_FP8_E4M3_MAX), TUSK_FP8_E4M3_MAX);
            __nv_fp8_e4m3 f0(q0);
            __nv_fp8_e4m3 f1(q1);
            lo |= (static_cast<uint32_t>(f0.__x) << (i * 8));
            hi |= (static_cast<uint32_t>(f1.__x) << (i * 8));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float q0 = fminf(fmaxf(v[i] * inv_scale, -TUSK_INT8_MAX_F), TUSK_INT8_MAX_F);
            float q1 = fminf(fmaxf(v[i + 4] * inv_scale, -TUSK_INT8_MAX_F), TUSK_INT8_MAX_F);
            uint8_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(q0)));
            uint8_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(q1)));
            lo |= (static_cast<uint32_t>(b0) << (i * 8));
            hi |= (static_cast<uint32_t>(b1) << (i * 8));
        }
    }
    return make_uint2(lo, hi);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    // Matches PyTorch F.softplus(beta=1, threshold=20)
    return (x > 20.0f) ? x : log1pf(expf(x));
}
