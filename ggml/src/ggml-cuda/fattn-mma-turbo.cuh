// Fused TurboQuant (turbo2/3/4 PolarQuant) MMA flash-attention DECODE launcher.
//
// The f16 MMA kernel (flash_attn_ext_f16 in fattn-mma-f16.cuh) is templated on type_K/type_V.
// For turbo types ggml_cuda_fattn_kv_dtype<> yields a 1-byte tag type, so launch_fattn passes
// raw byte pitches (nb11/nb21), the f16 pre-conversion is skipped (need_f16_K/V = false), the
// pipeline is forced to a single synchronous stage, and the in-kernel tile loaders
// (flash_attn_ext_turbo_load_tile) dequantize raw blocks straight into SRAM.
// Q is ALREADY rotated at the graph level (src/llama-graph.cpp) and the FA output is
// inverse-rotated there too: this path does NO inline FWHT.

#pragma once

#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"

template <int DKQ, int DV, int ncols1, int ncols2, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_mma_turbo_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static_assert(type_K == GGML_TYPE_TURBO2_0 || type_K == GGML_TYPE_TURBO3_0 || type_K == GGML_TYPE_TURBO4_0, "turbo K expected");
    static_assert(type_V == GGML_TYPE_TURBO2_0 || type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_TURBO4_0, "turbo V expected");
    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, ncols1, ncols2, type_K, type_V>(ctx, dst);
}

// Instances live in template-instances/fattn-mma-turbo-instance-*.cu and instantiate the shared
// mma_f16 case for the turbo types.
#define DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, ncols1, ncols2, tK, tV) \
    DECL_FATTN_MMA_F16_CASE(DKQ, DV, ncols1, ncols2, tK, tV)

// The reachable (ncols1, ncols2) set for Q->ne[1] in {1..4} with turing_mma_available
// is exactly: (1,8),(2,8),(4,8),(2,4),(4,4),(4,2),(8,1). Declare those externs only.
#define DECL_FATTN_MMA_TURBO_ALL(DKQ, DV, tK, tV)                 \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 1, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 2, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 2, 4, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 4, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 2, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 8, 1, tK, tV); \

DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
