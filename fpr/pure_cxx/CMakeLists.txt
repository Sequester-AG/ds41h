cmake_minimum_required(VERSION 3.20)
project(fpr_pure_cxx LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90a)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(fpr_pure_m1 SHARED
    safetensors_reader.cpp
    vision_tower.cu
    sampler_cxx.cu
    hsd_glue_cxx.cu
    deepgemm_pure.cpp
    engram_pure.cpp
    wcache_pure.cpp
    cuda_ops_pure.cu
    ptx_fused_ops.cu
)

target_include_directories(fpr_pure_m1 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(fpr_pure_m1 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
# IMPORTANT: Do NOT use --use_fast_math on sampler_cxx.cu, cuda_ops_pure.cu, or ptx_fused_ops.cu so IEEE-754 math stays exact!
set_source_files_properties(sampler_cxx.cu cuda_ops_pure.cu ptx_fused_ops.cu PROPERTIES
    COMPILE_OPTIONS "-O3;-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter"
)

target_link_libraries(fpr_pure_m1 PUBLIC
    CUDA::cudart
    CUDA::cublasLt
)

# Pure C-ABI DeepGEMM table (replaces fpr/kernels/attn_dense/dg_cabi.cpp — ZERO libtorch!)
add_library(fpr_dg_pure SHARED dg_pure.cpp)
target_include_directories(fpr_dg_pure PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../engine/mixed_cxx
)
target_link_libraries(fpr_dg_pure PRIVATE fpr_pure_m1 CUDA::cuda_driver)
target_compile_options(fpr_dg_pure PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

# Pure C-ABI W4A8/W4A16 Prefill MoE (ds41h moe_route.cu + moe_prefill.cu — ZERO libtorch / ZERO Python!)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../ds41h/kernels/moe_prefill.cu" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../ds41h/kernels/moe_route.cu")
    add_library(fpr_k_moe_prefill SHARED
        moe_route_pure.cu
        moe_prefill_pure_cabi.cu
    )
    target_include_directories(fpr_k_moe_prefill BEFORE PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/moe_prefill_shim
    )
    target_include_directories(fpr_k_moe_prefill PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../engine/mixed_cxx
        ${CMAKE_CURRENT_SOURCE_DIR}/../../ds41h/kernels
    )
    set_target_properties(fpr_k_moe_prefill PROPERTIES CUDA_ARCHITECTURES 90a)
    target_compile_options(fpr_k_moe_prefill PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -std=c++17 --expt-relaxed-constexpr -Xcompiler=-fPIC>
    )
    target_link_libraries(fpr_k_moe_prefill PRIVATE CUDA::cudart CUDA::cuda_driver)
endif()

# Pure C-ABI FlashMLA SM90a + SMXX library (ZERO Python, ZERO libtorch!)
set(FLASHMLA_CSRC "" CACHE PATH "Path to FlashMLA/csrc directory")
if(FLASHMLA_CSRC AND EXISTS "${FLASHMLA_CSRC}/params.h")
    set(FMLA_SOURCES
        flashmla_pure.cpp
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/decode/sparse/instantiations/v4_persistent_h64.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/decode/sparse/instantiations/v4_persistent_h128.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/decode/sparse/instantiations/v32_persistent_h64.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/decode/sparse/instantiations/v32_persistent_h128.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/prefill/sparse/instantiations/phase1_k512.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/prefill/sparse/instantiations/phase1_k512_topklen.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/prefill/sparse/instantiations/phase1_k576.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/legacy/sm90/prefill/sparse/instantiations/phase1_k576_topklen.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/smxx/decode/combine/combine.cu"
        "${FLASHMLA_CSRC}/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu"
    )
    add_library(fpr_flashmla_pure SHARED ${FMLA_SOURCES})
    target_include_directories(fpr_flashmla_pure PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../engine/mixed_cxx
        "${FLASHMLA_CSRC}"
        "${FLASHMLA_CSRC}/3rdparty/cutlass/include"
        "${FLASHMLA_CSRC}/3rdparty/cutlass/tools/util/include"
        "${FLASHMLA_CSRC}/3rdparty/kerutils/include"
    )
    target_compile_definitions(fpr_flashmla_pure PRIVATE
        FLASH_MLA_IS_BUILD_ON_CUDA=1
        $<$<COMPILE_LANGUAGE:CXX>:KERUTILS_IS_BUILD_ON_CUDA=1>
        CUTLASS_ENABLE_TENSOR_CORE_MMA=1
    )
    set_target_properties(fpr_flashmla_pure PROPERTIES CUDA_ARCHITECTURES 90a)
    target_compile_options(fpr_flashmla_pure PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math -DNDEBUG -Xcompiler=-fPIC>
    )
    target_link_libraries(fpr_flashmla_pure PRIVATE CUDA::cudart CUDA::cuda_driver)
endif()

add_executable(test_m1 test_m1.cpp)
target_link_libraries(test_m1 PRIVATE fpr_pure_m1)
target_compile_options(test_m1 PRIVATE -O3 -Wall -Wextra)

add_executable(test_m2 test_m2.cpp)
target_link_libraries(test_m2 PRIVATE fpr_pure_m1)
target_compile_options(test_m2 PRIVATE -O3 -Wall -Wextra)

add_executable(test_m4_libs test_m4_libs.cpp)
target_include_directories(test_m4_libs PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../engine/mixed_cxx
)
target_link_libraries(test_m4_libs PRIVATE CUDA::cudart dl)
target_compile_options(test_m4_libs PRIVATE -O3 -Wall -Wextra)

add_executable(test_m5_gpu_parity test_m5_gpu_parity.cpp)
target_link_libraries(test_m5_gpu_parity PRIVATE fpr_pure_m1 CUDA::cudart)
target_compile_options(test_m5_gpu_parity PRIVATE -O3 -Wall -Wextra)

add_executable(test_ptx_fused test_ptx_fused.cu)
target_link_libraries(test_ptx_fused PRIVATE fpr_pure_m1 CUDA::cudart CUDA::cublasLt)
target_compile_options(test_ptx_fused PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
