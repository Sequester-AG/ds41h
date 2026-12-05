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
)

target_include_directories(fpr_pure_m1 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(fpr_pure_m1 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
# IMPORTANT: Do NOT use --use_fast_math on sampler_cxx.cu so IEEE-754 logf/expf/div stay exact!
set_source_files_properties(sampler_cxx.cu PROPERTIES
    COMPILE_OPTIONS "-O3;-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter"
)

target_link_libraries(fpr_pure_m1 PUBLIC
    CUDA::cudart
    CUDA::cublasLt
)

add_executable(test_m1 test_m1.cpp)
target_link_libraries(test_m1 PRIVATE fpr_pure_m1)
target_compile_options(test_m1 PRIVATE -O3 -Wall -Wextra)

add_executable(test_m2 test_m2.cpp)
target_link_libraries(test_m2 PRIVATE fpr_pure_m1)
target_compile_options(test_m2 PRIVATE -O3 -Wall -Wextra)
