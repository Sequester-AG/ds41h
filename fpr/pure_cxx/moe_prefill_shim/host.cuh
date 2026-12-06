// Zero-libtorch, zero-Python pure CUDA host.cuh shim for ds41h moe_prefill.cu & moe_route.cu.
#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace fpr_mpf_detail {
inline thread_local cudaStream_t g_stream = nullptr;
}

namespace c10 {
namespace cuda {
inline cudaStream_t getCurrentCUDAStream() { return fpr_mpf_detail::g_stream; }
}  // namespace cuda
}  // namespace c10

#define TORCH_CHECK(cond, ...)                                                           \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "[moe_prefill_pure] check failed: %s\n", #cond);              \
      throw std::runtime_error("moe_prefill_pure check failed: " #cond);                 \
    }                                                                                    \
  } while (0)

template <auto Kernel>
void opt_in_smem(int bytes) {
  static bool done[32] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 32 && !done[dev]) {
    TORCH_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess);
    done[dev] = true;
  }
}

template <class... Params, class... Args>
void launch_pdl(const char* name, void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = fpr_mpf_detail::g_stream;
  config.attrs = &attr;
  config.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[moe_prefill_pure] %s launch failed: %s\n", name, cudaGetErrorString(err));
    throw std::runtime_error(cudaGetErrorString(err));
  }
}
