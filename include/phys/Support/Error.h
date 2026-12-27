//===-----------------------------------------------------------------------===
//
// Error.h abstraction layer above CUDA Error Model
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_SUPPORT_ERROR_H
#define PHYS_SUPPORT_ERROR_H

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace phys::support {

/// Checks a CUDA runtime status code and exits with context on failure.
inline void checkCUDA(cudaError_t Status, const char *File, int Line) {
  // CUDA C APIs return cudaError_t instead of throwing exceptions.
  if (Status == cudaSuccess) {
    return;
  }
  // cudaGetErrorString converts the status enum into a readable message.
  std::fprintf(stderr, "CUDA error at %s:%d: %s\n", File, Line,
               cudaGetErrorString(Status));
  std::exit(EXIT_FAILURE);
}

} // namespace phys::support

// Macro captures the call site's __FILE__ and __LINE__ instead of checkCUDA's.
#define PHYS_CUDA_CHECK(Call)                                                  \
  ::phys::support::checkCUDA((Call), __FILE__, __LINE__)

#endif
