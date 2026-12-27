#include "phys/Ising/Lattice.h"

#include "phys/Support/Error.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace phys::ising {

Lattice::Lattice(int LatticeWidth, int LatticeHeight)
    : Width(LatticeWidth), Height(LatticeHeight) {
  if (Width <= 0 || Height <= 0) {
    std::fprintf(stderr, "Invalid lattice dimensions: %dx%d\n", Width, Height);
    std::exit(EXIT_FAILURE);
  }
  // N = Width · Height. Cast first to avoid 32-bit int overflow on large grids.
  SiteCount =
      static_cast<std::size_t>(Width) * static_cast<std::size_t>(Height);
  // Allocate N bytes directly in GPU VRAM (1 byte per spin sᵢ ∈ {-1, +1}).
  PHYS_CUDA_CHECK(cudaMalloc(&DeviceSpins, SiteCount * sizeof(std::int8_t)));
}

Lattice::~Lattice() {
  if (DeviceSpins != nullptr) {
    // Do not call std::exit() inside a destructor; free without aborting.
    cudaFree(DeviceSpins);
  }
}

void Lattice::copyFromHost(const std::vector<std::int8_t> &HostSpins) {
  if (HostSpins.size() != SiteCount) {
    std::fprintf(stderr, "Host spin buffer size mismatch\n");
    std::exit(EXIT_FAILURE);
  }
  const std::size_t Bytes = SiteCount * sizeof(std::int8_t);
  // Synchronous transfer: CPU RAM -> GPU VRAM.
  PHYS_CUDA_CHECK(
      cudaMemcpy(DeviceSpins, HostSpins.data(), Bytes, cudaMemcpyHostToDevice));
}

void Lattice::copyToHost(std::vector<std::int8_t> &HostSpins) const {
  HostSpins.resize(SiteCount);
  const std::size_t Bytes = SiteCount * sizeof(std::int8_t);
  // Synchronous transfer: GPU VRAM -> CPU RAM.
  PHYS_CUDA_CHECK(
      cudaMemcpy(HostSpins.data(), DeviceSpins, Bytes, cudaMemcpyDeviceToHost));
}

} // namespace phys::ising
