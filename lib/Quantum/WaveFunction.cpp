#include "phys/Quantum/Wavefunction.h"

#include "phys/Support/Error.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Verify at compile time that our header-safe Complex struct can be
// safely reinterpreted as cuFFT's cufftDoubleComplex inside .cu kernels.
static_assert(sizeof(phys::quantum::Complex) == sizeof(cufftDoubleComplex),
              "Complex must match cufftDoubleComplex size");
static_assert(alignof(phys::quantum::Complex) == alignof(cufftDoubleComplex),
              "Complex must match cufftDoubleComplex alignment");

// N	Count	Number of discrete spatial grid points
// L	DomainLength	Total spatial box width [-L/2, +L/2)
// Δx	Dx	Uniform spatial grid spacing (L / N)
// Δk	Dk	Momentum-space wavenumber spacing (2π / L)
namespace phys::quantum {

static constexpr double TwoPi = 6.28318530717958647692;

Wavefunction::Wavefunction(std::size_t GridCount, double Length)
    : Count(GridCount), DomainLength(Length) {
  if (Count == 0 || DomainLength <= 0.0) {
    std::fprintf(stderr, "Invalid wavefunction grid: N=%zu, L=%.4f\n", Count,
                 DomainLength);
    std::exit(EXIT_FAILURE);
  }

  // Uniform spatial grid spacing Δx = L / N.
  Dx = DomainLength / static_cast<double>(Count);
  // Dual momentum-space spacing Δk = 2π / (N · Δx) = 2π / L.
  // A wider spatial box L gives finer resolution in momentum space k.
  Dk = TwoPi / DomainLength;

  // Allocate ψ(x) (16 bytes per complex double) and V(x) (8 bytes per double).
  const std::size_t PsiBytes = Count * sizeof(Complex);
  const std::size_t PotBytes = Count * sizeof(double);
  PHYS_CUDA_CHECK(cudaMalloc(&DevicePsi, PsiBytes));
  PHYS_CUDA_CHECK(cudaMalloc(&DevicePotential, PotBytes));

  // Zero-initialize both arrays so newly constructed states are deterministic
  // (ψ = 0, free particle V = 0) before the caller fills them.
  PHYS_CUDA_CHECK(cudaMemset(DevicePsi, 0, PsiBytes));
  PHYS_CUDA_CHECK(cudaMemset(DevicePotential, 0, PotBytes));
}

Wavefunction::~Wavefunction() {
  // Never call std::exit inside a destructor; free any allocated VRAM safely.
  if (DevicePsi != nullptr) {
    cudaFree(DevicePsi);
  }
  if (DevicePotential != nullptr) {
    cudaFree(DevicePotential);
  }
}

void Wavefunction::copyPsiFromHost(const std::vector<Complex> &HostPsi) {
  if (HostPsi.size() != Count) {
    std::fprintf(stderr, "Host psi size mismatch: got %zu, expected %zu\n",
                 HostPsi.size(), Count);
    std::exit(EXIT_FAILURE);
  }
  // Synchronous transfer: CPU RAM -> GPU VRAM.
  PHYS_CUDA_CHECK(cudaMemcpy(DevicePsi, HostPsi.data(), Count * sizeof(Complex),
                             cudaMemcpyHostToDevice));
}

void Wavefunction::copyPsiToHost(std::vector<Complex> &HostPsi) const {
  HostPsi.resize(Count);
  // Synchronous transfer: GPU VRAM -> CPU RAM.
  PHYS_CUDA_CHECK(cudaMemcpy(HostPsi.data(), DevicePsi, Count * sizeof(Complex),
                             cudaMemcpyDeviceToHost));
}

void Wavefunction::copyPotentialFromHost(
    const std::vector<double> &HostPotential) {
  if (HostPotential.size() != Count) {
    std::fprintf(stderr,
                 "Host potential size mismatch: got %zu, expected %zu\n",
                 HostPotential.size(), Count);
    std::exit(EXIT_FAILURE);
  }
  PHYS_CUDA_CHECK(cudaMemcpy(DevicePotential, HostPotential.data(),
                             Count * sizeof(double), cudaMemcpyHostToDevice));
}

void Wavefunction::copyPotentialToHost(
    std::vector<double> &HostPotential) const {
  HostPotential.resize(Count);
  PHYS_CUDA_CHECK(cudaMemcpy(HostPotential.data(), DevicePotential,
                             Count * sizeof(double), cudaMemcpyDeviceToHost));
}

} // namespace phys::quantum
