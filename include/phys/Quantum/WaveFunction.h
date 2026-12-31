//===-----------------------------------------------------------------------===
//
// Wavefunction.h - 1D complex wavefunction ψ(x) and potential V(x) on GPU
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_QUANTUM_WAVEFUNCTION_H
#define PHYS_QUANTUM_WAVEFUNCTION_H

#include <cstddef>
#include <vector>

// N	Count	Number of discrete spatial grid points
// L	DomainLength	Total spatial box width [-L/2, +L/2)
// Δx	Dx	Uniform spatial grid spacing (L / N)
// Δk	Dk	Momentum-space wavenumber spacing (2π / (N · Δx))
// ψ(x)	DevicePsi, HostPsi	Complex probability amplitude array
// V(x)	DevicePotential, HostPotential	Real potential energy landscape array
namespace phys::quantum {

/// Plain C++ complex number with exact binary layout matching
/// cufftDoubleComplex ({double Re, double Im}). Keeps <cufft.h> and
/// <cuda_runtime.h> out of public headers and host callers.
struct alignas(16) Complex {
  double Re = 0.0;
  double Im = 0.0;
};

/// Owns a 1D uniform spatial grid x ∈ [-L/2, +L/2) in GPU VRAM holding:
///   - ψ(x): complex wavefunction amplitudes (cufftDoubleComplex layout)
///   - V(x): real potential energy values sampled at each grid point xⱼ
///
/// Grid coordinates are:
///   xⱼ = -L/2 + j · Δx,   where Δx = L / N and j = 0, 1, ..., N - 1.
/// The periodic DFT endpoint xₙ = +L/2 wraps back to x₀ = -L/2.
class Wavefunction {
public:
  /// Allocates N complex amplitudes for ψ and N doubles for V in GPU VRAM.
  /// Both buffers are zero-initialized on the device.
  Wavefunction(std::size_t Count, double DomainLength);

  /// Frees both GPU buffers.
  ~Wavefunction();

  // Disable copying so two instances cannot double-free the same VRAM pointers.
  Wavefunction(const Wavefunction &) = delete;
  Wavefunction &operator=(const Wavefunction &) = delete;

  /// Uploads host complex amplitudes ψ into GPU VRAM.
  void copyPsiFromHost(const std::vector<Complex> &HostPsi);

  /// Downloads GPU complex amplitudes ψ into HostPsi (resizing if needed).
  void copyPsiToHost(std::vector<Complex> &HostPsi) const;

  /// Uploads host potential energy array V(x) into GPU VRAM.
  void copyPotentialFromHost(const std::vector<double> &HostPotential);

  /// Downloads GPU potential energy array V(x) into HostPotential.
  void copyPotentialToHost(std::vector<double> &HostPotential) const;

  /// Returns spatial coordinate xⱼ = -L/2 + j · Δx for grid index j.
  double positionAt(std::size_t Index) const {
    return -0.5 * DomainLength + static_cast<double>(Index) * Dx;
  }

  std::size_t count() const { return Count; }

  double domainLength() const { return DomainLength; }

  double dx() const { return Dx; }

  double dk() const { return Dk; }

  Complex *devicePsi() { return DevicePsi; }

  const Complex *devicePsi() const { return DevicePsi; }

  double *devicePotential() { return DevicePotential; }

  const double *devicePotential() const { return DevicePotential; }

private:
  // Total number of spatial grid points N (powers of 2 give fastest cuFFT).
  std::size_t Count = 0;
  // Total physical width L of the simulated 1D box [-L/2, +L/2).
  double DomainLength = 0.0;
  // Spatial step Δx = L / N.
  double Dx = 0.0;
  // Fundamental wavenumber step Δk = 2π / L used by FFT frequency bins.
  double Dk = 0.0;

  // Raw VRAM pointers; never dereference these directly on the CPU.
  Complex *DevicePsi = nullptr;
  double *DevicePotential = nullptr;
};

} // namespace phys::quantum

#endif
