//===-----------------------------------------------------------------------===
//
// Simulation.h - Host-facing declarations for Quantum Split-Step FFT kernels
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_QUANTUM_SIMULATION_H
#define PHYS_QUANTUM_SIMULATION_H

#include "phys/Quantum/Wavefunction.h"

#include <cstddef>

// x₀	CenterX	Initial mean position of the wavepacket
// σ₀	Sigma	Initial position standard deviation (packet width)
// k₀	InitialK	Initial central wavenumber (momentum p₀ = ħ · k₀)
// ⟨ψ|ψ⟩	Norm	Total probability integral ∫ |ψ(x)|² dx
// ⟨x⟩	MeanX	Position expectation value ∫ x |ψ(x)|² dx
// ⟨x²⟩	MeanX2	Second position moment ∫ x² |ψ(x)|² dx
// σ_x	SigmaX	Position uncertainty √(⟨x²⟩ - ⟨x⟩²)
namespace phys::quantum {

/// Parameters defining an initial 1D Gaussian wavepacket:
///   ψ(x, 0) = (2π σ₀²)^(-1/4) · exp(-(x - x₀)² / (4σ₀²)) · exp(i k₀ x).
struct GaussianConfig {
  // Center position x₀ inside [-L/2, +L/2).
  double CenterX = 0.0;
  // Spatial width σ₀ (must be > 0 and much smaller than L so edges vanish).
  double Sigma = 1.0;
  // Central wavenumber k₀ (gives group velocity v_g = ħ k₀ / m).
  double InitialK = 0.0;
};

/// Position-space observables computed on the GPU via Born's rule (#51, #52).
struct PositionObservables {
  // Total probability ∫ |ψ|² dx (must equal 1.0 for a normalized state).
  double Norm = 0.0;
  // Mean position ⟨x⟩ = ∫ x |ψ|² dx.
  double MeanX = 0.0;
  // Mean squared position ⟨x²⟩ = ∫ x² |ψ|² dx.
  double MeanX2 = 0.0;
  // Position uncertainty (standard deviation) σ_x = √(⟨x²⟩ - ⟨x⟩²).
  double SigmaX = 0.0;
};

/// Initializes State.devicePsi() to a normalized 1D Gaussian wavepacket.
void initGaussianWavepacket(Wavefunction &State, const GaussianConfig &Packet);

/// Computes Norm, ⟨x⟩, ⟨x²⟩, and σ_x on the GPU using shared-memory reduction.
PositionObservables measurePositionObservables(const Wavefunction &State);

/// Physical constants in reduced units (default ħ = 1, m = 1).
struct Params {
  double Hbar = 1.0;
  double Mass = 1.0;
};

/// Momentum-space observables computed via cuFFT + Parseval's theorem.
struct MomentumObservables {
  // Parseval norm ∑ |ψ̂ₘ|² · (Δx / N) (must equal position-space Norm = 1.0).
  double NormK = 0.0;
  // Mean wavenumber ⟨k⟩ = ∑ kₘ wₖ.
  double MeanK = 0.0;
  // Mean momentum ⟨p⟩ = ħ · ⟨k⟩.
  double MeanP = 0.0;
  // Wavenumber uncertainty σ_k = √(⟨k²⟩ - ⟨k⟩²).
  double SigmaK = 0.0;
  // Mean kinetic energy ⟨T⟩ = ∑ (ħ² kₘ² / (2m)) wₖ.
  double KineticEnergy = 0.0;
};

/// Runs Forward cuFFT -> Inverse cuFFT -> divide by N on a scratch copy of
/// State.devicePsi() and returns max |ψ_recovered - ψ_original|.
double verifyFftRoundTrip(const Wavefunction &State);

/// Computes momentum-space observables (#7, #47, #52) on a scratch copy of
/// State.devicePsi() without modifying State.
MomentumObservables measureMomentumObservables(const Wavefunction &State,
                                               const Params &Config);

/// Reusable RAII 1D cuFFT plan for time stepping.
/// Avoids recreating the FFT plan on every split-step iteration.
class SplitStepPlan {
public:
  explicit SplitStepPlan(std::size_t Count);
  ~SplitStepPlan();

  SplitStepPlan(const SplitStepPlan &) = delete;
  SplitStepPlan &operator=(const SplitStepPlan &) = delete;

  int handle() const { return Handle; }

private:
  // Matches CUDA's cufftHandle (verified via static_assert in .cu).
  int Handle = 0;
};

/// Advances State.devicePsi() by one 2nd-order Strang split-step Δt:
///   1. Half-step potential phase:  ψ *= exp(-i V(x) Δt / (2ħ))
///   2. Forward cuFFT:              ψ(x) -> ψ̂(k)
///   3. Full-step kinetic phase:    ψ̂ *= exp(-i ħ k² Δt / (2m)) / N
///   4. Inverse cuFFT:              ψ̂(k) -> ψ(x)
///   5. Half-step potential phase:  ψ *= exp(-i V(x) Δt / (2ħ))
void stepStrangSplitStep(Wavefunction &State, const SplitStepPlan &Plan,
                         const Params &Config, double Dt);

} // namespace phys::quantum

#endif
