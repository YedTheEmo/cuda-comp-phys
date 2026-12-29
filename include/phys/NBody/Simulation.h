//===-----------------------------------------------------------------------===
//
// Simulation.h - Host-facing declarations for N-body CUDA kernels
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_NBODY_SIMULATION_H
#define PHYS_NBODY_SIMULATION_H

#include "phys/NBody/Particles.h"

#include <cstddef>

// G	G	Gravitational constant
// ε	Softening	Plummer softening length
// K	Kinetic	Total kinetic energy
// U	Potential	Total gravitational potential energy
// H	Total	Total Hamiltonian energy (K + U)
// Δt	Dt	Integration time step
// ℝ	Real	Floating-point precision type (FP32 or FP64)
namespace phys::nbody {

/// Physical parameters for softened Newtonian gravitation.
template <typename Real> struct Params {
  // Gravitational constant G.
  Real G = Real(1);
  // Plummer softening length ε (> 0 prevents r -> 0 singularities).
  Real Softening = Real(0);
};

/// Instantaneous system energies for Hamiltonian verification H = K + U.
template <typename Real> struct Energies {
  Real Kinetic = Real(0);
  Real Potential = Real(0);
  Real Total = Real(0);
};

/// Computes pairwise gravitational accelerations 𝐚ᵢ using the naive O(N²)
/// GPU kernel (one thread per body, direct VRAM reads).
template <typename Real>
void computeAccelerationsNaive(Particles<Real> &System,
                               const Params<Real> &Config);

/// Computes kinetic K, potential U, and total Hamiltonian H = K + U on the GPU.
template <typename Real>
Energies<Real> computeEnergies(const Particles<Real> &System,
                               const Params<Real> &Config);

/// Computes pairwise gravitational accelerations 𝐚ᵢ using the shared-memory
/// tiled O(N²) GPU kernel (caches BlockSize bodies per tile in SRAM).
template <typename Real>
void computeAccelerationsTiled(Particles<Real> &System,
                               const Params<Real> &Config);

/// Measures GPU execution time in milliseconds for one acceleration launch
/// using CUDA events (UseTiled = false for naive, true for tiled).
template <typename Real>
float timeAccelerationsMs(Particles<Real> &System, const Params<Real> &Config,
                          bool UseTiled);

/// Advances the system by one symplectic Velocity Verlet step (kick-drift-kick).
/// Assumes System accelerations are already computed for the current positions.
template <typename Real>
void stepVelocityVerlet(Particles<Real> &System, const Params<Real> &Config,
                        Real Dt);

/// Reusable GPU scratch buffers for 4th-order Runge-Kutta (RK4) stages.
/// Avoids cudaMalloc/cudaFree inside the inner time-stepping loop.
template <typename Real>
struct Rk4Workspace {
  Particles<Real> Base;
  Particles<Real> Temp;
  Particles<Real> SumK;

  explicit Rk4Workspace(std::size_t Count)
      : Base(Count), Temp(Count), SumK(Count) {}
};

/// Advances the system by one non-symplectic 4th-order Runge-Kutta (RK4) step.
/// Uses 4 gravity evaluations per step (k₁, k₂, k₃, k₄).
template <typename Real>
void stepRk4(Particles<Real> &System, Rk4Workspace<Real> &Work,
             const Params<Real> &Config, Real Dt);

} // namespace phys::nbody

#endif
