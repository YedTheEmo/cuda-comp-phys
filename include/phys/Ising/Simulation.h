//===-----------------------------------------------------------------------===
//
// Simulation.h - Host-facing declarations for Ising CUDA kernels
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_ISING_SIMULATION_H
#define PHYS_ISING_SIMULATION_H

#include "phys/Ising/Lattice.h"

#include <cstdint>

namespace phys::ising {

// Physical Parameters in reduced units (k_B = 1).
struct Params {
  // Coupling strength J (> 0 is ferromagnetic)
  float J = 1.0f;
  // External magnetic field B
  float B = 0.0f;
  // Inverse temperature β = 1 / T
  float Beta = 1.0f;
};

/// Initializes every spin sᵢ ∈ {-1, +1} uniformly at random on the GPU.
void initRandomSpins(Lattice &Grid, std::uint64_t Seed);

// Note with regards to the following function:
// Because each cell depends on its four immediate neighbors (up, down, left,
// and right), neighboring cells cannot update at the exact same time without
// causing bugs—so the code treats the grid like a checkerboard, updating all
// red squares simultaneously while the black ones stay frozen, and then
// updating all black squares while the red ones stay frozen. Finally, the grid
// wraps around at the edges like the screen in Pac-Man, which means the width
// and height must be even numbers so opposite colors always meet at the seam
// where the edges wrap around; if a side were odd, two squares of the same
// color would touch across the seam and break the checkerboard pattern.

/// Perform one full checkerboard Metropolis-Hastings Sweep (red then black)
/// Requires even Width and height so periodic wrap-around preserves parity.
void metropolisSweep(Lattice &Grid, const Params &Config, std::uint64_t Seed,
                     std::uint64_t SweepIndex);

/// Instantaneous extensive observables for one microstate 𝐬.
struct Observables {
  // Total energy H(𝐬).
  double Energy = 0.0;
  // Total magnetization M(𝐬) = ∑_(i=1)^(N) sᵢ.
  double Magnetization = 0.0;
};

/// Computes H(𝐬) and M(𝐬) on the GPU using shared-memory block reductions.
Observables measureObservables(const Lattice &Grid, const Params &Config);

} // namespace phys::ising

#endif
