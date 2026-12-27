#include "phys/Ising/Simulation.h"

#include "phys/Support/Error.h"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace phys::ising {

// __global__ marks a CUDA kernel: called from CPU, executed on the GPU.
// Each thread initializes exactly one lattice site (X, Y).
__global__ void initRandomSpinsKernel(std::int8_t *Spins, int Width, int Height,
                                      std::uint64_t Seed) {
  // Map 2D block/thread coordinates to lattice site (x, y).
  const int X = blockIdx.x * blockDim.x + threadIdx.x;
  const int Y = blockIdx.y * blockDim.y + threadIdx.y;
  if (X >= Width || Y >= Height) {
    return;
  }

  // Row-major flat index: i = y · Width + x.
  const std::size_t Index =
      static_cast<std::size_t>(Y) * static_cast<std::size_t>(Width) +
      static_cast<std::size_t>(X);

  // Counter-based Philox RNG: unique stream per site using sequence = Index.
  curandStatePhilox4_32_10_t State;
  curand_init(Seed, Index, 0, &State);

  // curand_uniform returns u ∈ (0, 1]. Map to sᵢ ∈ {-1, +1} with equal prob.
  const float Uniform = curand_uniform(&State);
  Spins[Index] = (Uniform < 0.5f) ? static_cast<std::int8_t>(-1)
                                  : static_cast<std::int8_t>(1);
}

void initRandomSpins(Lattice &Grid, std::uint64_t Seed) {
  const int Width = Grid.width();
  const int Height = Grid.height();

  // 16x16 = 256 threads per block (8 warps of 32 threads).
  const dim3 Block(16, 16);
  // Ceiling division ensures every site (X, Y) is covered.
  const dim3 GridDims((Width + Block.x - 1) / Block.x,
                      (Height + Block.y - 1) / Block.y);

  // Launch kernel asynchronously on the GPU.
  initRandomSpinsKernel<<<GridDims, Block>>>(Grid.deviceData(), Width, Height,
                                             Seed);
  // Catch invalid launch parameters (e.g., bad block dims).
  PHYS_CUDA_CHECK(cudaGetLastError());
  // Wait for kernel completion so subsequent errors surface here.
  PHYS_CUDA_CHECK(cudaDeviceSynchronize());
}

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
__global__ void metropolisSweepKernel(std::int8_t *Spins, int Width,
                                      int Height, int Color, float J, float B,
                                      float Beta, std::uint64_t Seed,
                                      std::uint64_t SweepIndex) {
  const int X = blockIdx.x * blockDim.x + threadIdx.x;
  const int Y = blockIdx.y * blockDim.y + threadIdx.y;
  if (X >= Width || Y >= Height) {
    return;
  }

  // Only update sites matching the active checkerboard sublattice (0 or 1).
  if (((X + Y) & 1) != Color) {
    return;
  }

  // Periodic (torus) nearest-neighbor coordinates 𝒩(i).
  const int Left = (X == 0) ? Width - 1 : X - 1;
  const int Right = (X == Width - 1) ? 0 : X + 1;
  const int Up = (Y == 0) ? Height - 1 : Y - 1;
  const int Down = (Y == Height - 1) ? 0 : Y + 1;

  const std::size_t W = static_cast<std::size_t>(Width);
  const std::size_t Index =
      static_cast<std::size_t>(Y) * W + static_cast<std::size_t>(X);

  const int Spin = Spins[Index];
  const int NeighborSum =
      Spins[static_cast<std::size_t>(Y) * W + static_cast<std::size_t>(Left)] +
      Spins[static_cast<std::size_t>(Y) * W + static_cast<std::size_t>(Right)] +
      Spins[static_cast<std::size_t>(Up) * W + static_cast<std::size_t>(X)] +
      Spins[static_cast<std::size_t>(Down) * W + static_cast<std::size_t>(X)];

  // Local energy change: ΔE = 2sᵢ(J∑_(j∈𝒩(i)) sⱼ + B).
  const float DeltaE = 2.0f * static_cast<float>(Spin) *
                       (J * static_cast<float>(NeighborSum) + B);

  // Always accept energy-lowering or neutral moves (ΔE ≤ 0).
  if (DeltaE <= 0.0f) {
    Spins[Index] = static_cast<std::int8_t>(-Spin);
    return;
  }

  // Advance Philox offset by SweepIndex for a fresh independent sample.
  curandStatePhilox4_32_10_t State;
  curand_init(Seed, Index, SweepIndex, &State);
  const float Uniform = curand_uniform(&State);

  // Boltzmann acceptance criterion: P_accept = e^(-βΔE).
  const float AcceptProb = expf(-Beta * DeltaE);
  if (Uniform < AcceptProb) {
    Spins[Index] = static_cast<std::int8_t>(-Spin);
  }
}

void metropolisSweep(Lattice &Grid, const Params &Config, std::uint64_t Seed,
                     std::uint64_t SweepIndex) {
  const int Width = Grid.width();
  const int Height = Grid.height();
  if ((Width & 1) != 0 || (Height & 1) != 0) {
    std::fprintf(stderr, "Checkerboard requires even dims, got %dx%d\n", Width,
                 Height);
    std::exit(EXIT_FAILURE);
  }

  const dim3 Block(16, 16);
  const dim3 GridDims((Width + Block.x - 1) / Block.x,
                      (Height + Block.y - 1) / Block.y);

  // Red pass (Color = 0), then black pass (Color = 1).
  // Both launch on the default stream, so red finishes before black begins.
  for (int Color = 0; Color < 2; ++Color) {
    metropolisSweepKernel<<<GridDims, Block>>>(
        Grid.deviceData(), Width, Height, Color, Config.J, Config.B,
        Config.Beta, Seed, SweepIndex);
    PHYS_CUDA_CHECK(cudaGetLastError());
  }
}

constexpr int ReduceBlockSize = 256;

__global__ void measureObservablesKernel(const std::int8_t *Spins, int Width,
                                         int Height, float J, float B,
                                         double *OutEnergy, double *OutMag) {
  // Fast on-chip scratchpad shared only by threads in this block.
  __shared__ double SharedEnergy[ReduceBlockSize];
  __shared__ double SharedMag[ReduceBlockSize];

  const unsigned LocalId = threadIdx.x;
  const std::size_t SiteCount =
      static_cast<std::size_t>(Width) * static_cast<std::size_t>(Height);
  const std::size_t Index =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(LocalId);

  double LocalEnergy = 0.0;
  double LocalMag = 0.0;
  if (Index < SiteCount) {
    const int X = static_cast<int>(Index % static_cast<std::size_t>(Width));
    const int Y = static_cast<int>(Index / static_cast<std::size_t>(Width));
    const int Right = (X == Width - 1) ? 0 : X + 1;
    const int Down = (Y == Height - 1) ? 0 : Y + 1;

    const std::size_t W = static_cast<std::size_t>(Width);
    const double Spin = static_cast<double>(Spins[Index]);
    const double SpinRight =
        static_cast<double>(Spins[static_cast<std::size_t>(Y) * W +
                                  static_cast<std::size_t>(Right)]);
    const double SpinDown =
        static_cast<double>(Spins[static_cast<std::size_t>(Down) * W +
                                  static_cast<std::size_t>(X)]);

    // Count only right and down bonds so each unique pair ⟨i,j⟩ counts once.
    LocalEnergy = -static_cast<double>(J) * Spin * (SpinRight + SpinDown) -
                  static_cast<double>(B) * Spin;
    LocalMag = Spin;
  }

  SharedEnergy[LocalId] = LocalEnergy;
  SharedMag[LocalId] = LocalMag;
  // Wait until every thread in this block has written its value.
  __syncthreads();

  // Tree reduction: 256 -> 128 -> 64 -> ... -> 1.
  for (unsigned Stride = blockDim.x / 2; Stride > 0; Stride >>= 1) {
    if (LocalId < Stride) {
      SharedEnergy[LocalId] += SharedEnergy[LocalId + Stride];
      SharedMag[LocalId] += SharedMag[LocalId + Stride];
    }
    // Wait before the next halving step reads updated partial sums.
    __syncthreads();
  }

  // Only thread 0 of each block adds the block sum into global VRAM.
  if (LocalId == 0) {
    atomicAdd(OutEnergy, SharedEnergy[0]);
    atomicAdd(OutMag, SharedMag[0]);
  }
}

Observables measureObservables(const Lattice &Grid, const Params &Config) {
  double *DeviceSums = nullptr;
  // Allocate 2 doubles on GPU: [0] = Energy, [1] = Magnetization.
  PHYS_CUDA_CHECK(cudaMalloc(&DeviceSums, 2 * sizeof(double)));
  PHYS_CUDA_CHECK(cudaMemset(DeviceSums, 0, 2 * sizeof(double)));

  const std::size_t SiteCount = Grid.siteCount();
  const unsigned GridSize = static_cast<unsigned>(
      (SiteCount + ReduceBlockSize - 1) / ReduceBlockSize);

  measureObservablesKernel<<<GridSize, ReduceBlockSize>>>(
      Grid.deviceData(), Grid.width(), Grid.height(), Config.J, Config.B,
      DeviceSums, DeviceSums + 1);
  PHYS_CUDA_CHECK(cudaGetLastError());
  PHYS_CUDA_CHECK(cudaDeviceSynchronize());

  double HostSums[2] = {0.0, 0.0};
  PHYS_CUDA_CHECK(cudaMemcpy(HostSums, DeviceSums, 2 * sizeof(double),
                             cudaMemcpyDeviceToHost));
  PHYS_CUDA_CHECK(cudaFree(DeviceSums));

  Observables Result;
  Result.Energy = HostSums[0];
  Result.Magnetization = HostSums[1];
  return Result;
}

} // namespace phys::ising
