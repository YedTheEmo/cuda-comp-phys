#include "phys/Quantum/Simulation.h"

#include "phys/Support/Error.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

// N	Count	Number of discrete spatial grid points
// L	DomainLength	Total spatial box width [-L/2, +L/2)
// Δx	Dx	Uniform spatial grid spacing (L / N)
// j	Index	Spatial grid index (0 .. N - 1)
// xⱼ	X	Physical coordinate at index j (-L/2 + j · Δx)
// x₀	CenterX	Initial Gaussian center position
// σ₀	Sigma	Initial Gaussian width
// k₀	InitialK	Initial central wavenumber (p₀ = ħ · k₀)
// |ψⱼ|²	ProbDensity	Probability density Re(ψⱼ)² + Im(ψⱼ)²
// wⱼ	Weight	Discrete probability |ψⱼ|² · Δx at site j
namespace phys::quantum {

constexpr int BlockSize = 256;
constexpr double TwoPi = 6.28318530717958647692;

// __global__ kernel: one thread initializes one spatial grid point xⱼ.
// Implements:
//   ψ(xⱼ, 0) = (2π σ₀²)^(-1/4) · exp(-(xⱼ - x₀)² / (4σ₀²)) · exp(i k₀ xⱼ)
// Using Euler's formula: exp(i θ) = cos(θ) + i sin(θ).
__global__ void initGaussianKernel(cufftDoubleComplex *Psi, std::size_t Count,
                                   double DomainLength, double Dx,
                                   double CenterX, double Sigma,
                                   double InitialK) {
  const std::size_t Index =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (Index >= Count) {
    return;
  }

  // Physical position xⱼ = -L/2 + j · Δx.
  const double X = -0.5 * DomainLength + static_cast<double>(Index) * Dx;
  const double Offset = X - CenterX;

  // Normalization factor: (2π σ₀²)^(-1/4).
  // Check: squaring gives (2π σ₀²)^(-1/2), the standard Gaussian PDF prefactor.
  const double NormFactor = pow(TwoPi * Sigma * Sigma, -0.25);

  // Real Gaussian envelope: exp(-(x - x₀)² / (4σ₀²)).
  // Squaring gives exp(-(x - x₀)² / (2σ₀²)), variance = σ₀².
  const double Envelope =
      NormFactor * exp(-(Offset * Offset) / (4.0 * Sigma * Sigma));

  // Complex phase factor e^(i k₀ x) encodes initial momentum p₀ = ħ k₀.
  const double Phase = InitialK * X;
  Psi[Index].x = Envelope * cos(Phase); // Re(ψⱼ)
  Psi[Index].y = Envelope * sin(Phase); // Im(ψⱼ)
}

// Single-pass shared-memory tree reduction computing three integrals at once:
//   OutSums[0] = ∑ |ψⱼ|² · Δx      (Norm, #51)
//   OutSums[1] = ∑ xⱼ |ψⱼ|² · Δx   (⟨x⟩,  #52)
//   OutSums[2] = ∑ xⱼ² |ψⱼ|² · Δx  (⟨x²⟩, #52)
__global__ void measurePositionKernel(const cufftDoubleComplex *Psi,
                                      std::size_t Count, double DomainLength,
                                      double Dx, double *OutSums) {
  // Per-block SRAM scratchpads for parallel tree reduction.
  __shared__ double SharedNorm[BlockSize];
  __shared__ double SharedX[BlockSize];
  __shared__ double SharedX2[BlockSize];

  const unsigned LocalId = threadIdx.x;
  const std::size_t Index =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(LocalId);

  // Out-of-bounds threads contribute 0.0 and stay alive for __syncthreads().
  double LocalNorm = 0.0;
  double LocalX = 0.0;
  double LocalX2 = 0.0;
  if (Index < Count) {
    const double Re = Psi[Index].x;
    const double Im = Psi[Index].y;
    // Born rule (#51): probability density ρⱼ = |ψⱼ|² = Re² + Im².
    const double ProbDensity = Re * Re + Im * Im;
    // Multiply by Δx to convert density into discrete probability weight wⱼ.
    const double Weight = ProbDensity * Dx;
    const double X = -0.5 * DomainLength + static_cast<double>(Index) * Dx;

    LocalNorm = Weight;
    LocalX = X * Weight;
    LocalX2 = X * X * Weight;
  }

  SharedNorm[LocalId] = LocalNorm;
  SharedX[LocalId] = LocalX;
  SharedX2[LocalId] = LocalX2;
  // Wait until every thread in this block has written its contribution.
  __syncthreads();

  // Tree reduction: 256 -> 128 -> 64 -> ... -> 1 in log₂(256) = 8 rounds.
  for (unsigned Stride = blockDim.x / 2; Stride > 0; Stride >>= 1) {
    if (LocalId < Stride) {
      SharedNorm[LocalId] += SharedNorm[LocalId + Stride];
      SharedX[LocalId] += SharedX[LocalId + Stride];
      SharedX2[LocalId] += SharedX2[LocalId + Stride];
    }
    // Barrier before next halving round reads updated partial sums.
    __syncthreads();
  }

  // Only thread 0 of each block adds its block totals into global VRAM.
  if (LocalId == 0) {
    atomicAdd(&OutSums[0], SharedNorm[0]);
    atomicAdd(&OutSums[1], SharedX[0]);
    atomicAdd(&OutSums[2], SharedX2[0]);
  }
}

void initGaussianWavepacket(Wavefunction &State, const GaussianConfig &Packet) {
  const std::size_t Count = State.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);

  // Reinterpret header-safe Complex* as cuFFT's identical cufftDoubleComplex*.
  auto *DevicePsi = reinterpret_cast<cufftDoubleComplex *>(State.devicePsi());
  initGaussianKernel<<<GridSize, BlockSize>>>(
      DevicePsi, Count, State.domainLength(), State.dx(), Packet.CenterX,
      Packet.Sigma, Packet.InitialK);
  PHYS_CUDA_CHECK(cudaGetLastError());
}

PositionObservables measurePositionObservables(const Wavefunction &State) {
  // Allocate and zero 3 doubles in VRAM: [0]=Norm, [1]=⟨x⟩, [2]=⟨x²⟩.
  double *DeviceSums = nullptr;
  constexpr std::size_t SumBytes = 3 * sizeof(double);
  PHYS_CUDA_CHECK(cudaMalloc(&DeviceSums, SumBytes));
  PHYS_CUDA_CHECK(cudaMemset(DeviceSums, 0, SumBytes));

  const std::size_t Count = State.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);

  const auto *DevicePsi =
      reinterpret_cast<const cufftDoubleComplex *>(State.devicePsi());
  measurePositionKernel<<<GridSize, BlockSize>>>(
      DevicePsi, Count, State.domainLength(), State.dx(), DeviceSums);
  PHYS_CUDA_CHECK(cudaGetLastError());
  PHYS_CUDA_CHECK(cudaDeviceSynchronize());

  // Copy only the 3 final scalars (24 bytes) back to the CPU.
  double HostSums[3] = {0.0, 0.0, 0.0};
  PHYS_CUDA_CHECK(
      cudaMemcpy(HostSums, DeviceSums, SumBytes, cudaMemcpyDeviceToHost));
  PHYS_CUDA_CHECK(cudaFree(DeviceSums));

  PositionObservables Result;
  Result.Norm = HostSums[0];
  Result.MeanX = HostSums[1];
  Result.MeanX2 = HostSums[2];

  // Variance: Var(x) = ⟨x²⟩ - ⟨x⟩². Clamp tiny negative roundoff to 0.
  const double Variance = Result.MeanX2 - Result.MeanX * Result.MeanX;
  Result.SigmaX = (Variance > 0.0) ? std::sqrt(Variance) : 0.0;
  return Result;
}

// cuFFT uses its own cufftResult enum rather than cudaError_t.
static void checkCufft(cufftResult Status, const char *File, int Line) {
  if (Status == CUFFT_SUCCESS) {
    return;
  }
  std::fprintf(stderr, "cuFFT error at %s:%d: code %d\n", File, Line,
               static_cast<int>(Status));
  std::exit(EXIT_FAILURE);
}

#define PHYS_CUFFT_CHECK(Call)                                                 \
  ::phys::quantum::checkCufft((Call), __FILE__, __LINE__)

// RAII owner for a 1D double-precision complex-to-complex cuFFT plan.
struct ScopedCufftPlan {
  cufftHandle Handle = 0;

  explicit ScopedCufftPlan(std::size_t Count) {
    PHYS_CUFFT_CHECK(
        cufftPlan1d(&Handle, static_cast<int>(Count), CUFFT_Z2Z, 1));
  }

  ~ScopedCufftPlan() { cufftDestroy(Handle); }

  ScopedCufftPlan(const ScopedCufftPlan &) = delete;
  ScopedCufftPlan &operator=(const ScopedCufftPlan &) = delete;
};

// Returns the wrapped physical wavenumber kₘ for FFT bin index m ∈ [0, N):
//   m <  N/2  =>  kₘ = m · Δk          (0, +Δk, ..., +(N/2 - 1)Δk)
//   m >= N/2  =>  kₘ = (m - N) · Δk    (-(N/2)Δk, ..., -Δk)
__device__ __forceinline__ double fftWavenumber(std::size_t Index,
                                                std::size_t Count, double Dk) {
  const std::size_t Half = Count / 2;
  const double SignedIndex =
      (Index < Half) ? static_cast<double>(Index)
                     : static_cast<double>(static_cast<long long>(Index) -
                                           static_cast<long long>(Count));
  return SignedIndex * Dk;
}

// Divides every complex element by N to normalize cuFFT's inverse transform.
__global__ void scaleComplexKernel(cufftDoubleComplex *Data, std::size_t Count,
                                   double Scale) {
  const std::size_t Index =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (Index >= Count) {
    return;
  }
  Data[Index].x *= Scale;
  Data[Index].y *= Scale;
}

// Computes four momentum-space integrals in one shared-memory reduction pass:
//   OutSums[0] = ∑ |ψ̂ₘ|² · (Δx / N)           (Parseval norm)
//   OutSums[1] = ∑ kₘ · wₖ                    (⟨k⟩)
//   OutSums[2] = ∑ kₘ² · wₖ                   (⟨k²⟩)
//   OutSums[3] = ∑ (ħ² kₘ² / (2m)) · wₖ       (⟨T⟩)
__global__ void measureMomentumKernel(const cufftDoubleComplex *PsiK,
                                      std::size_t Count, double Dx, double Dk,
                                      double Hbar, double Mass,
                                      double *OutSums) {
  __shared__ double SharedNorm[BlockSize];
  __shared__ double SharedK[BlockSize];
  __shared__ double SharedK2[BlockSize];
  __shared__ double SharedT[BlockSize];

  const unsigned LocalId = threadIdx.x;
  const std::size_t Index =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(LocalId);

  double LocalNorm = 0.0;
  double LocalK = 0.0;
  double LocalK2 = 0.0;
  double LocalT = 0.0;
  if (Index < Count) {
    const double Re = PsiK[Index].x;
    const double Im = PsiK[Index].y;
    // Discrete Parseval weight: Δx / N compensates for unnormalized DFT.
    const double Weight =
        (Re * Re + Im * Im) * (Dx / static_cast<double>(Count));
    const double K = fftWavenumber(Index, Count, Dk);
    const double K2 = K * K;
    const double Kinetic = (Hbar * Hbar * K2) / (2.0 * Mass);

    LocalNorm = Weight;
    LocalK = K * Weight;
    LocalK2 = K2 * Weight;
    LocalT = Kinetic * Weight;
  }

  SharedNorm[LocalId] = LocalNorm;
  SharedK[LocalId] = LocalK;
  SharedK2[LocalId] = LocalK2;
  SharedT[LocalId] = LocalT;
  __syncthreads();

  for (unsigned Stride = blockDim.x / 2; Stride > 0; Stride >>= 1) {
    if (LocalId < Stride) {
      SharedNorm[LocalId] += SharedNorm[LocalId + Stride];
      SharedK[LocalId] += SharedK[LocalId + Stride];
      SharedK2[LocalId] += SharedK2[LocalId + Stride];
      SharedT[LocalId] += SharedT[LocalId + Stride];
    }
    __syncthreads();
  }

  if (LocalId == 0) {
    atomicAdd(&OutSums[0], SharedNorm[0]);
    atomicAdd(&OutSums[1], SharedK[0]);
    atomicAdd(&OutSums[2], SharedK2[0]);
    atomicAdd(&OutSums[3], SharedT[0]);
  }
}

double verifyFftRoundTrip(const Wavefunction &State) {
  const std::size_t Count = State.count();
  const std::size_t Bytes = Count * sizeof(cufftDoubleComplex);

  // Copy ψ into a scratch VRAM buffer so State stays untouched.
  cufftDoubleComplex *Scratch = nullptr;
  PHYS_CUDA_CHECK(cudaMalloc(&Scratch, Bytes));
  PHYS_CUDA_CHECK(
      cudaMemcpy(Scratch, State.devicePsi(), Bytes, cudaMemcpyDeviceToDevice));

  ScopedCufftPlan Plan(Count);
  // Forward DFT: ψ(x) -> ψ̂(k), in-place.
  PHYS_CUFFT_CHECK(cufftExecZ2Z(Plan.Handle, Scratch, Scratch, CUFFT_FORWARD));
  // Inverse DFT: ψ̂(k) -> N · ψ(x), in-place.
  PHYS_CUFFT_CHECK(cufftExecZ2Z(Plan.Handle, Scratch, Scratch, CUFFT_INVERSE));

  // Normalize by 1 / N to recover ψ(x).
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  scaleComplexKernel<<<GridSize, BlockSize>>>(Scratch, Count,
                                              1.0 / static_cast<double>(Count));
  PHYS_CUDA_CHECK(cudaGetLastError());
  PHYS_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<Complex> Original;
  std::vector<Complex> Recovered(Count);
  State.copyPsiToHost(Original);
  PHYS_CUDA_CHECK(
      cudaMemcpy(Recovered.data(), Scratch, Bytes, cudaMemcpyDeviceToHost));
  PHYS_CUDA_CHECK(cudaFree(Scratch));

  double MaxErr = 0.0;
  for (std::size_t J = 0; J < Count; ++J) {
    const double ErrRe = std::abs(Recovered[J].Re - Original[J].Re);
    const double ErrIm = std::abs(Recovered[J].Im - Original[J].Im);
    if (ErrRe > MaxErr) {
      MaxErr = ErrRe;
    }
    if (ErrIm > MaxErr) {
      MaxErr = ErrIm;
    }
  }
  return MaxErr;
}

MomentumObservables measureMomentumObservables(const Wavefunction &State,
                                               const Params &Config) {
  const std::size_t Count = State.count();
  const std::size_t Bytes = Count * sizeof(cufftDoubleComplex);

  cufftDoubleComplex *Scratch = nullptr;
  PHYS_CUDA_CHECK(cudaMalloc(&Scratch, Bytes));
  PHYS_CUDA_CHECK(
      cudaMemcpy(Scratch, State.devicePsi(), Bytes, cudaMemcpyDeviceToDevice));

  ScopedCufftPlan Plan(Count);
  PHYS_CUFFT_CHECK(cufftExecZ2Z(Plan.Handle, Scratch, Scratch, CUFFT_FORWARD));

  double *DeviceSums = nullptr;
  constexpr std::size_t SumBytes = 4 * sizeof(double);
  PHYS_CUDA_CHECK(cudaMalloc(&DeviceSums, SumBytes));
  PHYS_CUDA_CHECK(cudaMemset(DeviceSums, 0, SumBytes));

  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  measureMomentumKernel<<<GridSize, BlockSize>>>(
      Scratch, Count, State.dx(), State.dk(), Config.Hbar, Config.Mass,
      DeviceSums);
  PHYS_CUDA_CHECK(cudaGetLastError());
  PHYS_CUDA_CHECK(cudaDeviceSynchronize());

  double HostSums[4] = {0.0, 0.0, 0.0, 0.0};
  PHYS_CUDA_CHECK(
      cudaMemcpy(HostSums, DeviceSums, SumBytes, cudaMemcpyDeviceToHost));
  PHYS_CUDA_CHECK(cudaFree(DeviceSums));
  PHYS_CUDA_CHECK(cudaFree(Scratch));

  MomentumObservables Result;
  Result.NormK = HostSums[0];
  Result.MeanK = HostSums[1];
  Result.MeanP = Config.Hbar * Result.MeanK;
  const double VarK = HostSums[2] - Result.MeanK * Result.MeanK;
  Result.SigmaK = (VarK > 0.0) ? std::sqrt(VarK) : 0.0;
  Result.KineticEnergy = HostSums[3];
  return Result;
}

static_assert(sizeof(int) == sizeof(cufftHandle),
              "SplitStepPlan::Handle must match cufftHandle size");

SplitStepPlan::SplitStepPlan(std::size_t Count) {
  cufftHandle PlanHandle = 0;
  PHYS_CUFFT_CHECK(
      cufftPlan1d(&PlanHandle, static_cast<int>(Count), CUFFT_Z2Z, 1));
  Handle = static_cast<int>(PlanHandle);
}

SplitStepPlan::~SplitStepPlan() {
  cufftDestroy(static_cast<cufftHandle>(Handle));
}

// Multiplies one complex value by exp(-i * Angle) = cos(Angle) - i sin(Angle).
// Since |exp(-i * Angle)| = 1, this rotates phase without changing |ψ|².
__device__ __forceinline__ cufftDoubleComplex
multiplyPhaseNeg(cufftDoubleComplex Value, double Angle) {
  const double CosA = cos(Angle);
  const double SinA = sin(Angle);
  cufftDoubleComplex Result;
  Result.x = Value.x * CosA + Value.y * SinA;
  Result.y = Value.y * CosA - Value.x * SinA;
  return Result;
}

// Position-space half-potential operator:
//   ψⱼ <- exp(-i · Vⱼ · Δt / (2ħ)) · ψⱼ
// Notice this never changes |ψⱼ|² directly; it bends the spatial phase
// gradient, which the kinetic step then turns into deflection/reflection.
__global__ void applyPotentialPhaseKernel(cufftDoubleComplex *Psi,
                                          const double *Potential,
                                          std::size_t Count,
                                          double HalfDtOverHbar) {
  const std::size_t Index =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (Index >= Count) {
    return;
  }
  const double Angle = Potential[Index] * HalfDtOverHbar;
  Psi[Index] = multiplyPhaseNeg(Psi[Index], Angle);
}

// Momentum-space full kinetic operator with fused 1 / N FFT normalization:
//   ψ̂ₘ <- (1 / N) · exp(-i · ħ · kₘ² · Δt / (2m)) · ψ̂ₘ
__global__ void applyKineticPhaseKernel(cufftDoubleComplex *PsiK,
                                        std::size_t Count, double Dk,
                                        double HbarDtOver2M, double InvCount) {
  const std::size_t Index =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (Index >= Count) {
    return;
  }
  const double K = fftWavenumber(Index, Count, Dk);
  const double Angle = HbarDtOver2M * K * K;
  cufftDoubleComplex Rotated = multiplyPhaseNeg(PsiK[Index], Angle);
  Rotated.x *= InvCount;
  Rotated.y *= InvCount;
  PsiK[Index] = Rotated;
}

void stepStrangSplitStep(Wavefunction &State, const SplitStepPlan &Plan,
                         const Params &Config, double Dt) {
  const std::size_t Count = State.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  auto *DevicePsi = reinterpret_cast<cufftDoubleComplex *>(State.devicePsi());
  const cufftHandle CufftPlan = static_cast<cufftHandle>(Plan.handle());

  const double HalfDtOverHbar = (0.5 * Dt) / Config.Hbar;
  const double HbarDtOver2M = (Config.Hbar * Dt) / (2.0 * Config.Mass);
  const double InvCount = 1.0 / static_cast<double>(Count);

  // All 5 operations run on the default stream, so CUDA guarantees strict
  // sequential order on the GPU without stalling the CPU between steps.

  // 1. Half-step potential evolution in position space.
  applyPotentialPhaseKernel<<<GridSize, BlockSize>>>(
      DevicePsi, State.devicePotential(), Count, HalfDtOverHbar);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // 2. Forward DFT: ψ(x) -> ψ̂(k).
  PHYS_CUFFT_CHECK(
      cufftExecZ2Z(CufftPlan, DevicePsi, DevicePsi, CUFFT_FORWARD));

  // 3. Full-step kinetic evolution in momentum space (with fused 1/N scale).
  applyKineticPhaseKernel<<<GridSize, BlockSize>>>(
      DevicePsi, Count, State.dk(), HbarDtOver2M, InvCount);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // 4. Inverse DFT: ψ̂(k) -> ψ(x).
  PHYS_CUFFT_CHECK(
      cufftExecZ2Z(CufftPlan, DevicePsi, DevicePsi, CUFFT_INVERSE));

  // 5. Half-step potential evolution in position space.
  applyPotentialPhaseKernel<<<GridSize, BlockSize>>>(
      DevicePsi, State.devicePotential(), Count, HalfDtOverHbar);
  PHYS_CUDA_CHECK(cudaGetLastError());
}

} // namespace phys::quantum
