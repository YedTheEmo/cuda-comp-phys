#include "phys/Ising/Lattice.h"
#include "phys/Ising/Simulation.h"
#include "phys/Support/Device.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct SampleSummary {
  double Temperature = 0.0;
  double MeanEnergyPerSpin = 0.0;
  double EnergyStdErrPerSpin = 0.0;
  double MeanAbsMagPerSpin = 0.0;
  double MagStdErrPerSpin = 0.0;
  double HeatCapacityPerSpin = 0.0;
  double SusceptibilityPerSpin = 0.0;
};

static void writeSpinPpm(const phys::ising::Lattice &Grid, const char *Path) {
  std::vector<std::int8_t> HostSpins;
  Grid.copyToHost(HostSpins);

  std::FILE *File = std::fopen(Path, "wb");
  if (File == nullptr) {
    std::fprintf(stderr, "Failed to open %s for writing\n", Path);
    return;
  }

  // Binary PPM (P6): header + 3 RGB bytes per pixel.
  std::fprintf(File, "P6\n%d %d\n255\n", Grid.width(), Grid.height());
  for (std::int8_t Spin : HostSpins) {
    const unsigned char Value = (Spin > 0) ? 255 : 0;
    const unsigned char Pixel[3] = {Value, Value, Value};
    std::fwrite(Pixel, 1, 3, File);
  }
  std::fclose(File);
}

static SampleSummary runTemperaturePoint(int Size, double Temperature,
                                         int BurnInSweeps, int SampleCount,
                                         int SweepsPerSample,
                                         std::uint64_t Seed,
                                         const char *SnapshotPath = nullptr) {
  phys::ising::Lattice Grid(Size, Size);
  phys::ising::initRandomSpins(Grid, Seed);

  phys::ising::Params Config;
  Config.J = 1.0f;
  Config.B = 0.0f;
  Config.Beta = static_cast<float>(1.0 / Temperature);

  const double N = static_cast<double>(Grid.siteCount());
  const double Beta = 1.0 / Temperature;
  std::uint64_t SweepIndex = 0;

  // 1. Burn-in: let the Markov chain reach equilibrium before sampling.
  for (int Step = 0; Step < BurnInSweeps; ++Step) {
    phys::ising::metropolisSweep(Grid, Config, Seed, SweepIndex);
    ++SweepIndex;
  }

  // 2. Collect K samples of E = H(𝐬) and |M| = |M(𝐬)|.
  std::vector<double> Energies;
  std::vector<double> AbsMags;
  Energies.reserve(static_cast<std::size_t>(SampleCount));
  AbsMags.reserve(static_cast<std::size_t>(SampleCount));

  double SumE = 0.0;
  double SumAbsM = 0.0;
  for (int Sample = 0; Sample < SampleCount; ++Sample) {
    for (int Sub = 0; Sub < SweepsPerSample; ++Sub) {
      phys::ising::metropolisSweep(Grid, Config, Seed, SweepIndex);
      ++SweepIndex;
    }
    const phys::ising::Observables Obs =
        phys::ising::measureObservables(Grid, Config);
    const double Energy = Obs.Energy;
    const double AbsMag = std::abs(Obs.Magnetization);
    Energies.push_back(Energy);
    AbsMags.push_back(AbsMag);
    SumE += Energy;
    SumAbsM += AbsMag;
  }

  if (SnapshotPath != nullptr) {
    writeSpinPpm(Grid, SnapshotPath);
  }

  // 3. Sample means: ⟨O⟩ ≈ (1/K) ∑_(k=1)^(K) O(𝐬ₖ).
  const double K = static_cast<double>(SampleCount);
  const double MeanE = SumE / K;
  const double MeanAbsM = SumAbsM / K;

  // 4. Sample variances: Var(O) ≈ (1/(K-1)) ∑ (O(𝐬ₖ) - ⟨O⟩)².
  double VarESum = 0.0;
  double VarMSum = 0.0;
  for (int Sample = 0; Sample < SampleCount; ++Sample) {
    const double DiffE = Energies[Sample] - MeanE;
    const double DiffM = AbsMags[Sample] - MeanAbsM;
    VarESum += DiffE * DiffE;
    VarMSum += DiffM * DiffM;
  }
  const double VarE = VarESum / (K - 1.0);
  const double VarM = VarMSum / (K - 1.0);

  SampleSummary Summary;
  Summary.Temperature = Temperature;
  Summary.MeanEnergyPerSpin = MeanE / N;
  Summary.EnergyStdErrPerSpin = std::sqrt(VarE / K) / N;
  Summary.MeanAbsMagPerSpin = MeanAbsM / N;
  Summary.MagStdErrPerSpin = std::sqrt(VarM / K) / N;
  // C_V / N = β² · Var(E) / N,   χ / N = β · Var(|M|) / N.
  Summary.HeatCapacityPerSpin = (Beta * Beta * VarE) / N;
  Summary.SusceptibilityPerSpin = (Beta * VarM) / N;
  return Summary;
}

int main() {
  // ===---------------------- 2D Ising Formulations -----------------------===
  //
  // Unicode generated via the following website:
  // <https://paulwintz.com/tools/unicodeit>
  //
  // Boltzmann Distribution
  // > Equilibrium probability of a spin state 𝐬 at inverse temperature β.
  //   H(𝐬)     = -J∑_(⟨i,j⟩) sᵢsⱼ - B∑ᵢ sᵢ
  //   P(𝐬)     = e^(-βH(𝐬)) / Z,   Z = ∑_𝐬 e^(-βH(𝐬))
  //   Where:
  //     𝐬        Microstate (s₁, s₂, …, sₙ)
  //     sᵢ       Spin at site i, sᵢ ∈ {-1, +1}
  //     ⟨i,j⟩    Unique nearest-neighbor pair
  //     J        Coupling strength (J > 0: ferromagnetic)
  //     B        External magnetic field
  //     β = 1/T  Inverse temperature
  //     Z        Partition function
  //
  // Thermodynamic Observables
  // > Macroscopic averages and fluctuation responses measured from states.
  //   U        = ⟨E⟩ = ⟨H(𝐬)⟩
  //   M        = ∑_(i=1)^(N) sᵢ,   m = M / N
  //   C_V      = ∂⟨E⟩/∂T = β²(⟨E²⟩ - ⟨E⟩²) = β²Var(E)
  //   χ        = ∂⟨M⟩/∂B = β(⟨M²⟩ - ⟨M⟩²)  = βVar(M)
  //   Where:
  //     U, E     Internal energy / energy of microstate H(𝐬)
  //     N        Total lattice sites (Width · Height; 2^(N) microstates)
  //     M, m     Total magnetization / magnetization per spin
  //     C_V      Heat capacity at constant volume
  //     χ        Magnetic susceptibility
  //     T_c      Critical temperature: 2 / ln(1 + √2) ≈ 2.269 (J = 1, B = 0)
  //
  // Monte Carlo Estimation & Standard Error
  // > Estimates ⟨O⟩ from K sampled states instead of summing all 2^(N).
  //   ⟨O⟩      ≈ (1/K) ∑_(k=1)^(K) O(𝐬ₖ)
  //   Var(O)   ≈ (1/(K-1)) ∑_(k=1)^(K) (O(𝐬ₖ) - ⟨O⟩)²
  //   SE       = √(Var(O) / K)   (use K_eff for correlated MCMC samples)
  //   Where:
  //     O        Any observable (E, M, |M|, …)
  //     K        Number of sampled configurations
  //     𝐬ₖ       The k-th sampled microstate
  //     SE       Standard error of the sample mean
  //
  // Metropolis-Hastings Acceptance (single flip sᵢ → -sᵢ)
  // > Accepts or rejects spin flips so samples follow P(𝐬) without Z.
  //   ΔE       = 2sᵢ(J∑_(j∈𝒩(i)) sⱼ + B)
  //   P_accept = min(1, e^(-βΔE))
  //   Where:
  //     ΔE       Energy change from flipping sᵢ → -sᵢ
  //     𝒩(i)     4 nearest neighbors of site i (periodic/torus)
  //     P_accept Probability of accepting the proposed flip
  //
  // ==========================================================================

  const phys::support::DeviceInfo Info = phys::support::queryDevice(0);
  phys::support::printDeviceInfo(Info);

  constexpr int Size = 64;
  constexpr int BurnInSweeps = 500;
  constexpr int SampleCount = 500;
  constexpr int SweepsPerSample = 2;
  const double N = static_cast<double>(Size * Size);

  // Exact ground-state check: all sᵢ = +1, J = 1, B = 0 => e = -2, m = +1.
  phys::ising::Lattice GroundGrid(Size, Size);
  std::vector<std::int8_t> AllUp(GroundGrid.siteCount(), 1);
  GroundGrid.copyFromHost(AllUp);
  const phys::ising::Params UnitParams;
  const phys::ising::Observables GroundObs =
      phys::ising::measureObservables(GroundGrid, UnitParams);
  std::printf("All +1: e = %.4f, |m| = %.4f (expected -2.0000, 1.0000)\n\n",
              GroundObs.Energy / N, std::abs(GroundObs.Magnetization) / N);

  // Sweep temperature across T_c = 2 / ln(1 + √2) ≈ 2.269.
  const double Temperatures[] = {1.5, 2.0, 2.2, 2.27, 2.35, 2.6, 3.0, 3.5};
  std::printf("%6s %10s %9s %10s %9s %9s %9s\n", "T", "<e>", "SE(e)", "<|m|>",
              "SE(|m|)", "C_V/N", "chi/N");
  for (std::size_t Idx = 0; Idx < sizeof(Temperatures) / sizeof(double);
       ++Idx) {
    const char *SnapshotPath = nullptr;
    if (Temperatures[Idx] == 1.5) {
      SnapshotPath = "ising_T1.50.ppm";
    } else if (Temperatures[Idx] == 2.27) {
      SnapshotPath = "ising_T2.27.ppm";
    } else if (Temperatures[Idx] == 3.5) {
      SnapshotPath = "ising_T3.50.ppm";
    }
    const SampleSummary Row =
        runTemperaturePoint(Size, Temperatures[Idx], BurnInSweeps, SampleCount,
                            SweepsPerSample, 42 + Idx, SnapshotPath);
    std::printf("%6.2f %10.4f %9.4f %10.4f %9.4f %9.4f %9.4f\n",
                Row.Temperature, Row.MeanEnergyPerSpin, Row.EnergyStdErrPerSpin,
                Row.MeanAbsMagPerSpin, Row.MagStdErrPerSpin,
                Row.HeatCapacityPerSpin, Row.SusceptibilityPerSpin);
  }
  return 0;
}
