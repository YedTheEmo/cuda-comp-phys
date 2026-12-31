#include "phys/Quantum/Simulation.h"
#include "phys/Quantum/Wavefunction.h"
#include "phys/Support/Device.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

// Maps normalized density s ∈ [0, 1] to a dark-blue -> cyan -> white ramp.
// Gamma (sqrt) lifts faint tunneled waves so they stay clearly visible.
static void colorMapDensity(double Density, double MaxDensity,
                            unsigned char OutRgb[3]) {
  const double Ratio =
      (MaxDensity > 0.0) ? std::clamp(Density / MaxDensity, 0.0, 1.0) : 0.0;
  const double S = std::sqrt(Ratio);

  if (S < 0.35) {
    // Black -> deep blue.
    const double T = S / 0.35;
    OutRgb[0] = static_cast<unsigned char>(10.0 * T);
    OutRgb[1] = static_cast<unsigned char>(35.0 * T);
    OutRgb[2] = static_cast<unsigned char>(130.0 * T);
  } else if (S < 0.75) {
    // Deep blue -> bright cyan.
    const double T = (S - 0.35) / 0.40;
    OutRgb[0] = static_cast<unsigned char>(10.0 + 30.0 * T);
    OutRgb[1] = static_cast<unsigned char>(35.0 + 195.0 * T);
    OutRgb[2] = static_cast<unsigned char>(130.0 + 125.0 * T);
  } else {
    // Bright cyan -> white.
    const double T = (S - 0.75) / 0.25;
    OutRgb[0] = static_cast<unsigned char>(40.0 + 215.0 * T);
    OutRgb[1] = static_cast<unsigned char>(230.0 + 25.0 * T);
    OutRgb[2] = 255;
  }
}

static void writeHeatmapPpm(const std::vector<double> &DensityRows,
                            const std::vector<double> &Potential, int Width,
                            int Height, const char *Path) {
  double MaxDensity = 0.0;
  for (double Val : DensityRows) {
    if (Val > MaxDensity) {
      MaxDensity = Val;
    }
  }

  std::FILE *File = std::fopen(Path, "wb");
  if (File == nullptr) {
    std::fprintf(stderr, "Failed to open %s for writing\n", Path);
    return;
  }

  std::fprintf(File, "P6\n%d %d\n255\n", Width, Height);
  for (int Row = 0; Row < Height; ++Row) {
    for (int Col = 0; Col < Width; ++Col) {
      const std::size_t Index =
          static_cast<std::size_t>(Row) * static_cast<std::size_t>(Width) +
          static_cast<std::size_t>(Col);
      unsigned char Rgb[3];
      colorMapDensity(DensityRows[Index], MaxDensity, Rgb);

      // Blend a subtle gray tint onto barrier columns so V(x) is visible.
      if (Potential[static_cast<std::size_t>(Col)] > 0.0) {
        Rgb[0] = static_cast<unsigned char>(std::min(255, Rgb[0] + 55));
        Rgb[1] = static_cast<unsigned char>(std::min(255, Rgb[1] + 55));
        Rgb[2] = static_cast<unsigned char>(std::min(255, Rgb[2] + 55));
      }
      std::fwrite(Rgb, 1, 3, File);
    }
  }
  std::fclose(File);
}

// Evolves a wavepacket and records a Width x Rows space-time heatmap of |ψ|².
// Optionally writes CSV observables (t, norm, <x>, sigma_x, <T>, <V>, <H>).
static void runSpaceTimeSim(phys::quantum::Wavefunction &State,
                            const phys::quantum::SplitStepPlan &Plan,
                            const phys::quantum::Params &Config,
                            const std::vector<double> &Potential, int Rows,
                            int SubstepsPerRow, double Dt, const char *PpmPath,
                            const char *CsvPath) {
  const std::size_t Width = State.count();
  std::vector<double> DensityRows(static_cast<std::size_t>(Rows) * Width, 0.0);
  std::vector<phys::quantum::Complex> HostPsi;

  std::FILE *Csv = (CsvPath != nullptr) ? std::fopen(CsvPath, "w") : nullptr;
  if (Csv != nullptr) {
    std::fprintf(Csv, "t,norm,x_mean,sigma_x,T,V,H\n");
  }

  for (int Row = 0; Row < Rows; ++Row) {
    // Capture |ψ(x, t)|² before advancing to the next time slice.
    State.copyPsiToHost(HostPsi);
    double MeanV = 0.0;
    for (std::size_t Col = 0; Col < Width; ++Col) {
      const double Re = HostPsi[Col].Re;
      const double Im = HostPsi[Col].Im;
      const double Density = Re * Re + Im * Im;
      DensityRows[static_cast<std::size_t>(Row) * Width + Col] = Density;
      MeanV += Potential[Col] * Density * State.dx();
    }

    if (Csv != nullptr && (Row % 8 == 0 || Row == Rows - 1)) {
      const double Time = static_cast<double>(Row * SubstepsPerRow) * Dt;
      const phys::quantum::PositionObservables Pos =
          phys::quantum::measurePositionObservables(State);
      const phys::quantum::MomentumObservables Mom =
          phys::quantum::measureMomentumObservables(State, Config);
      std::fprintf(Csv, "%.5f,%.12f,%.6f,%.6f,%.6f,%.6f,%.6f\n", Time,
                   Pos.Norm, Pos.MeanX, Pos.SigmaX, Mom.KineticEnergy, MeanV,
                   Mom.KineticEnergy + MeanV);
    }

    // Advance GPU state to the next snapshot row.
    if (Row + 1 < Rows) {
      for (int Sub = 0; Sub < SubstepsPerRow; ++Sub) {
        phys::quantum::stepStrangSplitStep(State, Plan, Config, Dt);
      }
    }
  }

  if (Csv != nullptr) {
    std::fclose(Csv);
  }
  writeHeatmapPpm(DensityRows, Potential, static_cast<int>(Width), Rows,
                  PpmPath);
}

int main() {
  const phys::support::DeviceInfo Info = phys::support::queryDevice(0);
  phys::support::printDeviceInfo(Info);

  // 1D box x ∈ [-20, +20) with N = 512 grid points.
  constexpr std::size_t GridCount = 512;
  constexpr double DomainLength = 40.0;
  phys::quantum::Wavefunction State(GridCount, DomainLength);

  // Initialize normalized Gaussian wavepacket centered at x₀ = -5.0,
  // width σ₀ = 1.5, and initial wavenumber k₀ = 4.0.
  phys::quantum::GaussianConfig Packet;
  Packet.CenterX = -5.0;
  Packet.Sigma = 1.5;
  Packet.InitialK = 4.0;
  phys::quantum::initGaussianWavepacket(State, Packet);

  // Measure Born-rule norm (#51) and position expectation values (#52).
  const phys::quantum::PositionObservables Obs =
      phys::quantum::measurePositionObservables(State);

  std::printf("Quantum grid: N=%zu, L=%.2f, dx=%.6f, dk=%.6f\n",
              State.count(), State.domainLength(), State.dx(), State.dk());
  std::printf("Norm    = %.12f (expected 1.000000000000)\n", Obs.Norm);
  std::printf("<x>     = %.6f     (expected %.6f)\n", Obs.MeanX,
              Packet.CenterX);
  std::printf("sigma_x = %.6f     (expected %.6f)\n", Obs.SigmaX,
              Packet.Sigma);

  // Slice 3: cuFFT round-trip (#7, #47) and momentum-space observables (#52).
  const phys::quantum::Params Config;
  const double FftErr = phys::quantum::verifyFftRoundTrip(State);
  const phys::quantum::MomentumObservables Mom =
      phys::quantum::measureMomentumObservables(State, Config);

  std::printf("\ncuFFT round-trip max error: %.3e (expected ~1e-15)\n", FftErr);
  std::printf("Norm_k  = %.12f (expected 1.000000000000, Parseval)\n",
              Mom.NormK);
  std::printf("<k>     = %.6f     (expected %.6f)\n", Mom.MeanK,
              Packet.InitialK);
  std::printf("sigma_k = %.6f     (expected %.6f)\n", Mom.SigmaK,
              1.0 / (2.0 * Packet.Sigma));
  std::printf("sigma_x * sigma_k = %.6f (Heisenberg min = 0.500000)\n",
              Obs.SigmaX * Mom.SigmaK);
  std::printf("<T>     = %.6f     (expected %.6f)\n", Mom.KineticEnergy,
              0.5 * (Packet.InitialK * Packet.InitialK +
                     1.0 / (4.0 * Packet.Sigma * Packet.Sigma)));

  // Slice 4: Strang split-step free-particle evolution (V = 0).
  constexpr double Dt = 0.01;
  constexpr int Steps = 200; // Total time t = 2.0
  const double TotalTime = Dt * static_cast<double>(Steps);

  phys::quantum::SplitStepPlan Plan(GridCount);
  for (int Step = 0; Step < Steps; ++Step) {
    phys::quantum::stepStrangSplitStep(State, Plan, Config, Dt);
  }

  const phys::quantum::PositionObservables FinalPos =
      phys::quantum::measurePositionObservables(State);
  const phys::quantum::MomentumObservables FinalMom =
      phys::quantum::measureMomentumObservables(State, Config);

  // Analytical free Gaussian packet at time t:
  //   ⟨x(t)⟩ = x₀ + (ħ k₀ / m) · t
  //   σ_x(t) = σ₀ · √(1 + (ħ t / (2 m σ₀²))²)
  const double ExpectedX =
      Packet.CenterX + (Config.Hbar * Packet.InitialK / Config.Mass) * TotalTime;
  const double SpreadRatio = (Config.Hbar * TotalTime) /
                             (2.0 * Config.Mass * Packet.Sigma * Packet.Sigma);
  const double ExpectedSigmaX =
      Packet.Sigma * std::sqrt(1.0 + SpreadRatio * SpreadRatio);

  std::printf("\nFree particle after t = %.2f (%d steps, dt = %.3f):\n",
              TotalTime, Steps, Dt);
  std::printf("Norm    = %.12f (expected 1.000000000000, unitary)\n",
              FinalPos.Norm);
  std::printf("<x(t)>  = %.6f     (expected %.6f)\n", FinalPos.MeanX,
              ExpectedX);
  std::printf("sigma_x = %.6f     (expected %.6f)\n", FinalPos.SigmaX,
              ExpectedSigmaX);
  std::printf("<T(t)>  = %.6f     (expected %.6f, conserved)\n",
              FinalMom.KineticEnergy, Mom.KineticEnergy);

  // Slice 5: Space-time heatmaps for free propagation and barrier tunneling.
  constexpr int Rows = 512;
  constexpr int SubstepsPerRow = 8;
  constexpr double SimTotalTime = 4.0;
  constexpr double SimDt =
      SimTotalTime / static_cast<double>(Rows * SubstepsPerRow);

  phys::quantum::GaussianConfig SimPacket;
  SimPacket.CenterX = -8.0;
  SimPacket.Sigma = 1.2;
  SimPacket.InitialK = 4.0;

  // (a) Free wavepacket propagation & spreading (V = 0).
  std::vector<double> ZeroPot(GridCount, 0.0);
  phys::quantum::Wavefunction FreeState(GridCount, DomainLength);
  FreeState.copyPotentialFromHost(ZeroPot);
  phys::quantum::initGaussianWavepacket(FreeState, SimPacket);
  runSpaceTimeSim(FreeState, Plan, Config, ZeroPot, Rows, SubstepsPerRow, SimDt,
                  "quantum_free.ppm", nullptr);

  // (b) Rectangular potential barrier tunneling:
  // V₀ = 15.0 puts k_thr = √30 ≈ 5.477 at ~3.55 σ_k above k₀ = 4.0,
  // so only ~0.02% of initial kinetic energy exceeds V₀ (virtually pure
  // tunneling rather than classical over-the-barrier transmission).
  constexpr double BarrierCenter = 0.0;
  constexpr double BarrierHalfWidth = 0.2;
  constexpr double BarrierHeight = 15.0;
  std::vector<double> BarrierPot(GridCount, 0.0);
  for (std::size_t J = 0; J < GridCount; ++J) {
    const double X = FreeState.positionAt(J);
    if (std::abs(X - BarrierCenter) <= BarrierHalfWidth) {
      BarrierPot[J] = BarrierHeight;
    }
  }

  phys::quantum::Wavefunction TunnelState(GridCount, DomainLength);
  TunnelState.copyPotentialFromHost(BarrierPot);
  phys::quantum::initGaussianWavepacket(TunnelState, SimPacket);
  runSpaceTimeSim(TunnelState, Plan, Config, BarrierPot, Rows, SubstepsPerRow,
                  SimDt, "quantum_tunneling.ppm", "quantum_observables.csv");

  // Compute total reflection (x < barrier) and transmission (x > barrier).
  std::vector<phys::quantum::Complex> FinalPsi;
  TunnelState.copyPsiToHost(FinalPsi);
  double Reflected = 0.0;
  double Transmitted = 0.0;
  for (std::size_t J = 0; J < GridCount; ++J) {
    const double X = TunnelState.positionAt(J);
    const double Weight =
        (FinalPsi[J].Re * FinalPsi[J].Re + FinalPsi[J].Im * FinalPsi[J].Im) *
        TunnelState.dx();
    if (X < BarrierCenter) {
      Reflected += Weight;
    } else {
      Transmitted += Weight;
    }
  }

  std::printf("\nBarrier tunneling (V0 = %.2f, width = %.2f):\n",
              BarrierHeight, 2.0 * BarrierHalfWidth);
  std::printf("  Reflected R   = %.6f\n", Reflected);
  std::printf("  Transmitted T = %.6f\n", Transmitted);
  std::printf("  R + T         = %.12f (expected 1.000000000000)\n",
              Reflected + Transmitted);
  std::printf("  Wrote quantum_free.ppm, quantum_tunneling.ppm, "
              "quantum_observables.csv\n");
  return 0;
}
