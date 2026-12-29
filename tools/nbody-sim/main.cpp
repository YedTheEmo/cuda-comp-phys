#include "phys/NBody/Particles.h"
#include "phys/NBody/Simulation.h"
#include "phys/Support/Device.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

static void writeOrbitPpm(const std::vector<unsigned char> &Pixels, int Size,
                          const char *Path) {
  std::FILE *File = std::fopen(Path, "wb");
  if (File == nullptr) {
    std::fprintf(stderr, "Failed to open %s for writing\n", Path);
    return;
  }
  std::fprintf(File, "P6\n%d %d\n255\n", Size, Size);
  std::fwrite(Pixels.data(), 1, Pixels.size(), File);
  std::fclose(File);
}

static void plotBody(std::vector<unsigned char> &Pixels, int Size, double X,
                     double Y, double HalfExtent, unsigned char R,
                     unsigned char G, unsigned char B) {
  const double U = (X + HalfExtent) / (2.0 * HalfExtent);
  const double V = 1.0 - (Y + HalfExtent) / (2.0 * HalfExtent);
  const int Px = static_cast<int>(U * static_cast<double>(Size - 1));
  const int Py = static_cast<int>(V * static_cast<double>(Size - 1));
  if (Px < 0 || Px >= Size || Py < 0 || Py >= Size) {
    return;
  }
  const std::size_t Offset =
      (static_cast<std::size_t>(Py) * static_cast<std::size_t>(Size) +
       static_cast<std::size_t>(Px)) *
      3;
  Pixels[Offset] = R;
  Pixels[Offset + 1] = G;
  Pixels[Offset + 2] = B;
}

static void plotDot(std::vector<unsigned char> &Pixels, int Size, double X,
                    double Y, double HalfExtent, unsigned char R,
                    unsigned char G, unsigned char B, int Radius = 0) {
  const double U = (X + HalfExtent) / (2.0 * HalfExtent);
  const double V = 1.0 - (Y + HalfExtent) / (2.0 * HalfExtent);
  const int Cx = static_cast<int>(U * static_cast<double>(Size - 1));
  const int Cy = static_cast<int>(V * static_cast<double>(Size - 1));
  for (int Dy = -Radius; Dy <= Radius; ++Dy) {
    for (int Dx = -Radius; Dx <= Radius; ++Dx) {
      const int Px = Cx + Dx;
      const int Py = Cy + Dy;
      if (Px < 0 || Px >= Size || Py < 0 || Py >= Size) {
        continue;
      }
      const std::size_t Offset =
          (static_cast<std::size_t>(Py) * static_cast<std::size_t>(Size) +
           static_cast<std::size_t>(Px)) *
          3;
      Pixels[Offset] = R;
      Pixels[Offset + 1] = G;
      Pixels[Offset + 2] = B;
    }
  }
}

static unsigned char scaleChannel(unsigned char Base, double Intensity) {
  return static_cast<unsigned char>(static_cast<double>(Base) * Intensity);
}

int main() {
  const phys::support::DeviceInfo Info = phys::support::queryDevice(0);
  phys::support::printDeviceInfo(Info);

  // Equal-mass 2-body circular orbit (G = 1, m = 1, r = 1, d = 2, v = 0.5):
  //   aₓ(0) = +0.25,  aₓ(1) = -0.25
  //   K = +0.25,      U = -0.50,      H = -0.25
  phys::nbody::HostParticles<double> Upload(2);
  Upload.PosX = {-1.0, 1.0};
  Upload.VelY = {-0.5, 0.5};
  Upload.Mass = {1.0, 1.0};

  phys::nbody::Particles<double> System(2);
  System.copyFromHost(Upload);

  const phys::nbody::Params<double> Config;
  phys::nbody::computeAccelerationsNaive(System, Config);
  const phys::nbody::Energies<double> Energy =
      phys::nbody::computeEnergies(System, Config);

  phys::nbody::HostParticles<double> Download;
  System.copyToHost(Download);

  std::printf("a_x = (%.4f, %.4f)  (expected +0.2500, -0.2500)\n",
              Download.AccX[0], Download.AccX[1]);
  std::printf("K = %.4f, U = %.4f, H = %.4f  (expected 0.25, -0.50, -0.25)\n",
              Energy.Kinetic, Energy.Potential, Energy.Total);
  std::printf("Virial (2K + U) = %.3e  (expected 0)\n",
              2.0 * Energy.Kinetic + Energy.Potential);

  // Benchmark & #9 relative-error check: Naive vs. Tiled on N = 4096 bodies.
  constexpr std::size_t BenchCount = 4096;
  phys::nbody::HostParticles<double> BenchHost(BenchCount);
  std::mt19937_64 Rng(42);
  std::uniform_real_distribution<double> PosDist(-10.0, 10.0);
  std::uniform_real_distribution<double> MassDist(0.5, 2.0);
  for (std::size_t I = 0; I < BenchCount; ++I) {
    BenchHost.PosX[I] = PosDist(Rng);
    BenchHost.PosY[I] = PosDist(Rng);
    BenchHost.PosZ[I] = PosDist(Rng);
    BenchHost.Mass[I] = MassDist(Rng);
  }

  phys::nbody::Particles<double> NaiveSys(BenchCount);
  phys::nbody::Particles<double> TiledSys(BenchCount);
  NaiveSys.copyFromHost(BenchHost);
  TiledSys.copyFromHost(BenchHost);

  phys::nbody::Params<double> BenchConfig;
  BenchConfig.Softening = 0.05;

  // Warm up once, then time both kernels with CUDA events.
  phys::nbody::computeAccelerationsNaive(NaiveSys, BenchConfig);
  phys::nbody::computeAccelerationsTiled(TiledSys, BenchConfig);
  const float NaiveMs =
      phys::nbody::timeAccelerationsMs(NaiveSys, BenchConfig, false);
  const float TiledMs =
      phys::nbody::timeAccelerationsMs(TiledSys, BenchConfig, true);

  phys::nbody::HostParticles<double> NaiveOut;
  phys::nbody::HostParticles<double> TiledOut;
  NaiveSys.copyToHost(NaiveOut);
  TiledSys.copyToHost(TiledOut);

  double MaxRelErr = 0.0;
  for (std::size_t I = 0; I < BenchCount; ++I) {
    const double DiffX = std::abs(TiledOut.AccX[I] - NaiveOut.AccX[I]);
    const double DiffY = std::abs(TiledOut.AccY[I] - NaiveOut.AccY[I]);
    const double DiffZ = std::abs(TiledOut.AccZ[I] - NaiveOut.AccZ[I]);
    const double RefMag = std::sqrt(NaiveOut.AccX[I] * NaiveOut.AccX[I] +
                                    NaiveOut.AccY[I] * NaiveOut.AccY[I] +
                                    NaiveOut.AccZ[I] * NaiveOut.AccZ[I]);
    const double DiffMag =
        std::sqrt(DiffX * DiffX + DiffY * DiffY + DiffZ * DiffZ);
    const double RelErr = DiffMag / std::max(RefMag, 1e-12);
    MaxRelErr = std::max(MaxRelErr, RelErr);
  }

  std::printf("\nN = %zu benchmark (FP64, eps = 0.05):\n", BenchCount);
  std::printf("  Naive: %.3f ms\n", NaiveMs);
  std::printf("  Tiled: %.3f ms  (%.2fx)\n", TiledMs, NaiveMs / TiledMs);
  std::printf("  Max relative error (tiled vs naive): %.3e\n", MaxRelErr);

  // Slice 4: 10 orbits of Velocity Verlet (FP64) on the 2-body circular orbit.
  constexpr double Dt = 0.01;
  constexpr int Steps = 12566; // ~10 * 4π
  constexpr int SampleEvery = 50;
  constexpr int ImgSize = 256;
  constexpr double HalfExtent = 1.5;

  std::vector<unsigned char> TrailPixels(
      static_cast<std::size_t>(ImgSize) * static_cast<std::size_t>(ImgSize) * 3,
      0);
  std::FILE *Csv = std::fopen("nbody_verlet_energy.csv", "w");
  if (Csv != nullptr) {
    std::fprintf(Csv, "t,K,U,H,rel_err\n");
  }

  // Re-initialize System to the 2-body circular orbit with fresh accelerations.
  System.copyFromHost(Upload);
  phys::nbody::computeAccelerationsTiled(System, Config);
  const phys::nbody::Energies<double> InitialEnergy =
      phys::nbody::computeEnergies(System, Config);
  const double H0 = InitialEnergy.Total;

  double MaxEnergyRelErr = 0.0;
  phys::nbody::HostParticles<double> State;
  for (int Step = 1; Step <= Steps; ++Step) {
    phys::nbody::stepVelocityVerlet(System, Config, Dt);
    if (Step % SampleEvery == 0 || Step == Steps) {
      const phys::nbody::Energies<double> Curr =
          phys::nbody::computeEnergies(System, Config);
      const double RelErr = std::abs(Curr.Total - H0) / std::abs(H0);
      MaxEnergyRelErr = std::max(MaxEnergyRelErr, RelErr);
      if (Csv != nullptr) {
        std::fprintf(Csv, "%.4f,%.12f,%.12f,%.12f,%.6e\n", Step * Dt,
                     Curr.Kinetic, Curr.Potential, Curr.Total, RelErr);
      }
      System.copyToHost(State);
      plotBody(TrailPixels, ImgSize, State.PosX[0], State.PosY[0], HalfExtent,
               255, 180, 60);
      plotBody(TrailPixels, ImgSize, State.PosX[1], State.PosY[1], HalfExtent,
               80, 200, 255);
    }
  }
  if (Csv != nullptr) {
    std::fclose(Csv);
  }
  writeOrbitPpm(TrailPixels, ImgSize, "nbody_orbit.ppm");

  std::printf("\nVelocity Verlet 2-body (10 orbits, dt=%.3f, %d steps):\n", Dt,
              Steps);
  std::printf("  H0 = %.12f\n", H0);
  std::printf("  Max |H(t) - H0| / |H0| = %.3e\n", MaxEnergyRelErr);
  std::printf("  Wrote nbody_verlet_energy.csv and nbody_orbit.ppm\n");

  // Slice 5: 100-orbit comparison (Verlet vs RK4, FP64 vs FP32).
  constexpr double CompDt = 0.05;
  constexpr int CompSteps = 25133; // ~100 * 4π / 0.05
  constexpr int CompSampleEvery = 250;

  phys::nbody::HostParticles<float> UploadF32(2);
  UploadF32.PosX = {-1.0f, 1.0f};
  UploadF32.VelY = {-0.5f, 0.5f};
  UploadF32.Mass = {1.0f, 1.0f};

  const phys::nbody::Params<float> ConfigF32;

  phys::nbody::Particles<double> VerletF64(2);
  phys::nbody::Particles<float> VerletF32(2);
  phys::nbody::Particles<double> Rk4F64(2);
  phys::nbody::Particles<float> Rk4F32(2);
  phys::nbody::Rk4Workspace<double> Rk4WorkF64(2);
  phys::nbody::Rk4Workspace<float> Rk4WorkF32(2);

  VerletF64.copyFromHost(Upload);
  VerletF32.copyFromHost(UploadF32);
  Rk4F64.copyFromHost(Upload);
  Rk4F32.copyFromHost(UploadF32);

  phys::nbody::computeAccelerationsTiled(VerletF64, Config);
  phys::nbody::computeAccelerationsTiled(VerletF32, ConfigF32);

  const double H0VerletF64 = phys::nbody::computeEnergies(VerletF64, Config).Total;
  const float H0VerletF32 =
      phys::nbody::computeEnergies(VerletF32, ConfigF32).Total;
  const double H0Rk4F64 = phys::nbody::computeEnergies(Rk4F64, Config).Total;
  const float H0Rk4F32 = phys::nbody::computeEnergies(Rk4F32, ConfigF32).Total;

  std::FILE *CompCsv = std::fopen("nbody_compare_energy.csv", "w");
  if (CompCsv != nullptr) {
    std::fprintf(CompCsv,
                 "t,verlet_f64_err,verlet_f32_err,rk4_f64_err,rk4_f32_err\n");
  }

  double MaxVerletF64 = 0.0;
  double MaxVerletF32 = 0.0;
  double MaxRk4F64 = 0.0;
  double MaxRk4F32 = 0.0;
  double LastVerletF64 = 0.0;
  double LastVerletF32 = 0.0;
  double LastRk4F64 = 0.0;
  double LastRk4F32 = 0.0;

  for (int Step = 1; Step <= CompSteps; ++Step) {
    phys::nbody::stepVelocityVerlet(VerletF64, Config, CompDt);
    phys::nbody::stepVelocityVerlet(VerletF32, ConfigF32,
                                    static_cast<float>(CompDt));
    phys::nbody::stepRk4(Rk4F64, Rk4WorkF64, Config, CompDt);
    phys::nbody::stepRk4(Rk4F32, Rk4WorkF32, ConfigF32,
                         static_cast<float>(CompDt));

    if (Step % CompSampleEvery == 0 || Step == CompSteps) {
      const double EV64 = phys::nbody::computeEnergies(VerletF64, Config).Total;
      const double EV32 = static_cast<double>(
          phys::nbody::computeEnergies(VerletF32, ConfigF32).Total);
      const double ER64 = phys::nbody::computeEnergies(Rk4F64, Config).Total;
      const double ER32 = static_cast<double>(
          phys::nbody::computeEnergies(Rk4F32, ConfigF32).Total);

      LastVerletF64 = std::abs(EV64 - H0VerletF64) / std::abs(H0VerletF64);
      LastVerletF32 = std::abs(EV32 - static_cast<double>(H0VerletF32)) /
                      std::abs(static_cast<double>(H0VerletF32));
      LastRk4F64 = std::abs(ER64 - H0Rk4F64) / std::abs(H0Rk4F64);
      LastRk4F32 = std::abs(ER32 - static_cast<double>(H0Rk4F32)) /
                   std::abs(static_cast<double>(H0Rk4F32));

      MaxVerletF64 = std::max(MaxVerletF64, LastVerletF64);
      MaxVerletF32 = std::max(MaxVerletF32, LastVerletF32);
      MaxRk4F64 = std::max(MaxRk4F64, LastRk4F64);
      MaxRk4F32 = std::max(MaxRk4F32, LastRk4F32);

      if (CompCsv != nullptr) {
        std::fprintf(CompCsv, "%.2f,%.6e,%.6e,%.6e,%.6e\n", Step * CompDt,
                     LastVerletF64, LastVerletF32, LastRk4F64, LastRk4F32);
      }
    }
  }
  if (CompCsv != nullptr) {
    std::fclose(CompCsv);
  }

  std::printf("\n100-orbit integrator comparison (dt=%.3f, %d steps):\n",
              CompDt, CompSteps);
  std::printf("  %-14s  max_err=%.3e  final_err=%.3e\n", "Verlet FP64",
              MaxVerletF64, LastVerletF64);
  std::printf("  %-14s  max_err=%.3e  final_err=%.3e\n", "Verlet FP32",
              MaxVerletF32, LastVerletF32);
  std::printf("  %-14s  max_err=%.3e  final_err=%.3e\n", "RK4 FP64",
              MaxRk4F64, LastRk4F64);
  std::printf("  %-14s  max_err=%.3e  final_err=%.3e\n", "RK4 FP32",
              MaxRk4F32, LastRk4F32);
  std::printf("  Wrote nbody_compare_energy.csv\n");

  // Inner Solar System (AU, years, M_sun; G = 4π²), 1 full Mars orbit.
  constexpr int TrailSize = 512;
  constexpr double SolarG = 4.0 * 3.14159265358979323846 *
                            3.14159265358979323846;
  constexpr std::size_t SolarCount = 5;
  constexpr double SolarHalfExtent = 1.85;
  constexpr double SolarDt = 0.0005;
  constexpr int SolarSteps = 3762; // ~1.881 yr (1 Mars orbit)

  const double SolarRadii[SolarCount] = {0.0, 0.3871, 0.7233, 1.0, 1.5237};
  const double SolarMasses[SolarCount] = {1.0, 1.660e-7, 2.448e-6, 3.003e-6,
                                          3.227e-7};
  const unsigned char SolarColors[SolarCount][3] = {
      {255, 220, 80},  // Sun
      {190, 190, 195}, // Mercury
      {240, 190, 120}, // Venus
      {70, 170, 255},  // Earth
      {240, 95, 65},   // Mars
  };

  phys::nbody::HostParticles<double> SolarInit(SolarCount);
  double TotalMomentumY = 0.0;
  for (std::size_t I = 0; I < SolarCount; ++I) {
    SolarInit.Mass[I] = SolarMasses[I];
    SolarInit.PosX[I] = SolarRadii[I];
    if (I > 0) {
      const double Speed = std::sqrt(SolarG / SolarRadii[I]);
      SolarInit.VelY[I] = Speed;
      TotalMomentumY += SolarMasses[I] * Speed;
    }
  }
  // Balance Sun momentum so center of mass stays stationary at (0, 0).
  SolarInit.VelY[0] = -TotalMomentumY / SolarMasses[0];

  phys::nbody::Particles<double> SolarSys(SolarCount);
  SolarSys.copyFromHost(SolarInit);
  phys::nbody::Params<double> SolarConfig;
  SolarConfig.G = SolarG;
  phys::nbody::computeAccelerationsTiled(SolarSys, SolarConfig);

  std::vector<unsigned char> SolarPixels(
      static_cast<std::size_t>(TrailSize) *
          static_cast<std::size_t>(TrailSize) * 3,
      0);
  phys::nbody::HostParticles<double> SolarState;
  for (int Step = 1; Step <= SolarSteps; ++Step) {
    phys::nbody::stepVelocityVerlet(SolarSys, SolarConfig, SolarDt);
    if (Step % 4 == 0 || Step == SolarSteps) {
      SolarSys.copyToHost(SolarState);
      const double Progress =
          static_cast<double>(Step) / static_cast<double>(SolarSteps);
      const double Intensity = 0.15 + 0.85 * Progress;
      const int Radius = (Step == SolarSteps) ? 2 : 0;
      for (std::size_t I = 0; I < SolarCount; ++I) {
        const unsigned char R = scaleChannel(SolarColors[I][0], Intensity);
        const unsigned char G = scaleChannel(SolarColors[I][1], Intensity);
        const unsigned char B = scaleChannel(SolarColors[I][2], Intensity);
        plotDot(SolarPixels, TrailSize, SolarState.PosX[I], SolarState.PosY[I],
                SolarHalfExtent, R, G, B, Radius);
      }
    }
  }
  writeOrbitPpm(SolarPixels, TrailSize, "nbody_solar_inner.ppm");
  std::printf("\nInner Solar System (1.88 yr, %d steps): wrote "
              "nbody_solar_inner.ppm\n",
              SolarSteps);

  // 3-body Chenciner-Montgomery figure-eight orbit (G = 1, m = 1, T ≈ 6.3259).
  constexpr std::size_t Fig8Count = 3;
  constexpr double Fig8HalfExtent = 1.25;
  constexpr double Fig8Dt = 0.002;
  constexpr int Fig8Steps = 3163; // ~1 full period

  const unsigned char Fig8Colors[Fig8Count][3] = {
      {255, 110, 80},  // Body 0 (coral)
      {80, 220, 150},  // Body 1 (mint)
      {90, 170, 255},  // Body 2 (sky blue)
  };

  phys::nbody::HostParticles<double> Fig8Init(Fig8Count);
  Fig8Init.PosX = {0.97000436, -0.97000436, 0.0};
  Fig8Init.PosY = {-0.24308753, 0.24308753, 0.0};
  Fig8Init.VelX = {0.466203685, 0.466203685, -0.93240737};
  Fig8Init.VelY = {0.43236573, 0.43236573, -0.86473146};
  Fig8Init.Mass = {1.0, 1.0, 1.0};

  phys::nbody::Particles<double> Fig8Sys(Fig8Count);
  Fig8Sys.copyFromHost(Fig8Init);
  phys::nbody::computeAccelerationsTiled(Fig8Sys, Config);
  const double Fig8H0 = phys::nbody::computeEnergies(Fig8Sys, Config).Total;

  std::vector<unsigned char> Fig8Pixels(
      static_cast<std::size_t>(TrailSize) *
          static_cast<std::size_t>(TrailSize) * 3,
      0);
  phys::nbody::HostParticles<double> Fig8State;
  for (int Step = 1; Step <= Fig8Steps; ++Step) {
    phys::nbody::stepVelocityVerlet(Fig8Sys, Config, Fig8Dt);
    if (Step % 4 == 0 || Step == Fig8Steps) {
      Fig8Sys.copyToHost(Fig8State);
      const double Progress =
          static_cast<double>(Step) / static_cast<double>(Fig8Steps);
      const double Intensity = 0.15 + 0.85 * Progress;
      const int Radius = (Step == Fig8Steps) ? 3 : 0;
      for (std::size_t I = 0; I < Fig8Count; ++I) {
        const unsigned char R = scaleChannel(Fig8Colors[I][0], Intensity);
        const unsigned char G = scaleChannel(Fig8Colors[I][1], Intensity);
        const unsigned char B = scaleChannel(Fig8Colors[I][2], Intensity);
        plotDot(Fig8Pixels, TrailSize, Fig8State.PosX[I], Fig8State.PosY[I],
                Fig8HalfExtent, R, G, B, Radius);
      }
    }
  }
  const double Fig8H1 = phys::nbody::computeEnergies(Fig8Sys, Config).Total;
  writeOrbitPpm(Fig8Pixels, TrailSize, "nbody_figure8.ppm");
  std::printf("3-body figure-8 (1 period, %d steps): |dH|/|H0| = %.3e, wrote "
              "nbody_figure8.ppm\n",
              Fig8Steps, std::abs(Fig8H1 - Fig8H0) / std::abs(Fig8H0));
  return 0;
}
