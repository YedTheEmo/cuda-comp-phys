#include "phys/NBody/Simulation.h"
#include "phys/Support/Error.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

// N	Count	Total number of bodies
// i	I	Target body index
// j	J	Source body index exerting gravity on body i
// G	G	Gravitational constant
// ε²	SofteningSq	Squared Plummer softening length
// mᵢ, mⱼ	Mi, Mass[J], SharedM[K]	Mass of body i / body j
// 𝐫ᵢ = (xᵢ,yᵢ,zᵢ)	Xi, Yi, Zi	Position of body i
// 𝐫ᵢⱼ = 𝐫ⱼ - 𝐫ᵢ	Dx, Dy, Dz	Displacement vector from body i to body j
// |𝐫ᵢⱼ|² + ε²	DistSq	Softened squared distance
// 1 / √(|𝐫ᵢⱼ|² + ε²)	InvDist	Softened inverse distance
// 1 / (|𝐫ᵢⱼ|² + ε²)^(3/2)	InvDist3	Softened inverse cubed distance
// G mⱼ / |𝐫ᵢⱼ|³	Scale	Scalar gravity factor (mᵢ cancels in 𝐅ᵢ / mᵢ)
// 𝐚ᵢ = (aₓ,aᵧ,a_z)	Ax, Ay, Az	Accumulated acceleration of body i
// 𝐯ᵢ = (vₓ,vᵧ,v_z)	Vx, Vy, Vz	Velocity of body i
// 𝐯(t + ½Δt)	VxHalf, VyHalf, VzHalf	Half-step Velocity Verlet velocity
// Kᵢ, K	LocalK, SharedK, OutKinetic	Kinetic energy (per body / block / total)
// Uᵢ, U	LocalU, SharedU, OutPotential	Potential energy (per body / block / total)
// Δt	Dt	Integration time step
// ½Δt	HalfDt	Half integration time step
// ℝ	Real	Floating-point precision type (FP32 or FP64)
namespace phys::nbody {

constexpr int BlockSize = 256;

template <typename Real>
__global__ void
computeAccelerationsNaiveKernel(const Real *PosX, const Real *PosY,
                                const Real *PosZ, const Real *Mass, Real *AccX,
                                Real *AccY, Real *AccZ, std::size_t Count,
                                Real G, Real SofteningSq) {
  const std::size_t I = static_cast<std::size_t>(blockIdx.x) *
                            static_cast<std::size_t>(blockDim.x) +
                        static_cast<std::size_t>(threadIdx.x);
  if (I >= Count) {
    return;
  }

  const Real Xi = PosX[I];
  const Real Yi = PosY[I];
  const Real Zi = PosZ[I];

  Real Ax = Real(0);
  Real Ay = Real(0);
  Real Az = Real(0);

  // Sum contributions from every other body j != i.
  for (std::size_t J = 0; J < Count; ++J) {
    if (J == I) {
      continue;
    }
    const Real Dx = PosX[J] - Xi;
    const Real Dy = PosY[J] - Yi;
    const Real Dz = PosZ[J] - Zi;
    const Real DistSq = Dx * Dx + Dy * Dy + Dz * Dz + SofteningSq;
    const Real InvDist = Real(1) / sqrt(DistSq);
    const Real InvDist3 = InvDist * InvDist * InvDist;
    // Mass mᵢ cancels in 𝐚ᵢ = 𝐅ᵢ / mᵢ = G ∑_(j≠i) mⱼ 𝐫ᵢⱼ / |𝐫ᵢⱼ|³.
    const Real Scale = G * Mass[J] * InvDist3;
    Ax += Scale * Dx;
    Ay += Scale * Dy;
    Az += Scale * Dz;
  }

  AccX[I] = Ax;
  AccY[I] = Ay;
  AccZ[I] = Az;
}

template <typename Real>
__global__ void
computeEnergiesKernel(const Real *PosX, const Real *PosY, const Real *PosZ,
                      const Real *VelX, const Real *VelY, const Real *VelZ,
                      const Real *Mass, std::size_t Count, Real G,
                      Real SofteningSq, Real *OutKinetic, Real *OutPotential) {
  __shared__ Real SharedK[BlockSize];
  __shared__ Real SharedU[BlockSize];

  const unsigned LocalId = threadIdx.x;
  const std::size_t I = static_cast<std::size_t>(blockIdx.x) *
                            static_cast<std::size_t>(blockDim.x) +
                        static_cast<std::size_t>(LocalId);

  Real LocalK = Real(0);
  Real LocalU = Real(0);
  if (I < Count) {
    const Real Mi = Mass[I];
    const Real Vx = VelX[I];
    const Real Vy = VelY[I];
    const Real Vz = VelZ[I];
    // Kᵢ = ½ mᵢ |𝐯ᵢ|².
    LocalK = Real(0.5) * Mi * (Vx * Vx + Vy * Vy + Vz * Vz);

    const Real Xi = PosX[I];
    const Real Yi = PosY[I];
    const Real Zi = PosZ[I];
    Real PotSum = Real(0);
    for (std::size_t J = 0; J < Count; ++J) {
      if (J == I) {
        continue;
      }
      const Real Dx = PosX[J] - Xi;
      const Real Dy = PosY[J] - Yi;
      const Real Dz = PosZ[J] - Zi;
      const Real DistSq = Dx * Dx + Dy * Dy + Dz * Dz + SofteningSq;
      PotSum += Mass[J] / sqrt(DistSq);
    }
    // Factor ½ avoids double-counting pairs (i, j) and (j, i).
    LocalU = Real(-0.5) * G * Mi * PotSum;
  }

  SharedK[LocalId] = LocalK;
  SharedU[LocalId] = LocalU;
  __syncthreads();

  for (unsigned Stride = blockDim.x / 2; Stride > 0; Stride >>= 1) {
    if (LocalId < Stride) {
      SharedK[LocalId] += SharedK[LocalId + Stride];
      SharedU[LocalId] += SharedU[LocalId + Stride];
    }
    __syncthreads();
  }

  if (LocalId == 0) {
    atomicAdd(OutKinetic, SharedK[0]);
    atomicAdd(OutPotential, SharedU[0]);
  }
}

template <typename Real>
void computeAccelerationsNaive(Particles<Real> &System,
                               const Params<Real> &Config) {
  const std::size_t Count = System.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  const Real SofteningSq = Config.Softening * Config.Softening;

  computeAccelerationsNaiveKernel<Real><<<GridSize, BlockSize>>>(
      System.posX(), System.posY(), System.posZ(), System.mass(), System.accX(),
      System.accY(), System.accZ(), Count, Config.G, SofteningSq);
  PHYS_CUDA_CHECK(cudaGetLastError());
}

template <typename Real>
Energies<Real> computeEnergies(const Particles<Real> &System,
                               const Params<Real> &Config) {
  Real *DeviceSums = nullptr;
  PHYS_CUDA_CHECK(cudaMalloc(&DeviceSums, 2 * sizeof(Real)));
  PHYS_CUDA_CHECK(cudaMemset(DeviceSums, 0, 2 * sizeof(Real)));

  const std::size_t Count = System.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  const Real SofteningSq = Config.Softening * Config.Softening;

  computeEnergiesKernel<Real><<<GridSize, BlockSize>>>(
      System.posX(), System.posY(), System.posZ(), System.velX(), System.velY(),
      System.velZ(), System.mass(), Count, Config.G, SofteningSq, DeviceSums,
      DeviceSums + 1);
  PHYS_CUDA_CHECK(cudaGetLastError());
  PHYS_CUDA_CHECK(cudaDeviceSynchronize());

  Real HostSums[2] = {Real(0), Real(0)};
  PHYS_CUDA_CHECK(cudaMemcpy(HostSums, DeviceSums, 2 * sizeof(Real),
                             cudaMemcpyDeviceToHost));
  PHYS_CUDA_CHECK(cudaFree(DeviceSums));

  Energies<Real> Result;
  Result.Kinetic = HostSums[0];
  Result.Potential = HostSums[1];
  Result.Total = Result.Kinetic + Result.Potential;
  return Result;
}

// Explicit instantiations for FP32 and FP64.
template <typename Real>
__global__ void computeAccelerationsTiledKernel(
    const Real *PosX, const Real *PosY, const Real *PosZ, const Real *Mass,
    Real *AccX, Real *AccY, Real *AccZ, std::size_t Count, Real G,
    Real SofteningSq) {
  // On-chip tile cache shared by all threads in this block.
  __shared__ Real SharedX[BlockSize];
  __shared__ Real SharedY[BlockSize];
  __shared__ Real SharedZ[BlockSize];
  __shared__ Real SharedM[BlockSize];

  const unsigned LocalId = threadIdx.x;
  const std::size_t I =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(LocalId);
  const bool Valid = (I < Count);

  const Real Xi = Valid ? PosX[I] : Real(0);
  const Real Yi = Valid ? PosY[I] : Real(0);
  const Real Zi = Valid ? PosZ[I] : Real(0);

  Real Ax = Real(0);
  Real Ay = Real(0);
  Real Az = Real(0);

  const std::size_t TileCount = (Count + BlockSize - 1) / BlockSize;
  for (std::size_t Tile = 0; Tile < TileCount; ++Tile) {
    const std::size_t LoadIdx = Tile * BlockSize + LocalId;
    if (LoadIdx < Count) {
      SharedX[LocalId] = PosX[LoadIdx];
      SharedY[LocalId] = PosY[LoadIdx];
      SharedZ[LocalId] = PosZ[LoadIdx];
      SharedM[LocalId] = Mass[LoadIdx];
    } else {
      SharedX[LocalId] = Real(0);
      SharedY[LocalId] = Real(0);
      SharedZ[LocalId] = Real(0);
      SharedM[LocalId] = Real(0);
    }
    // Wait until all 256 threads finish loading the tile into SRAM.
    __syncthreads();

    const std::size_t TileStart = Tile * BlockSize;
    for (int K = 0; K < BlockSize; ++K) {
      const std::size_t J = TileStart + static_cast<std::size_t>(K);
      if (J == I || J >= Count) {
        continue;
      }
      const Real Dx = SharedX[K] - Xi;
      const Real Dy = SharedY[K] - Yi;
      const Real Dz = SharedZ[K] - Zi;
      const Real DistSq = Dx * Dx + Dy * Dy + Dz * Dz + SofteningSq;
      const Real InvDist = Real(1) / sqrt(DistSq);
      const Real InvDist3 = InvDist * InvDist * InvDist;
      const Real Scale = G * SharedM[K] * InvDist3;
      Ax += Scale * Dx;
      Ay += Scale * Dy;
      Az += Scale * Dz;
    }
    // Wait until all threads finish reading before the next tile overwrites it.
    __syncthreads();
  }

  if (Valid) {
    AccX[I] = Ax;
    AccY[I] = Ay;
    AccZ[I] = Az;
  }
}

template <typename Real>
void computeAccelerationsTiled(Particles<Real> &System,
                               const Params<Real> &Config) {
  const std::size_t Count = System.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  const Real SofteningSq = Config.Softening * Config.Softening;

  computeAccelerationsTiledKernel<Real><<<GridSize, BlockSize>>>(
      System.posX(), System.posY(), System.posZ(), System.mass(),
      System.accX(), System.accY(), System.accZ(), Count, Config.G,
      SofteningSq);
  PHYS_CUDA_CHECK(cudaGetLastError());
}

template <typename Real>
float timeAccelerationsMs(Particles<Real> &System, const Params<Real> &Config,
                          bool UseTiled) {
  cudaEvent_t Start{};
  cudaEvent_t Stop{};
  PHYS_CUDA_CHECK(cudaEventCreate(&Start));
  PHYS_CUDA_CHECK(cudaEventCreate(&Stop));

  PHYS_CUDA_CHECK(cudaEventRecord(Start));
  if (UseTiled) {
    computeAccelerationsTiled(System, Config);
  } else {
    computeAccelerationsNaive(System, Config);
  }
  PHYS_CUDA_CHECK(cudaEventRecord(Stop));
  PHYS_CUDA_CHECK(cudaEventSynchronize(Stop));

  float ElapsedMs = 0.0f;
  PHYS_CUDA_CHECK(cudaEventElapsedTime(&ElapsedMs, Start, Stop));
  PHYS_CUDA_CHECK(cudaEventDestroy(Start));
  PHYS_CUDA_CHECK(cudaEventDestroy(Stop));
  return ElapsedMs;
}

template <typename Real>
__global__ void verletKickDriftKernel(Real *PosX, Real *PosY, Real *PosZ,
                                      Real *VelX, Real *VelY, Real *VelZ,
                                      const Real *AccX, const Real *AccY,
                                      const Real *AccZ, std::size_t Count,
                                      Real HalfDt, Real Dt) {
  const std::size_t I =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (I >= Count) {
    return;
  }

  // Half-kick: 𝐯(t + ½dt) = 𝐯(t) + ½ 𝐚(t) dt.
  const Real VxHalf = VelX[I] + HalfDt * AccX[I];
  const Real VyHalf = VelY[I] + HalfDt * AccY[I];
  const Real VzHalf = VelZ[I] + HalfDt * AccZ[I];

  VelX[I] = VxHalf;
  VelY[I] = VyHalf;
  VelZ[I] = VzHalf;

  // Drift: 𝐫(t + dt) = 𝐫(t) + 𝐯(t + ½dt) dt.
  PosX[I] += Dt * VxHalf;
  PosY[I] += Dt * VyHalf;
  PosZ[I] += Dt * VzHalf;
}

template <typename Real>
__global__ void verletKickKernel(Real *VelX, Real *VelY, Real *VelZ,
                                 const Real *AccX, const Real *AccY,
                                 const Real *AccZ, std::size_t Count,
                                 Real HalfDt) {
  const std::size_t I =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (I >= Count) {
    return;
  }

  // Second half-kick: 𝐯(t + dt) = 𝐯(t + ½dt) + ½ 𝐚(t + dt) dt.
  VelX[I] += HalfDt * AccX[I];
  VelY[I] += HalfDt * AccY[I];
  VelZ[I] += HalfDt * AccZ[I];
}

template <typename Real>
void stepVelocityVerlet(Particles<Real> &System, const Params<Real> &Config,
                        Real Dt) {
  const std::size_t Count = System.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  const Real HalfDt = Real(0.5) * Dt;

  verletKickDriftKernel<Real><<<GridSize, BlockSize>>>(
      System.posX(), System.posY(), System.posZ(), System.velX(),
      System.velY(), System.velZ(), System.accX(), System.accY(),
      System.accZ(), Count, HalfDt, Dt);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // Recompute accelerations at the new drifted positions 𝐫(t + dt).
  computeAccelerationsTiled(System, Config);

  verletKickKernel<Real><<<GridSize, BlockSize>>>(
      System.velX(), System.velY(), System.velZ(), System.accX(),
      System.accY(), System.accZ(), Count, HalfDt);
  PHYS_CUDA_CHECK(cudaGetLastError());
}

template <typename Real>
__global__ void rk4CopyKernel(const Real *SrcX, const Real *SrcY,
                              const Real *SrcZ, const Real *SrcVx,
                              const Real *SrcVy, const Real *SrcVz, Real *DstX,
                              Real *DstY, Real *DstZ, Real *DstVx, Real *DstVy,
                              Real *DstVz, std::size_t Count) {
  const std::size_t I =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (I >= Count) {
    return;
  }
  DstX[I] = SrcX[I];
  DstY[I] = SrcY[I];
  DstZ[I] = SrcZ[I];
  DstVx[I] = SrcVx[I];
  DstVy[I] = SrcVy[I];
  DstVz[I] = SrcVz[I];
}

// Advances Temp = Base + Scale * (Vel, Acc) and accumulates weighted slopes
// SumK += Weight * (Vel, Acc).
template <typename Real>
__global__ void rk4StageKernel(
    const Real *BaseX, const Real *BaseY, const Real *BaseZ,
    const Real *BaseVx, const Real *BaseVy, const Real *BaseVz,
    const Real *StageVx, const Real *StageVy, const Real *StageVz,
    const Real *StageAx, const Real *StageAy, const Real *StageAz,
    Real *TempX, Real *TempY, Real *TempZ, Real *TempVx, Real *TempVy,
    Real *TempVz, Real *SumRx, Real *SumRy, Real *SumRz, Real *SumVx,
    Real *SumVy, Real *SumVz, std::size_t Count, Real Scale, Real Weight,
    bool ResetSum, bool WriteTemp) {
  const std::size_t I =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (I >= Count) {
    return;
  }

  const Real KrX = StageVx[I];
  const Real KrY = StageVy[I];
  const Real KrZ = StageVz[I];
  const Real KvX = StageAx[I];
  const Real KvY = StageAy[I];
  const Real KvZ = StageAz[I];

  if (ResetSum) {
    SumRx[I] = Weight * KrX;
    SumRy[I] = Weight * KrY;
    SumRz[I] = Weight * KrZ;
    SumVx[I] = Weight * KvX;
    SumVy[I] = Weight * KvY;
    SumVz[I] = Weight * KvZ;
  } else {
    SumRx[I] += Weight * KrX;
    SumRy[I] += Weight * KrY;
    SumRz[I] += Weight * KrZ;
    SumVx[I] += Weight * KvX;
    SumVy[I] += Weight * KvY;
    SumVz[I] += Weight * KvZ;
  }

  if (WriteTemp) {
    TempX[I] = BaseX[I] + Scale * KrX;
    TempY[I] = BaseY[I] + Scale * KrY;
    TempZ[I] = BaseZ[I] + Scale * KrZ;
    TempVx[I] = BaseVx[I] + Scale * KvX;
    TempVy[I] = BaseVy[I] + Scale * KvY;
    TempVz[I] = BaseVz[I] + Scale * KvZ;
  }
}

template <typename Real>
__global__ void rk4FinalizeKernel(
    const Real *BaseX, const Real *BaseY, const Real *BaseZ,
    const Real *BaseVx, const Real *BaseVy, const Real *BaseVz,
    const Real *SumRx, const Real *SumRy, const Real *SumRz,
    const Real *SumVx, const Real *SumVy, const Real *SumVz, Real *OutX,
    Real *OutY, Real *OutZ, Real *OutVx, Real *OutVy, Real *OutVz,
    std::size_t Count, Real DtOver6) {
  const std::size_t I =
      static_cast<std::size_t>(blockIdx.x) *
          static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (I >= Count) {
    return;
  }
  OutX[I] = BaseX[I] + DtOver6 * SumRx[I];
  OutY[I] = BaseY[I] + DtOver6 * SumRy[I];
  OutZ[I] = BaseZ[I] + DtOver6 * SumRz[I];
  OutVx[I] = BaseVx[I] + DtOver6 * SumVx[I];
  OutVy[I] = BaseVy[I] + DtOver6 * SumVy[I];
  OutVz[I] = BaseVz[I] + DtOver6 * SumVz[I];
}

template <typename Real>
void stepRk4(Particles<Real> &System, Rk4Workspace<Real> &Work,
             const Params<Real> &Config, Real Dt) {
  const std::size_t Count = System.count();
  const unsigned GridSize =
      static_cast<unsigned>((Count + BlockSize - 1) / BlockSize);
  const Real HalfDt = Real(0.5) * Dt;
  const Real DtOver6 = Dt / Real(6);

  // Copy masses into Temp so stage gravity evaluations use real masses.
  PHYS_CUDA_CHECK(cudaMemcpy(Work.Temp.mass(), System.mass(),
                             Count * sizeof(Real), cudaMemcpyDeviceToDevice));

  // Save starting state (𝐫₀, 𝐯₀) into Work.Base.
  rk4CopyKernel<Real><<<GridSize, BlockSize>>>(
      System.posX(), System.posY(), System.posZ(), System.velX(),
      System.velY(), System.velZ(), Work.Base.posX(), Work.Base.posY(),
      Work.Base.posZ(), Work.Base.velX(), Work.Base.velY(), Work.Base.velZ(),
      Count);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // k1: slope at (𝐫₀, 𝐯₀), prepare Temp = Base + ½dt·k1.
  computeAccelerationsTiled(System, Config);
  rk4StageKernel<Real><<<GridSize, BlockSize>>>(
      Work.Base.posX(), Work.Base.posY(), Work.Base.posZ(),
      Work.Base.velX(), Work.Base.velY(), Work.Base.velZ(),
      System.velX(), System.velY(), System.velZ(),
      System.accX(), System.accY(), System.accZ(),
      Work.Temp.posX(), Work.Temp.posY(), Work.Temp.posZ(),
      Work.Temp.velX(), Work.Temp.velY(), Work.Temp.velZ(),
      Work.SumK.posX(), Work.SumK.posY(), Work.SumK.posZ(),
      Work.SumK.velX(), Work.SumK.velY(), Work.SumK.velZ(),
      Count, HalfDt, Real(1), true, true);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // k2: slope at Temp, prepare next Temp = Base + ½dt·k2.
  computeAccelerationsTiled(Work.Temp, Config);
  rk4StageKernel<Real><<<GridSize, BlockSize>>>(
      Work.Base.posX(), Work.Base.posY(), Work.Base.posZ(),
      Work.Base.velX(), Work.Base.velY(), Work.Base.velZ(),
      Work.Temp.velX(), Work.Temp.velY(), Work.Temp.velZ(),
      Work.Temp.accX(), Work.Temp.accY(), Work.Temp.accZ(),
      Work.Temp.posX(), Work.Temp.posY(), Work.Temp.posZ(),
      Work.Temp.velX(), Work.Temp.velY(), Work.Temp.velZ(),
      Work.SumK.posX(), Work.SumK.posY(), Work.SumK.posZ(),
      Work.SumK.velX(), Work.SumK.velY(), Work.SumK.velZ(),
      Count, HalfDt, Real(2), false, true);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // k3: slope at Temp, prepare next Temp = Base + dt·k3.
  computeAccelerationsTiled(Work.Temp, Config);
  rk4StageKernel<Real><<<GridSize, BlockSize>>>(
      Work.Base.posX(), Work.Base.posY(), Work.Base.posZ(),
      Work.Base.velX(), Work.Base.velY(), Work.Base.velZ(),
      Work.Temp.velX(), Work.Temp.velY(), Work.Temp.velZ(),
      Work.Temp.accX(), Work.Temp.accY(), Work.Temp.accZ(),
      Work.Temp.posX(), Work.Temp.posY(), Work.Temp.posZ(),
      Work.Temp.velX(), Work.Temp.velY(), Work.Temp.velZ(),
      Work.SumK.posX(), Work.SumK.posY(), Work.SumK.posZ(),
      Work.SumK.velX(), Work.SumK.velY(), Work.SumK.velZ(),
      Count, Dt, Real(2), false, true);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // k4: slope at Temp, accumulate weight 1.
  computeAccelerationsTiled(Work.Temp, Config);
  rk4StageKernel<Real><<<GridSize, BlockSize>>>(
      Work.Base.posX(), Work.Base.posY(), Work.Base.posZ(),
      Work.Base.velX(), Work.Base.velY(), Work.Base.velZ(),
      Work.Temp.velX(), Work.Temp.velY(), Work.Temp.velZ(),
      Work.Temp.accX(), Work.Temp.accY(), Work.Temp.accZ(),
      Work.Temp.posX(), Work.Temp.posY(), Work.Temp.posZ(),
      Work.Temp.velX(), Work.Temp.velY(), Work.Temp.velZ(),
      Work.SumK.posX(), Work.SumK.posY(), Work.SumK.posZ(),
      Work.SumK.velX(), Work.SumK.velY(), Work.SumK.velZ(),
      Count, Real(0), Real(1), false, false);
  PHYS_CUDA_CHECK(cudaGetLastError());

  // Final combine: y(t+dt) = y₀ + (dt/6)(k1 + 2k2 + 2k3 + k4).
  rk4FinalizeKernel<Real><<<GridSize, BlockSize>>>(
      Work.Base.posX(), Work.Base.posY(), Work.Base.posZ(),
      Work.Base.velX(), Work.Base.velY(), Work.Base.velZ(),
      Work.SumK.posX(), Work.SumK.posY(), Work.SumK.posZ(),
      Work.SumK.velX(), Work.SumK.velY(), Work.SumK.velZ(),
      System.posX(), System.posY(), System.posZ(), System.velX(),
      System.velY(), System.velZ(), Count, DtOver6);
  PHYS_CUDA_CHECK(cudaGetLastError());
}

template void computeAccelerationsNaive<float>(Particles<float> &,
                                               const Params<float> &);
template void computeAccelerationsNaive<double>(Particles<double> &,
                                                const Params<double> &);
template void computeAccelerationsTiled<float>(Particles<float> &,
                                               const Params<float> &);
template void computeAccelerationsTiled<double>(Particles<double> &,
                                                const Params<double> &);
template float timeAccelerationsMs<float>(Particles<float> &,
                                          const Params<float> &, bool);
template float timeAccelerationsMs<double>(Particles<double> &,
                                           const Params<double> &, bool);
template Energies<float> computeEnergies<float>(const Particles<float> &,
                                                const Params<float> &);
template Energies<double> computeEnergies<double>(const Particles<double> &,
                                                  const Params<double> &);
template void stepVelocityVerlet<float>(Particles<float> &,
                                        const Params<float> &, float);
template void stepVelocityVerlet<double>(Particles<double> &,
                                         const Params<double> &, double);
template void stepRk4<float>(Particles<float> &, Rk4Workspace<float> &,
                             const Params<float> &, float);
template void stepRk4<double>(Particles<double> &, Rk4Workspace<double> &,
                              const Params<double> &, double);

template <typename Real>
__global__ void computeAccelerationsTiledKernel(const Real) {
  // On-chip tile cache shared by all threads in this block
  __shared__ Real SharedX[BlockSize];
  __shared__ Real SharedY[BlockSize];
  __shared__ Real SharedZ[BlockSize];
  __shared__ Real SharedM[BlockSize];
}

} // namespace phys::nbody
