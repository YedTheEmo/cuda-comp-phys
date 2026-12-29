#include "phys/NBody/Particles.h"

#include "phys/Support/Error.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

// N	Count, ParticleCount	Total number of bodies
// 𝐫ᵢ, 𝐯ᵢ, 𝐚ᵢ, mᵢ	DevicePos*, DeviceVel*, DeviceAcc*, DeviceMass	GPU SoA arrays
// ℝ	Real	Floating-point precision type (FP32 or FP64)
namespace phys::nbody {

template <typename Real>
static void allocateArray(Real **Ptr, std::size_t Count) {
  PHYS_CUDA_CHECK(cudaMalloc(Ptr, Count * sizeof(Real)));
}

template <typename Real>
static void freeArray(Real *Ptr) {
  if (Ptr != nullptr) {
    cudaFree(Ptr);
  }
}

template <typename Real>
static void uploadArray(Real *DevicePtr, const std::vector<Real> &HostVec,
                        std::size_t Count) {
  if (HostVec.size() != Count) {
    std::fprintf(stderr, "Host particle array size mismatch\n");
    std::exit(EXIT_FAILURE);
  }
  PHYS_CUDA_CHECK(cudaMemcpy(DevicePtr, HostVec.data(), Count * sizeof(Real),
                             cudaMemcpyHostToDevice));
}

template <typename Real>
static void downloadArray(std::vector<Real> &HostVec, const Real *DevicePtr,
                          std::size_t Count) {
  HostVec.resize(Count);
  PHYS_CUDA_CHECK(cudaMemcpy(HostVec.data(), DevicePtr, Count * sizeof(Real),
                             cudaMemcpyDeviceToHost));
}

template <typename Real>
Particles<Real>::Particles(std::size_t ParticleCount) : Count(ParticleCount) {
  if (Count == 0) {
    std::fprintf(stderr, "Particle count must be > 0\n");
    std::exit(EXIT_FAILURE);
  }
  allocateArray(&DevicePosX, Count);
  allocateArray(&DevicePosY, Count);
  allocateArray(&DevicePosZ, Count);
  allocateArray(&DeviceVelX, Count);
  allocateArray(&DeviceVelY, Count);
  allocateArray(&DeviceVelZ, Count);
  allocateArray(&DeviceAccX, Count);
  allocateArray(&DeviceAccY, Count);
  allocateArray(&DeviceAccZ, Count);
  allocateArray(&DeviceMass, Count);
}

template <typename Real>
Particles<Real>::~Particles() {
  freeArray(DevicePosX);
  freeArray(DevicePosY);
  freeArray(DevicePosZ);
  freeArray(DeviceVelX);
  freeArray(DeviceVelY);
  freeArray(DeviceVelZ);
  freeArray(DeviceAccX);
  freeArray(DeviceAccY);
  freeArray(DeviceAccZ);
  freeArray(DeviceMass);
}

template <typename Real>
void Particles<Real>::copyFromHost(const HostParticles<Real> &Host) {
  uploadArray(DevicePosX, Host.PosX, Count);
  uploadArray(DevicePosY, Host.PosY, Count);
  uploadArray(DevicePosZ, Host.PosZ, Count);
  uploadArray(DeviceVelX, Host.VelX, Count);
  uploadArray(DeviceVelY, Host.VelY, Count);
  uploadArray(DeviceVelZ, Host.VelZ, Count);
  uploadArray(DeviceAccX, Host.AccX, Count);
  uploadArray(DeviceAccY, Host.AccY, Count);
  uploadArray(DeviceAccZ, Host.AccZ, Count);
  uploadArray(DeviceMass, Host.Mass, Count);
}

template <typename Real>
void Particles<Real>::copyToHost(HostParticles<Real> &Host) const {
  downloadArray(Host.PosX, DevicePosX, Count);
  downloadArray(Host.PosY, DevicePosY, Count);
  downloadArray(Host.PosZ, DevicePosZ, Count);
  downloadArray(Host.VelX, DeviceVelX, Count);
  downloadArray(Host.VelY, DeviceVelY, Count);
  downloadArray(Host.VelZ, DeviceVelZ, Count);
  downloadArray(Host.AccX, DeviceAccX, Count);
  downloadArray(Host.AccY, DeviceAccY, Count);
  downloadArray(Host.AccZ, DeviceAccZ, Count);
  downloadArray(Host.Mass, DeviceMass, Count);
}

// Explicit instantiations for FP32 and FP64.
template class Particles<float>;
template class Particles<double>;

} // namespace phys::nbody
