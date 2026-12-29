//===-----------------------------------------------------------------------===
//
// Particles.h - SoA particle buffers owning device memory for N-body systems
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_NBODY_PARTICLES_H
#define PHYS_NBODY_PARTICLES_H

#include <cstddef>
#include <vector>

// N	Count	Total number of bodies
// 𝐫ᵢ (x)	PosX, DevicePosX	Position x-component of body i
// 𝐫ᵢ (y)	PosY, DevicePosY	Position y-component of body i
// 𝐫ᵢ (z)	PosZ, DevicePosZ	Position z-component of body i
// 𝐯ᵢ (x)	VelX, DeviceVelX	Velocity x-component of body i
// 𝐯ᵢ (y)	VelY, DeviceVelY	Velocity y-component of body i
// 𝐯ᵢ (z)	VelZ, DeviceVelZ	Velocity z-component of body i
// 𝐚ᵢ (x)	AccX, DeviceAccX	Acceleration x-component of body i
// 𝐚ᵢ (y)	AccY, DeviceAccY	Acceleration y-component of body i
// 𝐚ᵢ (z)	AccZ, DeviceAccZ	Acceleration z-component of body i
// mᵢ	Mass, DeviceMass	Mass of body i
// ℝ	Real	Floating-point precision type (FP32 or FP64)
namespace phys::nbody {

/// Host-side Structure of Arrays (SoA) mirror of GPU particle state.
template <typename Real>
struct HostParticles {
  std::vector<Real> PosX;
  std::vector<Real> PosY;
  std::vector<Real> PosZ;
  std::vector<Real> VelX;
  std::vector<Real> VelY;
  std::vector<Real> VelZ;
  std::vector<Real> AccX;
  std::vector<Real> AccY;
  std::vector<Real> AccZ;
  std::vector<Real> Mass;

  explicit HostParticles(std::size_t Count = 0)
      : PosX(Count, Real(0)), PosY(Count, Real(0)), PosZ(Count, Real(0)),
        VelX(Count, Real(0)), VelY(Count, Real(0)), VelZ(Count, Real(0)),
        AccX(Count, Real(0)), AccY(Count, Real(0)), AccZ(Count, Real(0)),
        Mass(Count, Real(0)) {}
};

/// Owns SoA particle arrays on the GPU: positions, velocities, accelerations,
/// and masses. Separating components maximizes coalesced warp memory reads.
template <typename Real>
class Particles {
public:
  /// Allocates Count elements for each of the 10 particle arrays in VRAM.
  explicit Particles(std::size_t Count);

  /// Frees all device arrays.
  ~Particles();

  // Non-copyable so two instances cannot double-free GPU memory.
  Particles(const Particles &) = delete;
  Particles &operator=(const Particles &) = delete;

  /// Uploads all arrays from Host into GPU VRAM.
  void copyFromHost(const HostParticles<Real> &Host);

  /// Copies all arrays from GPU VRAM into Host (resizing vectors if needed).
  void copyToHost(HostParticles<Real> &Host) const;

  std::size_t count() const { return Count; }

  Real *posX() { return DevicePosX; }
  Real *posY() { return DevicePosY; }
  Real *posZ() { return DevicePosZ; }
  Real *velX() { return DeviceVelX; }
  Real *velY() { return DeviceVelY; }
  Real *velZ() { return DeviceVelZ; }
  Real *accX() { return DeviceAccX; }
  Real *accY() { return DeviceAccY; }
  Real *accZ() { return DeviceAccZ; }
  Real *mass() { return DeviceMass; }

  const Real *posX() const { return DevicePosX; }
  const Real *posY() const { return DevicePosY; }
  const Real *posZ() const { return DevicePosZ; }
  const Real *velX() const { return DeviceVelX; }
  const Real *velY() const { return DeviceVelY; }
  const Real *velZ() const { return DeviceVelZ; }
  const Real *accX() const { return DeviceAccX; }
  const Real *accY() const { return DeviceAccY; }
  const Real *accZ() const { return DeviceAccZ; }
  const Real *mass() const { return DeviceMass; }

private:
  std::size_t Count = 0;

  Real *DevicePosX = nullptr;
  Real *DevicePosY = nullptr;
  Real *DevicePosZ = nullptr;
  Real *DeviceVelX = nullptr;
  Real *DeviceVelY = nullptr;
  Real *DeviceVelZ = nullptr;
  Real *DeviceAccX = nullptr;
  Real *DeviceAccY = nullptr;
  Real *DeviceAccZ = nullptr;
  Real *DeviceMass = nullptr;
};

} // namespace phys::nbody

#endif
