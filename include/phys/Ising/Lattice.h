//===-----------------------------------------------------------------------===
//
// Lattice.h - 2D Ising spin lattice owning device memory
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_ISING_LATTICE_H
#define PHYS_ISING_LATTICE_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace phys::ising {

/// Owns a flat row-major 2D Ising microstate 𝐬 = (s₁, s₂, …, sₙ) on the GPU.
/// Each lattice site holds one spin sᵢ ∈ {-1, +1} stored as int8_t (1 byte).
/// Total site count is N = Width · Height, giving 2^(N) possible microstates.
class Lattice {
public:
  /// Allocates N = Width · Height spin bytes in device memory (VRAM).
  Lattice(int Width, int Height);

  /// Frees the device spin buffer.
  ~Lattice();

  // Disable copying so two Lattice instances cannot double-free DeviceSpins.
  Lattice(const Lattice &) = delete;
  Lattice &operator=(const Lattice &) = delete;

  /// Uploads a host spin array into device memory.
  void copyFromHost(const std::vector<std::int8_t> &HostSpins);

  /// Copies the device spin array back to HostSpins (resizing if needed).
  void copyToHost(std::vector<std::int8_t> &HostSpins) const;

  int width() const { return Width; }
  int height() const { return Height; }
  std::size_t siteCount() const { return SiteCount; }
  std::int8_t *deviceData() { return DeviceSpins; }
  const std::int8_t *deviceData() const { return DeviceSpins; }

private:
  int Width = 0;
  int Height = 0;
  // N = Width · Height.
  std::size_t SiteCount = 0;
  // Raw pointer to GPU VRAM; never dereference this on the CPU.
  // 2D site (x, y) maps to flat index: i = y · Width + x.
  std::int8_t *DeviceSpins = nullptr;
};

} // namespace phys::ising

#endif
