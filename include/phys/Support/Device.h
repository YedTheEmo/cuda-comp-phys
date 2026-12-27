//===-----------------------------------------------------------------------===
//
// Device.h Abstraction layer above CUDA device model
//
//===-----------------------------------------------------------------------===
#ifndef PHYS_SUPPORT_DEVICE_H
#define PHYS_SUPPORT_DEVICE_H

#include <cstddef>
#include <string>

namespace phys::support {

/// Plain C++ snapshot of GPU properties. Keeps <cuda_runtime.h> out of callers.
struct DeviceInfo {
  // Owned string avoids fixed-size char buffer limits or dangling pointers.
  std::string Name;
  // Compute capability major.minor (e.g., 8.9 for sm_89 / RTX 4070).
  int Major = 0;
  int Minor = 0;
  // Number of Streaming Multiprocessors; guides grid sizing later.
  int MultiProcessorCount = 0;
  // Total VRAM in bytes; used to verify lattice and buffer allocations fit.
  std::size_t TotalGlobalMemBytes = 0;
};

/// Queries hardware properties for the CUDA device at DeviceIndex.
DeviceInfo queryDevice(int DeviceIndex = 0);

/// Prints a one-line summary of DeviceInfo to stdout.
void printDeviceInfo(const DeviceInfo &Info);

} // namespace phys::support

#endif
