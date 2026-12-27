#include "phys/Support/Device.h"

#include "phys/Support/Error.h"

#include <cuda_runtime.h>

#include <cstdio>

namespace phys::support {

DeviceInfo queryDevice(int DeviceIndex) {
  // Zero-initialize before CUDA fills the struct.
  cudaDeviceProp Properties{};
  // Wrap the runtime call so invalid indices or missing drivers fail loudly.
  PHYS_CUDA_CHECK(cudaGetDeviceProperties(&Properties, DeviceIndex));

  DeviceInfo Info;
  Info.Name = Properties.name;
  Info.Major = Properties.major;
  Info.Minor = Properties.minor;
  Info.MultiProcessorCount = Properties.multiProcessorCount;
  Info.TotalGlobalMemBytes = Properties.totalGlobalMem;
  return Info;
}

void printDeviceInfo(const DeviceInfo &Info) {
  // Convert bytes to GiB (base-2: 1024^3) for readable VRAM output.
  const double TotalGlobalMemGiB =
      static_cast<double>(Info.TotalGlobalMemBytes) /
      (1024.0 * 1024.0 * 1024.0);
  std::printf("Device: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
              Info.Name.c_str(), Info.Major, Info.Minor,
              Info.MultiProcessorCount, TotalGlobalMemGiB);
}

} // namespace phys::support
