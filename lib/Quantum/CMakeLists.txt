add_library(PhysQuantum STATIC
  Wavefunction.cpp
  QuantumKernels.cu
)

target_include_directories(PhysQuantum PUBLIC
  ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(PhysQuantum PUBLIC
  PhysSupport
  CUDA::cufft
)
