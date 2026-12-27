add_library(PhysIsing STATIC
  Lattice.cpp
  IsingKernels.cu
)

target_include_directories(PhysIsing PUBLIC
  ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(PhysIsing PUBLIC
  PhysSupport
  CUDA::curand
)
