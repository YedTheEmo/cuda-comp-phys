add_library(PhysNBody STATIC
  Particles.cpp
  NBodyKernels.cu
)

target_include_directories(PhysNBody PUBLIC
  ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(PhysNBody PUBLIC
  PhysSupport
)
