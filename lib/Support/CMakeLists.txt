add_library(PhysSupport STATIC
  Device.cpp
)

target_include_directories(PhysSupport PUBLIC
  ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(PhysSupport PUBLIC
  CUDA::cudart
)
