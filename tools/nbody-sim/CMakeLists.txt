add_executable(nbody-sim
  main.cpp
)

target_link_libraries(nbody-sim PRIVATE
  PhysNBody
)
