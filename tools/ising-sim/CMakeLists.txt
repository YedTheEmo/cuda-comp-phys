add_executable(ising-sim
  main.cpp
)

target_link_libraries(ising-sim PRIVATE
  PhysIsing
)
