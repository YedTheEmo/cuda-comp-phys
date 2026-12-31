add_executable(quantum-sim
  main.cpp
)

target_link_libraries(quantum-sim PRIVATE
  PhysQuantum
)
