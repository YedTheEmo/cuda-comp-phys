# CUDA Computational Physics

This repository contains independent physics solvers, each providing its own CUDA kernels to solve Computational Physics problems.

## Implemented Solvers

<p align="center">
  <img src="resources/media/lattice_problem.png" 
       alt="2D Ising Model" 
       width="576">
</p>

<p align="center">
  <strong>2D Ising Model (Lattice Monte Carlo)</strong>
</p>

The figure above is a 2-color 192x64 image wherein each 64x64 square from left to right represents a sampled spin state of a simulated 2D square lattice of magnetic spins at sequentially higher temperatures (T = 1.50, 2.27, and 3.50 across T_c ≈ 2.269). The image demonstrates progressively noisier results as more chaos is implied from higher temperatures.

Mathematically, this is solved through the sequential use of the following mathematical formulations:
1. Boltzmann Distribution
2. Metropolis-Hastings
3. Thermodynamic Observables (per-state `E`, `|M|`)
4. Monte Carlo Estimation & Variance (`⟨O⟩`, `SE`, `C_V`, `χ`)

## Build
Requires Windows, CUDA Toolkit 12.x+, MSVC Build Tools 2022, CMake 3.24+, and Ninja. `CMakeLists.txt` currently targets `sm_89` and `scripts/build.ps1` hardcodes the VS 2022 Build Tools `vcvars64.bat` path (correct this as per your machine specifics).

Run the build script `build.ps1` in `scripts/`

Additionally it provides `-Run` and `-Clean` which respectively runs `ising-sim.exe` immediately post-build and deletes pre-existing build artifacts before building.

## Next Problems to Solve

The following is an unordered list of planned solvers to eventually be implemented in this repository.

- Eulerian Fluid Solver (2D/3D Navier–Stokes)
- Quantum Split-Step FFT Simulator
- FDTD Electromagnetic + PIC Simulator
- Symplectic N-Body & MD Engine
- Dense Linear Algebra & Quadrature Lab
- Nonlinear FEM Solver
- Langevin & Fokker–Planck Simulator

## License

This repository is licensed under the [MIT License](LICENSE.md).
