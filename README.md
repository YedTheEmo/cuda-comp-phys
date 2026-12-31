# CUDA Computational Physics

This repository contains independent physics solvers, each providing its own CUDA kernels to solve Computational Physics problems.

## Implemented Solvers
### Lattice Monte Carlo (2D Ising Model)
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

### Symplectic N-Body
<div align="center">
  <table align="center">
    <tr>
      <td align="center">
        <img src="resources/media/nbody_solar_inner.png"
             alt="Inner Solar System (N-Body)"
             width="288"><br>
        <strong>Inner Solar System (N-Body)</strong>
      </td>
      <td align="center">
        <img src="resources/media/nbody_figure8.png"
             alt="3-Body Chenciner-Montgomery Figure 8 (N-Body)"
             width="288"><br>
        <strong>3-Body Chenciner-Montgomery Figure 8 (N-Body)</strong>
      </td>
    </tr>
  </table>
</div>

Both Figures above are simulated static visualizations of an Inner Solar System and a 3-Body Chenciner-Montgomery figure-eight orbit respectively.

With regards to the Inner Solar System simulation, all 4 planets start lined up along +x (y = 0, z = 0) with tangential velocity equal to `sqrt(G/r)` (purely circular). No real datetime or epoch (e.g., J2000) were used. No astronomical reference frame, literally just a flat x-y plane. It is accurate only as a physical toy model: orbital periods, semi-major axes, and planet-to-Sun mass ratios match reality; but everything else falls short.

With regards to the 3-body figure-eight. It is specifically a rare periodic solution of the 3-body problem, which is the Chenciner-Montgomery figure-eight orbit. An elaborated paper can be read [here](https://perso.imcce.fr/alain-chenciner/huit.pdf).

As of current, this engine cannot be used to model Molecular Dynamics because of its reliance on Newtonian Gravity amongst others implied by the aforementioned. However, architecturally, it can be built upon, it just needs an additional force kernel to accommodate short-range potentials.

Mathematically, this is solved through the use of the following mathematical formulations:
1. Newton's Second Law & Newtonian Gravitation (softened pairwise acceleration `𝐚ᵢ`)
2. Conservative Force, Energy & Hamiltonian (`K`, `U`, `H = K + U`)
3. Velocity Verlet (symplectic kick–drift–kick) & Fourth-Order Runge–Kutta (RK4)
4. Absolute/Relative Error & Floating-Point Error Analysis (`FP32` vs. `FP64`)

### Quantum Split-Step FFT Simulator 
<div align="center">
  <table align="center">
    <tr>
      <td align="center">
        <img src="resources/media/quantum_free.png"
             alt="Free quantum wavepacket propagation"
             width="288"><br>
        <strong>Free Wavepacket Propagation</strong>
      </td>
      <td align="center">
        <img src="resources/media/quantum_tunneling.png"
             alt="Quantum reflection and transmission through a potential barrier"
             width="288"><br>
        <strong>Quantum Tunneling</strong>
      </td>
    </tr>
  </table>
</div>

Both figures above are static visualizations of simulated free wavepacket propagation and quantum tunneling, respectively.

The figures are space-time heatmaps representing the probability density of a quantum state over a spatial domain ranging from -20 to +20 along the x-axis, and time along the y-axis from top to bottom. The color mapping is as follows:

1. Black: Zero or negligible probability density
2. Dark Blue: Low probability density
3. Cyan: High probability density
4. White: Maximum probability density
5. Gray: Barrier overlay (not a probability density)

Both simulations use a Gaussian wavepacket as the initial quantum state centered at centered at (8, 0), and are advanced through time using Strang Splitting solved through sequential domain transforms from space to fourier via Fast Fourier and Inverse Fast Fourier Transforms. 

Mathematically, this is solved through the use of the following mathematical formulations:

1. Gaussian Wavepacket & Complex Probability Amplitude (`ψ`)
2. Time-Dependent Schrödinger Equation & Quantum Time-Evolution Operator (`Ĥ = T̂ + V̂`)
3. Discrete Fourier Transform & Inverse Discrete Fourier Transform (FFT & IFFT)
4. Strang Splitting (half-step potential, full-step kinetic, half-step potential)
5. Born Rule & Wavefunction Normalization (`|ψ|²`)
6. Quantum Expectation Value & Variance (`⟨x⟩`, `⟨p⟩`, `σₓ`, `σₖ`, `⟨T⟩`, `⟨V⟩`)

## Build
Requires Windows, CUDA Toolkit 12.x+, MSVC Build Tools 2022, CMake 3.24+, and Ninja. `CMakeLists.txt` currently targets `sm_89` and `scripts/build.ps1` hardcodes the VS 2022 Build Tools `vcvars64.bat` path (correct this as per your machine specifics).

Run the build script `build.ps1` in `scripts/`

Additionally it provides `-Run` and `-Clean` which respectively runs `ising-sim.exe` (by default) immediately post-build and deletes pre-existing build artifacts before building.

`-Target` allows switching the target tooling to execute. The following is also supported: `nbody-sim` and `quantum-sim`

## Next Problems to Solve

The following is an unordered list of planned solvers to eventually be implemented in this repository.

- Eulerian Fluid Solver (2D/3D Navier–Stokes)
- FDTD Electromagnetic + PIC Simulator
- Symplectic MD Engine (An extension of the existing N-Body Engine)
- Dense Linear Algebra & Quadrature Lab
- Nonlinear FEM Solver
- Langevin & Fokker–Planck Simulator

## License

This repository is licensed under the [MIT License](LICENSE.md).
