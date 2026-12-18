# [References](@id references)

The work the solver builds on, and what each source is used for. The scheme and test cases follow the course's project description.

## [Numerical method](@id references-method)

**Time stepping.** Chorin's projection method ([One time step](@ref)).

- A. J. Chorin (1968). Numerical solution of the Navier-Stokes equations. *Mathematics of Computation* 22, 745–762. [doi:10.1090/S0025-5718-1968-0242392-2](https://doi.org/10.1090/S0025-5718-1968-0242392-2)

**Cut cells.** The variational approach, weighting the pressure equation by the open face fractions ([Bodies: cut cells](@ref)).

- C. Batty, F. Bertails, R. Bridson (2007). A fast variational framework for accurate solid-fluid coupling. *ACM Transactions on Graphics* 26(3), 100. [doi:10.1145/1276377.1276502](https://doi.org/10.1145/1276377.1276502)

**Pressure solver.** The accelerated pseudo-transient method ([Pressure solver](@ref)), and the effective memory throughput ``T_\mathrm{eff}`` reported in [Performance](@ref).

- L. Räss, I. Utkin, T. Duretz, S. Omlin, Y. Y. Podladchikov (2022). Assessing the robustness and scalability of the accelerated pseudo-transient method. *Geoscientific Model Development* 15, 5757–5786. [doi:10.5194/gmd-15-5757-2022](https://doi.org/10.5194/gmd-15-5757-2022)

## [Onset of vortex shedding](@id references-shedding)

The open-flow threshold ``Re_c \approx 49``, compared in [Onset of vortex shedding](@ref).

- C. H. K. Williamson (1996). Vortex dynamics in the cylinder wake. *Annual Review of Fluid Mechanics* 28, 477–539. [doi:10.1146/annurev.fl.28.010196.002401](https://doi.org/10.1146/annurev.fl.28.010196.002401)

## [Flow checks](@id references-flow-checks)

Used in [Flow checks](@ref).

- P. W. Bearman, M. M. Zdravkovich (1978). Flow around a circular cylinder near a plane boundary. *Journal of Fluid Mechanics* 89, 33–47. [doi:10.1017/S002211207800244X](https://doi.org/10.1017/S002211207800244X). Shedding stops near a wall.
- M. M. Zdravkovich (1987). The effects of interference between circular cylinders in cross flow. *Journal of Fluids and Structures* 1, 239–261. [doi:10.1016/S0889-9746(87)90355-0](https://doi.org/10.1016/S0889-9746(87)90355-0). Regimes of two cylinders in tandem, side by side and staggered.
- D. Sumner (2010). Two circular cylinders in cross-flow: A review. *Journal of Fluids and Structures* 26, 849–899. [doi:10.1016/j.jfluidstructs.2010.07.001](https://doi.org/10.1016/j.jfluidstructs.2010.07.001). Review, including low Reynolds numbers.
- R. M. Fearn, T. Mullin, K. A. Cliffe (1990). Nonlinear flow phenomena in a symmetric sudden expansion. *Journal of Fluid Mechanics* 211, 595–608. [doi:10.1017/S0022112090001707](https://doi.org/10.1017/S0022112090001707). Symmetry breaking of the jet.
- S. Whitaker (1996). The Forchheimer equation: A theoretical development. *Transport in Porous Media* 25, 27–61. [doi:10.1007/BF00141261](https://doi.org/10.1007/BF00141261). Darcy's law and its inertial correction.

## [Body shapes](@id references-shapes)

[`gear`](@ref), [`monster`](@ref) and [`tie_fighter`](@ref) are Julia ports of Shadertoy signed distance functions, from the GLSL versions in the SDF explorer dataset:

- T. Takikawa, A. Glassner, M. McGuire (2022). A dataset and explorer for 3D signed distance functions. *Journal of Computer Graphics Techniques* 11(2), 1–29. [jcgt.org/published/0011/02/01](https://jcgt.org/published/0011/02/01/). Dataset and explorer: [tovacinni.github.io/sdf-explorer](https://tovacinni.github.io/sdf-explorer/)

The shaders are released under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/); the dataset versions contain changes by NVIDIA under the same license.

- P. Malin (2013). Shader of a gear. Shadertoy, [shadertoy.com/view/Msl3Rn](https://www.shadertoy.com/view/Msl3Rn). Ported in [`gear`](@ref).
- I. Quilez (2013). Shader of Mike from *Monsters, Inc.* (Pixar). Shadertoy, [shadertoy.com/view/MsXGWr](https://www.shadertoy.com/view/MsXGWr). Ported in [`monster`](@ref).
- Nimitz (2015). *Fancy ties*, shader of a TIE fighter. Shadertoy, [shadertoy.com/view/ltfGDs](https://www.shadertoy.com/view/ltfGDs). Ported in [`tie_fighter`](@ref).

## [Software](@id references-software)

ParallelStencil.jl for the CPU and GPU kernels, ImplicitGlobalGrid.jl for the MPI decomposition ([Backends and MPI](@ref)).

- S. Omlin, L. Räss (2024). High-performance xPU stencil computations in Julia. *Proceedings of the JuliaCon Conferences* 6(64), 138. [doi:10.21105/jcon.00138](https://doi.org/10.21105/jcon.00138)
- S. Omlin, L. Räss, I. Utkin (2024). Distributed parallelization of xPU stencil computations in Julia. *Proceedings of the JuliaCon Conferences* 6(65), 137. [doi:10.21105/jcon.00137](https://doi.org/10.21105/jcon.00137)
