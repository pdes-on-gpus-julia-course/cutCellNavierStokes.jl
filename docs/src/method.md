# Method

This page describes what the solver computes and how. The scheme follows the project description in [task.pdf](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/task.pdf).

## Equations

The solver computes the velocity ``\boldsymbol V = (V_x, V_y)`` and the pressure ``P`` of an incompressible fluid with unit density and kinematic viscosity ``\eta``:

```math
\frac{\partial \boldsymbol V}{\partial t} + (\boldsymbol V \cdot \nabla)\boldsymbol V = -\nabla P + \eta \nabla^2 \boldsymbol V,
\qquad
\nabla \cdot \boldsymbol V = 0.
```

The first equation is conservation of momentum, the second conservation of mass. There is no body force. The flow is driven by the pressure difference ``P_\text{in} - P_\text{out} = f\,l_x`` between the two ends of the channel.

## Boundary and initial conditions

| Where | Condition |
| :--- | :--- |
| Walls, ``y = \pm l_y/2`` | No slip: ``V_x = V_y = 0`` |
| Inlet, ``x = -l_x/2`` | ``P = P_\text{in}``, zero normal gradient of the velocity |
| Outlet, ``x = l_x/2`` | ``P = P_\text{out}``, zero normal gradient of the velocity |
| Body | No flow through the surface, zero velocity inside |

The fluid starts at rest. The pressure starts as the straight line from ``P_\text{in}`` to ``P_\text{out}``, which is only the first guess for the pressure solve.

## Grid

The grid is a regular staggered one. The pressure lives in the cell centres, ``V_x`` on the vertical cell faces and ``V_y`` on the horizontal ones. This way each velocity component sits exactly where it carries fluid from one cell to the next, and the mass balance of a cell uses the four velocities on its faces without any interpolation.

## One time step

Each time step follows Chorin's projection method (Chorin, 1968). The velocity is first advanced without the pressure, in two stages, and then corrected:

```math
\begin{aligned}
\boldsymbol V^{*} &= \boldsymbol V^{n} + \Delta t\, \eta \nabla^2 \boldsymbol V^{n} && \text{(diffusion)} \\
\boldsymbol V^{**} &= \boldsymbol V^{*} - \Delta t\, (\boldsymbol V^{*} \cdot \nabla) \boldsymbol V^{*} && \text{(advection)} \\
\boldsymbol V^{n+1} &= \boldsymbol V^{**} - \Delta t\, \nabla P^{n+1} && \text{(projection)}
\end{aligned}
```

Diffusion is an explicit Euler step with the usual five-point Laplacian. Advection uses first-order upwind differences: the derivative is taken on the side the flow comes from.

The intermediate velocity ``\boldsymbol V^{**}`` does not conserve mass. The projection fixes this by choosing the pressure such that ``\nabla \cdot \boldsymbol V^{n+1} = 0``. Inserting the third line into this condition gives a Poisson equation for the pressure,

```math
\Delta t\, \nabla^2 P^{n+1} = \nabla \cdot \boldsymbol V^{**}.
```

Solving it is by far the most expensive part of a time step.

### Time step size

Diffusion and advection are explicit, so the time step is limited. The solver recomputes it in every step as the smallest of three limits, with ``h = \min(\Delta x, \Delta y)``:

```math
\Delta t = \min\left(
\frac{1}{2.1}\min\left(\frac{\Delta x}{\max |V_x|}, \frac{\Delta y}{\max |V_y|}\right),\;
\frac{h^2}{4.1\,\eta},\;
\frac{1}{2.1}\sqrt{\frac{h}{f}}
\right).
```

The first is the advection limit, the second the diffusion limit. The first is no use while the fluid is at rest, so the third covers the start: it keeps fluid that is pushed from rest by the gradient ``f`` from moving more than a fraction of a cell in one step.

## Bodies: cut cells

A body does not change the grid. Instead, every cell face stores the fraction ``\omega \in [0, 1]`` of its length that lies in the fluid: 1 for a face in the open channel, 0 for a face inside the body, and something in between where the surface cuts through.

The fraction is found from the potential alone. The solver samples the potential at nine points along the face and, where the sign changes between two neighbours, locates the crossing by bisection.

Following Batty, Bertails and Bridson (2007), the projection then conserves mass for the *flux* through the open part of each face,

```math
\boldsymbol q = \omega\,(\boldsymbol V^{**} - \Delta t\, \nabla P), \qquad \nabla \cdot \boldsymbol q = 0,
```

which changes the pressure equation to

```math
\Delta t\, \nabla \cdot (\omega \nabla P) = \nabla \cdot (\omega \boldsymbol V^{**}).
```

The solid part of a face carries no flux, so nothing flows through the surface, wherever it cuts the cells. Cells that are completely covered drop out of the system. After the projection, velocities on fully covered faces are set to zero.

The channel walls are handled the same way: the horizontal faces on the walls have ``\omega_y = 0``.

!!! note "Accuracy at the surface"
    The weighting enforces that no fluid enters the body. The no-slip condition is only represented by the zero velocities on fully covered faces, which follow the surface in steps. Close to a body the solution is therefore less accurate than in the open channel.

## Pressure solver

The pressure equation is solved with an accelerated pseudo-transient iteration (Räss et al., 2022). It needs only stencil operations and a few global sums, which is what makes it run well on a GPU. Each iteration computes how much mass every cell gains or loses with the current pressure, the residual

```math
R = -\nabla \cdot \boldsymbol q,
```

and then updates the pressure:

```math
\begin{aligned}
D &\leftarrow \beta\, D + \frac{M R}{\Delta t}, \\
P &\leftarrow P + \alpha\, D .
\end{aligned}
```

``D`` is the search direction. Keeping a share ``\beta`` of the previous direction works like momentum: a correction travels across the grid in the order of ``n_x`` iterations, where a plain relaxation would need the order of ``n_x^2`` to diffuse it across. ``M`` is a diagonal preconditioner, the inverse of the diagonal of the weighted Poisson operator, and zero in cells that are completely covered.

The parameters adapt during the solve. Every `ndrel` iterations the solver takes the change ``\Delta Z`` of the preconditioned residual ``Z = M R / \Delta t`` over one iteration and sets

```math
\gamma = \frac{|D \cdot \Delta Z|}{D \cdot D}, \qquad \beta = \left(1 - \sqrt{\gamma}\right)^2, \qquad \alpha = 0.99\,(1 + \beta).
```

The value of ``\beta`` is carried over to the next time step.

In the first iteration and then every `nchck` iterations the solver checks whether the largest residual has fallen below `eps_tol` and stops if so.

## Parallel layout

The velocity and pressure arrays have one layer of ghost values around the cells of their block. On the sides of the channel the ghost values hold the boundary conditions. Between two MPI processes they hold copies of the neighbour's values. ImplicitGlobalGrid refreshes them before the diffusion and the advection stage for the velocities, and after every pressure update for the pressure.

The cells of two neighbouring blocks do not overlap. A face on the boundary between two blocks belongs to both, and both compute it from the same values, so they agree.

The global quantities, namely the largest velocity for the time step, the largest residual for the convergence check and the dot products for ``\beta``, are reduced over all processes. All processes therefore take the same time step and stop the pressure solve at the same iteration.

## 3D

The 3D solver uses the same scheme in a duct. The grid is staggered in the same way, with ``V_z`` on the faces normal to z, and the stencils have seven points instead of five. The walls in y and z are no-slip walls; the inlet and the outlet are handled as in 2D. The face fractions ``\omega`` are now fractions of face *areas*. A face is cut into eight strips, the fluid fraction of the line through each strip is found as in 2D, and the strips are averaged. The pressure solver, the time step and the parallel layout carry over unchanged, with a third process dimension.

## References

- A. J. Chorin (1968). Numerical solution of the Navier-Stokes equations. *Mathematics of Computation* 22, 745–762. [doi:10.1090/S0025-5718-1968-0242392-2](https://doi.org/10.1090/S0025-5718-1968-0242392-2)
- C. Batty, F. Bertails, R. Bridson (2007). A fast variational framework for accurate solid-fluid coupling. *ACM Transactions on Graphics* 26(3), 100. [doi:10.1145/1276377.1276502](https://doi.org/10.1145/1276377.1276502)
- L. Räss, I. Utkin, T. Duretz, S. Omlin, Y. Y. Podladchikov (2022). Assessing the robustness and scalability of the accelerated pseudo-transient method. *Geoscientific Model Development* 15, 5757–5786. [doi:10.5194/gmd-15-5757-2022](https://doi.org/10.5194/gmd-15-5757-2022)

[References](@ref references) lists all sources of the package, including the libraries it is built on.
