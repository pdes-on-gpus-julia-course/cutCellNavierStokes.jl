# Method

The scheme follows the course's project description.

## Equations

The solver computes the velocity ``\boldsymbol V = (V_x, V_y)`` and the pressure ``P`` of an incompressible fluid with unit density and kinematic viscosity ``\eta``:

```math
\frac{\partial \boldsymbol V}{\partial t} + (\boldsymbol V \cdot \nabla)\boldsymbol V = -\nabla P + \eta \nabla^2 \boldsymbol V,
\qquad
\nabla \cdot \boldsymbol V = 0.
```

There is no body force; the flow is driven by the pressure difference ``P_\text{in} - P_\text{out} = f\,l_x`` between the ends of the channel.

## Boundary and initial conditions

| Where | Condition |
| :--- | :--- |
| Walls, ``y = \pm l_y/2`` | No slip: ``V_x = V_y = 0`` |
| Inlet, ``x = -l_x/2`` | ``P = P_\text{in}``, zero normal gradient of the velocity |
| Outlet, ``x = l_x/2`` | ``P = P_\text{out}``, zero normal gradient of the velocity |
| Body | No flow through the surface, zero velocity inside |

The fluid starts at rest; the initial pressure, a linear profile from ``P_\text{in}`` to ``P_\text{out}``, is only the first guess for the pressure solve.

## Grid

The grid is regular and staggered: pressure in the cell centres, ``V_x`` on the vertical faces and ``V_y`` on the horizontal ones. The mass balance of a cell then uses the velocities on its four faces without interpolation.

## One time step

Each time step follows Chorin's projection method (Chorin, 1968): the velocity is advanced without the pressure in two stages, then corrected:

```math
\begin{aligned}
\boldsymbol V^{*} &= \boldsymbol V^{n} + \Delta t\, \eta \nabla^2 \boldsymbol V^{n} && \text{(diffusion)} \\
\boldsymbol V^{**} &= \boldsymbol V^{*} - \Delta t\, (\boldsymbol V^{*} \cdot \nabla) \boldsymbol V^{*} && \text{(advection)} \\
\boldsymbol V^{n+1} &= \boldsymbol V^{**} - \Delta t\, \nabla P^{n+1} && \text{(projection)}
\end{aligned}
```

Diffusion is an explicit Euler step with the five-point Laplacian; advection uses first-order upwind differences. The projection chooses the pressure such that ``\nabla \cdot \boldsymbol V^{n+1} = 0``, which gives a Poisson equation,

```math
\Delta t\, \nabla^2 P^{n+1} = \nabla \cdot \boldsymbol V^{**}.
```

This is by far the most expensive part of a step.

### Time step size

Since diffusion and advection are explicit, every step takes the smallest of three limits, with ``h = \min(\Delta x, \Delta y)``:

```math
\Delta t = \min\left(
\frac{1}{2.1}\min\left(\frac{\Delta x}{\max |V_x|}, \frac{\Delta y}{\max |V_y|}\right),\;
\frac{h^2}{4.1\,\eta},\;
\frac{1}{2.1}\sqrt{\frac{h}{f}}
\right).
```

These are the advection limit, the diffusion limit, and a start-up limit that keeps fluid accelerated from rest by ``f`` from moving more than a fraction of a cell per step.

## Bodies: cut cells

A body does not change the grid. Every cell face stores the fraction ``\omega \in [0, 1]`` of its length in the fluid. It is found by sampling the potential at nine points along the face and locating each sign change by bisection.

Following Batty, Bertails and Bridson (2007), the projection then conserves mass for the *flux* through the open part of each face,

```math
\boldsymbol q = \omega\,(\boldsymbol V^{**} - \Delta t\, \nabla P), \qquad \nabla \cdot \boldsymbol q = 0,
```

which changes the pressure equation to

```math
\Delta t\, \nabla \cdot (\omega \nabla P) = \nabla \cdot (\omega \boldsymbol V^{**}).
```

The solid part of a face carries no flux, so nothing flows through the surface. Fully covered cells drop out of the system, and velocities on fully covered faces are set to zero after the projection. The channel walls are handled the same way, with ``\omega_y = 0``.

!!! note "Accuracy at the surface"
    The weighting stops fluid entering the body, but no-slip is only represented by the zero velocities on fully covered faces, which follow the surface in steps. The solution is therefore less accurate near a body.

## Pressure solver

The pressure equation is solved with an accelerated pseudo-transient iteration (Räss et al., 2022), which needs only stencils and a few global sums and so suits a GPU. Each iteration computes the residual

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

``D`` is the search direction. Keeping a share ``\beta`` of it works like momentum: a correction crosses the grid in about ``n_x`` iterations instead of ``n_x^2`` for plain relaxation. ``M`` is the inverse diagonal of the weighted Poisson operator, zero in fully covered cells.

The parameters adapt during the solve. Every `ndrel` iterations the solver takes the change ``\Delta Z`` of the preconditioned residual ``Z = M R / \Delta t`` over one iteration and sets

```math
\gamma = \frac{|D \cdot \Delta Z|}{D \cdot D}, \qquad \beta = \left(1 - \sqrt{\gamma}\right)^2, \qquad \alpha = 0.99\,(1 + \beta).
```

``\beta`` is carried over to the next time step. In the first iteration and then every `nchck` iterations the solver stops if the largest residual is below `eps_tol`.

## Parallel layout

Each block's arrays have one layer of ghost values, holding the boundary conditions at the channel sides and copies of the neighbour's values between processes. ImplicitGlobalGrid refreshes the velocities before diffusion and advection, and the pressure after every pressure update. Neighbouring blocks share no cells; a face on their boundary belongs to both and is computed identically.

The largest velocity, the largest residual and the dot products for ``\beta`` are reduced over all processes, so all take the same time step and stop the pressure solve together.

## 3D

The 3D solver uses the same scheme in a duct, with ``V_z`` on the faces normal to z, seven-point stencils and no-slip walls in y and z. The face fractions ``\omega`` are fractions of *area*: a face is cut into eight strips, the fraction of the line through each is found as in 2D, and the strips are averaged. Everything else carries over, with a third process dimension.

## References

- A. J. Chorin (1968). Numerical solution of the Navier-Stokes equations. *Mathematics of Computation* 22, 745–762. [doi:10.1090/S0025-5718-1968-0242392-2](https://doi.org/10.1090/S0025-5718-1968-0242392-2)
- C. Batty, F. Bertails, R. Bridson (2007). A fast variational framework for accurate solid-fluid coupling. *ACM Transactions on Graphics* 26(3), 100. [doi:10.1145/1276377.1276502](https://doi.org/10.1145/1276377.1276502)
- L. Räss, I. Utkin, T. Duretz, S. Omlin, Y. Y. Podladchikov (2022). Assessing the robustness and scalability of the accelerated pseudo-transient method. *Geoscientific Model Development* 15, 5757–5786. [doi:10.5194/gmd-15-5757-2022](https://doi.org/10.5194/gmd-15-5757-2022)

[References](@ref references) lists all sources.
