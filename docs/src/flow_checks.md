# Flow checks

Besides the onset of shedding, we compared the solver with four well-known flow effects, each time varying one parameter.

| Check | Varied | Expected | Found |
| :--- | :--- | :--- | :--- |
| [Cylinder near a wall](@ref checks-wall) | gap to the wall | shedding stops below a gap of about 0.3 ``D`` | stops at 0.25 ``D``, weaker at 0.75 ``D`` |
| [Two cylinders in tandem](@ref checks-tandem) | distance between them | the front cylinder sheds only above about 3.5 ``D`` | not at 2 ``D``, at 5 ``D`` |
| [Jet behind a nozzle](@ref checks-jet) | Reynolds number | the jet leaves the axis above a critical ``Re`` | between ``Re = 32`` and 41 |
| [Porous medium](@ref checks-porous) | pressure gradient | Darcy's law, then a correction linear in ``Re`` | both |

All runs use the default channel (20 × 10, 256 × 128 cells), start from rest and run until the flow rate ``Q`` changes by less than 1 % over the last quarter. The cylinder runs use the settings of [Onset of vortex shedding](@ref) (``\eta = 0.01``, ``f = 0.015``, 60000 time steps).

```
julia --project=. scripts/flow_checks_2d.jl all     # or the names of some cases
julia --project=. scripts/plot_flow_checks.jl
```

The first script writes the flow rate and probe velocities to `docs/flow_checks` and a still of the last step to `results/`; the second draws the figure below. On one laptop thread (Apple M1 Pro) a run takes 6 minutes to 7 hours, the slowest being the high-viscosity jet runs, where viscosity limits the time step.

![Probe signals near a wall and behind two cylinders, asymmetry of the jet and resistance of the porous medium](assets/results/flow_checks.png)

## [Cylinder near a wall](@id checks-wall)

The default cylinder (``D = 2``) is moved towards the lower wall, leaving a gap of 0.75 ``D`` or 0.25 ``D``. A probe three diameters behind it records ``V_y``.

| Gap 0.75 ``D`` | Gap 0.25 ``D`` |
| :---: | :---: |
| ![](assets/results/flow_check_wall_gap_0.75D.png) | ![](assets/results/flow_check_wall_gap_0.25D.png) |

The probe amplitude (top left in the figure) is 0.65 mid-channel (the gallery [Cylinder](@ref gallery-cylinder)), 0.19 at a gap of 0.75 ``D`` and zero at 0.25 ``D``. The wall's opposite-sign vorticity damps the lower shear layer, so the layers can no longer roll up into alternating vortices. Bearman and Zdravkovich (1978) found shedding stops below a gap of about 0.3 ``D``, at much higher Reynolds numbers.

## [Two cylinders in tandem](@id checks-tandem)

Two cylinders of diameter ``D = 1.4`` sit behind each other on the axis, 2 ``D`` or 5 ``D`` apart (``Re \approx 200``). Probes three diameters behind each cylinder record ``V_y``.

| 2 ``D`` apart | 5 ``D`` apart |
| :---: | :---: |
| ![](assets/results/flow_check_tandem_2D.png) | ![](assets/results/flow_check_tandem_5D.png) |

At 2 ``D`` the front cylinder's shear layers pass the rear one without rolling up in between, and one weak street (amplitude 0.19) forms behind the pair. At 5 ``D`` the front cylinder sheds its own street (0.53), which hits the rear cylinder, shedding even more strongly (0.77). Zdravkovich (1987) and Sumner (2010) put the transition at about 3.5 to 4 ``D``.

## [Jet behind a nozzle](@id checks-jet)

The gallery [Nozzle](@ref gallery-nozzle), two blocks leaving an opening of ``b = 3``, is run at ``f = 1`` and ten viscosities. The jet Reynolds number is ``Re = U_j b / \eta = Q / \eta`` with ``U_j = Q / b``. The asymmetry is the difference of the streamwise velocities at ``(0, 2.5)`` and ``(0, -2.5)``, divided by ``U_j``.

| ``Re = 32``: steady, symmetric | ``Re = 41``: steady, bent | ``Re = 165`` |
| :---: | :---: | :---: |
| ![](assets/results/flow_check_expansion_eta0.5.png) | ![](assets/results/flow_check_expansion_eta0.4.png) | ![](assets/results/flow_check_expansion_eta0.1.png) |

Up to ``Re = 32`` the jet stays on the axis (asymmetry below 0.005, non-zero because the opening is centred at ``y = 0.05``). At ``Re = 41`` the asymmetry grows to 0.12 over about 200 time units and stays there. At higher ``Re`` the jet attaches to one wall within a few tens of time units (asymmetry 0.2 to 0.27). All runs end steady.

This is the symmetry breaking Fearn, Mullin and Cliffe (1990) measured in a sudden 1:3 expansion: the pressure drops on the side where the jet nears the wall, pulling it further over. Their geometry has a long narrow inlet, so only the behaviour compares, not the threshold.

## [Porous medium](@id checks-porous)

32 randomly placed cylinders of diameter ``D = 0.8`` fill most of the channel. At ``\eta = 0.1``, ``f`` is varied over four orders of magnitude, so ``Re = U D / \eta`` (with ``U = Q / l_y``) ranges from 0.1 to 77.

Darcy's law gives ``f = \eta Q / (k\, l_y)`` with a geometric permeability ``k``, so the resistance ``f / (\eta Q)`` is constant. Bottom right in the figure:

- Up to ``Re \approx 1`` it is constant at 0.46 to 0.49: Darcy's law with ``k = 0.21``.
- Above, it grows linearly with ``Re`` (slope about 0.028), as inertia adds a term proportional to ``Q^2``: the Forchheimer correction (Whitaker, 1996).

Both regimes come from the 32 cut-cell bodies alone, with no porous-medium model.

## References

The papers are listed under [References](@ref references-flow-checks).
