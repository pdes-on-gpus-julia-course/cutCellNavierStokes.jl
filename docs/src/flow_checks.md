# Flow checks

Apart from the onset of vortex shedding, we compared the solver with four flow effects that are well known from the literature. In each check we change one thing, a distance or the Reynolds number, and see whether the flow changes the way the experiments say it should.

| Check | Varied | Expected | Found |
| :--- | :--- | :--- | :--- |
| [Cylinder near a wall](@ref checks-wall) | gap to the wall | shedding stops below a gap of about 0.3 ``D`` | stops at 0.25 ``D``, weaker at 0.75 ``D`` |
| [Two cylinders in tandem](@ref checks-tandem) | distance between them | the front cylinder sheds only above about 3.5 ``D`` | not at 2 ``D``, at 5 ``D`` |
| [Jet behind a nozzle](@ref checks-jet) | Reynolds number | the jet leaves the axis above a critical ``Re`` | between ``Re = 32`` and 41 |
| [Porous medium](@ref checks-porous) | pressure gradient | Darcy's law, then a correction linear in ``Re`` | both |

All runs use the default channel (20 × 10, 256 × 128 cells) and start from rest. We ran each case until the flow rate ``Q`` had settled: over the last quarter of every run it changes by less than 1 %. The cylinder runs use the settings of [Onset of vortex shedding](@ref) (``\eta = 0.01``, ``f = 0.015``, 60000 time steps).

```
julia --project=. scripts/flow_checks_2d.jl all     # or the names of some cases
julia --project=. scripts/plot_flow_checks.jl
```

The first script writes the flow rate and the probe velocities of each run to `docs/flow_checks` and a still of the last time step to `results/`. The second evaluates them and draws the figure below. On one thread of a laptop (Apple M1 Pro) a run takes between 6 minutes and 7 hours: the jet runs at the largest viscosities are the slowest, because there the viscosity limits the time step.

![Probe signals near a wall and behind two cylinders, asymmetry of the jet and resistance of the porous medium](assets/results/flow_checks.png)

## [Cylinder near a wall](@id checks-wall)

The cylinder of the default case (``D = 2``) is moved towards the lower wall, leaving a gap of 0.75 ``D`` or 0.25 ``D``. A probe three diameters behind its centre records the cross-stream velocity ``V_y``.

| Gap 0.75 ``D`` | Gap 0.25 ``D`` |
| :---: | :---: |
| ![](assets/results/flow_check_wall_gap_0.75D.png) | ![](assets/results/flow_check_wall_gap_0.25D.png) |

In the top-left panel of the figure, the oscillation at the probe has an amplitude of 0.65 in the middle of the channel (the [Cylinder](@ref gallery-cylinder) of the gallery), 0.19 at a gap of 0.75 ``D``, and none at 0.25 ``D``. The wall carries vorticity of the opposite sign to that of the lower shear layer of the cylinder and damps it, so the two shear layers can no longer roll up into alternating vortices. Bearman and Zdravkovich (1978) measured that shedding stops below a gap of about 0.3 ``D``. Their experiments ran at much higher Reynolds numbers, yet our threshold is close to theirs.

## [Two cylinders in tandem](@id checks-tandem)

Two cylinders of diameter ``D = 1.4`` sit behind each other on the axis, 2 ``D`` or 5 ``D`` apart (``Re \approx 200``). Probes three diameters behind each cylinder record ``V_y``.

| 2 ``D`` apart | 5 ``D`` apart |
| :---: | :---: |
| ![](assets/results/flow_check_tandem_2D.png) | ![](assets/results/flow_check_tandem_5D.png) |

At 2 ``D`` the shear layers of the front cylinder pass on both sides of the rear one without rolling up in between, and only one weak vortex street forms behind the pair. Its amplitude is 0.19. At 5 ``D`` the front cylinder sheds its own street (amplitude 0.53), and the vortices hit the rear cylinder, which sheds even more strongly (0.77). Zdravkovich (1987) and the review of Sumner (2010) put the change between these two regimes at a spacing of about 3.5 to 4 ``D``.

## [Jet behind a nozzle](@id checks-jet)

The [Nozzle](@ref gallery-nozzle) of the gallery, two blocks that leave an opening of ``b = 3``, is run at the default pressure gradient ``f = 1`` and ten viscosities. The Reynolds number of the jet is ``Re = U_j b / \eta = Q / \eta``, with the mean velocity ``U_j = Q / b`` in the opening. The asymmetry is the difference between the streamwise velocities at ``(0, 2.5)`` and ``(0, -2.5)``, divided by ``U_j``.

| ``Re = 32``: steady, symmetric | ``Re = 41``: steady, bent | ``Re = 165`` |
| :---: | :---: | :---: |
| ![](assets/results/flow_check_expansion_eta0.5.png) | ![](assets/results/flow_check_expansion_eta0.4.png) | ![](assets/results/flow_check_expansion_eta0.1.png) |

Up to ``Re = 32`` the jet stays on the axis. The asymmetry is below 0.005; it is not exactly zero because the opening is centred at ``y = 0.05``. At ``Re = 41`` the jet slowly leaves the axis: the asymmetry grows to 0.12 over about 200 time units and then stays there. At higher ``Re`` the jet attaches to one wall within a few tens of time units, with an asymmetry of 0.2 to 0.27. The flow is steady in all runs; the jet picks one side and stays there.

This is the symmetry breaking that Fearn, Mullin and Cliffe (1990) measured in a channel that widens suddenly by a factor of 3. A symmetric jet becomes unstable above a critical Reynolds number: the pressure drops on the side where it comes closer to the wall, which pulls it further over. Their geometry has a long narrow inlet instead of a thin opening, so only the behaviour can be compared, not the value of the threshold.

## [Porous medium](@id checks-porous)

32 cylinders of diameter ``D = 0.8`` at random positions fill most of the channel. At ``\eta = 0.1`` the pressure gradient ``f`` is varied over four orders of magnitude, so that the Reynolds number of the cylinders, ``Re = U D / \eta`` with the mean velocity ``U = Q / l_y``, ranges from 0.1 to 77.

Darcy's law says that a slow flow through a porous medium is proportional to the pressure gradient: ``f = \eta Q / (k\, l_y)`` with a permeability ``k`` that depends only on the geometry. The resistance ``f / (\eta Q)`` is then a constant. The bottom-right panel of the figure shows it:

- Up to ``Re \approx 1`` it is constant at 0.46 to 0.49. This is Darcy's law, with a permeability ``k = 0.21``.
- Above that it grows linearly with ``Re``, with a slope of about 0.028. In this regime inertia is no longer negligible, and the pressure drop gains a term proportional to ``Q^2``: the Forchheimer correction (Whitaker, 1996).

Both regimes come out of the same 32 cut-cell bodies; the solver has no model of the porous medium built in.

## References

The papers are listed under [References](@ref references-flow-checks).
