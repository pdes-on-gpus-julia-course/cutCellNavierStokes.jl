# Onset of vortex shedding

At low speed the flow past a cylinder is steady, with two fixed eddies behind it. Above a critical Reynolds number the wake becomes unstable and starts to shed vortices. For a cylinder in open flow the threshold is ``Re_c \approx 49`` (Williamson, 1996); walls close to the cylinder move it up. This page checks whether the solver reproduces the transition and where it puts the threshold.

## Setup

The geometry is the default one: a 20 × 10 channel with a cylinder of diameter ``D = 2`` at ``(-5, 0.05)``, so the cylinder takes up a fifth of the channel height. The driving pressure gradient is fixed at ``f = 0.015`` and the viscosity ``\eta`` varies from run to run.

The solver has no Reynolds number as an input, because the flow speed is a result of the run. We therefore measure it. The flow rate ``Q`` through the inlet gives the mean velocity ``U = Q / l_y``, and

```math
Re = \frac{U D}{\eta}.
```

Each run records ``Q`` and the velocity at a probe on the axis of the cylinder, three diameters behind its centre, with the `probes` keyword (see [Usage](@ref)). In a steady wake the cross-stream velocity ``V_y`` at the probe is constant. In a shedding wake it oscillates, once per pair of vortices.

All runs start from rest. The mean flow settles within about 250 time units, and the runs continue to between 580 and 1120.

## Decay or growth

The start-up of the flow disturbs the wake in every run. What happens to that disturbance afterwards depends on the Reynolds number:

![Probe signal below and above the threshold, and the oscillation amplitude of all runs on the 256 × 128 grid](assets/results/shedding_probe.png)

On the left are the two runs closest to the threshold on the 256 × 128 grid. At ``Re = 65`` the oscillation dies out and the wake becomes steady. At ``Re = 74`` it grows.

The right panel shows the amplitude ``A`` of the oscillation for all runs on this grid, on a logarithmic axis. The straight sections mean that the amplitude changes exponentially, ``A \propto e^{\sigma t}``, as expected for a flow close to a steady state that is either stable or unstable. Well below the threshold the oscillation is gone within 300 time units and only the noise left by the tolerance of the pressure solver remains. Well above it, the oscillation grows quickly and then saturates: this is the vortex street.

## The threshold

The growth rate ``\sigma`` is the slope of ``\log A`` after the mean flow has settled (the dashed line in the figure above). It is negative when the oscillation decays and positive when it grows, and the critical Reynolds number is where it crosses zero. We interpolate linearly between the two runs on either side.

![Growth rate, final amplitude and critical Reynolds number on three grids](assets/results/shedding_onset.png)

In the left panel each point is one run for which a growth rate could be measured, and the star marks the zero crossing. Runs far from the threshold are missing there: far below it the oscillation has vanished before the mean flow has settled, and far above it the oscillation has already saturated.

The middle panel shows the amplitude at the end of each run. It is zero below the threshold and rises steeply above it. Runs just above the threshold grow so slowly that they have not saturated when the run ends, so their amplitude is a lower bound.

| Grid | Last decaying run | First growing run | Critical Reynolds number |
| :--- | :--- | :--- | :--- |
| 128 × 64 | ``Re = 71.5``, ``\sigma = -0.0077`` | ``Re = 82.7``, ``\sigma = +0.0076`` | 77.2 |
| 256 × 128 | ``Re = 64.6``, ``\sigma = -0.0051`` | ``Re = 74.3``, ``\sigma = +0.0100`` | 67.9 |
| 512 × 256 | ``Re = 63.8``, ``\sigma = -0.0041`` | ``Re = 67.4``, ``\sigma = +0.0015`` | 66.4 |

The solver therefore puts the onset of shedding at ``Re_c \approx 66`` for this channel. The cylinder diameter is 13, 26 and 51 cells on the three grids.

In the runs that shed, the Strouhal number ``St = D / (T U)``, with the period ``T`` of the probe signal, lies between 0.19 and 0.20.

## Dependence on the grid

The threshold drops by 9 from the coarsest to the middle grid, and by only 1.5 from the middle to the finest (right panel). On the 256 × 128 grid it is within about 2 % of the finest one.

The direction of the change is what the advection scheme leads one to expect. First-order upwind differences have a leading error that acts like an extra viscosity of the order of ``|V| \Delta x / 2``. On a coarse grid the flow behaves as if it were more viscous than ``\eta`` says, and it takes a higher nominal Reynolds number to make the wake unstable. On the 128 × 64 grid this extra viscosity is about 0.06 for ``U \approx 0.8``, about three times the viscosity ``\eta \approx 0.021`` at the threshold.

An error proportional to ``\Delta x`` alone would halve with every refinement, though, and the threshold changes much less than that in the second step. We have not investigated why, and we do not extrapolate to ``\Delta x = 0``. The value on the finest grid is our result.

## Comparison with the open-flow value

Our threshold of 66 lies above the 49 of a cylinder in open flow. That is the expected direction, since the channel walls delay the onset of shedding. How much of the difference is due to the walls, we cannot say from these runs, because two features of the setup also affect the threshold:

- **The inlet is close to the cylinder.** It is only 2.5 diameters upstream of the cylinder centre, and the boundary condition there prescribes the pressure, not the velocity. The flow at the inlet is already deflected around the cylinder: in a run close to the threshold on the 256 × 128 grid, the velocity on the centreline was 0.79 of the mean, and the maximum, 1.36 times the mean, lay off the centreline.
- **The channel is short.** The outlet is 7.5 diameters behind the cylinder.

A quantitative comparison with published thresholds for a confined cylinder would need a longer channel with a prescribed inflow profile.

## Reproducing the runs

Each run is one call of [scripts/shedding_onset.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/shedding_onset.jl), which writes the time series to [docs/shedding](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/shedding):

```
julia --project=. scripts/shedding_onset.jl 0.0225 --nx=256 --nt=30000
```

On daint, [scripts/sbatch_daint_shedding.sh](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/sbatch_daint_shedding.sh) runs several viscosities at once, one GPU each. A run on the 256 × 128 grid takes 8 to 16 minutes on a GH200, one on the 512 × 256 grid 30 to 60 minutes.

```
sbatch scripts/sbatch_daint_shedding.sh "0.025 0.0225 0.02" --nx=256 --nt=30000
```

The table and the figures are made from the stored time series:

```
julia --project=. scripts/plot_shedding_onset.jl
```

## References

- C. H. K. Williamson (1996). Vortex dynamics in the cylinder wake. *Annual Review of Fluid Mechanics* 28, 477–539. [doi:10.1146/annurev.fl.28.010196.002401](https://doi.org/10.1146/annurev.fl.28.010196.002401)
