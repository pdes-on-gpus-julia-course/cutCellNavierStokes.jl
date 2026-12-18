# Onset of vortex shedding

At low speed the flow past a cylinder is steady, with two fixed eddies behind it; above a critical Reynolds number the wake sheds vortices. In open flow the threshold is ``Re_c \approx 49`` (Williamson, 1996), and nearby walls raise it. This page checks where the solver puts it.

## Setup

The geometry is the default: a 20 × 10 channel with a cylinder of diameter ``D = 2`` at ``(-5, 0.05)``, a fifth of the channel height. The pressure gradient is fixed at ``f = 0.015`` and the viscosity ``\eta`` varies. Since the flow speed is a result, the Reynolds number is measured from the inlet flow rate ``Q``, with mean velocity ``U = Q / l_y``:

```math
Re = \frac{U D}{\eta}.
```

Each run records ``Q`` and the velocity at a probe three diameters behind the cylinder centre, on its axis (`probes`, see [Usage](@ref)). The cross-stream velocity ``V_y`` there is constant in a steady wake and oscillates in a shedding one. All runs start from rest; the mean flow settles within about 250 time units, and the runs continue to between 580 and 1120.

## Decay or growth

The start-up disturbs the wake in every run. Whether the disturbance decays depends on the Reynolds number:

![Probe signal below and above the threshold, and the oscillation amplitude of all runs on the 256 × 128 grid](assets/results/shedding_probe.png)

Left: the two runs closest to the threshold on the 256 × 128 grid. At ``Re = 65`` the oscillation dies out; at ``Re = 74`` it grows.

Right: the oscillation amplitude ``A`` of all runs on this grid, on a log axis. The straight sections show exponential change, ``A \propto e^{\sigma t}``. Well below the threshold the oscillation is gone within 300 time units, leaving only noise from the pressure-solver tolerance; well above, it grows quickly and saturates into the vortex street.

## The threshold

The growth rate ``\sigma`` is the slope of ``\log A`` after the mean flow has settled (dashed line above). The critical Reynolds number is where ``\sigma`` crosses zero, interpolated linearly between the two runs on either side.

![Growth rate, final amplitude and critical Reynolds number on three grids](assets/results/shedding_onset.png)

Left: each point is a run with a measurable growth rate; the star marks the zero crossing. Runs far from the threshold are missing, since their oscillation has vanished or saturated before the mean flow settles. Middle: the final amplitude, zero below the threshold and rising steeply above. Runs just above it have not saturated yet, so their amplitude is a lower bound.

| Grid | Last decaying run | First growing run | Critical Reynolds number |
| :--- | :--- | :--- | :--- |
| 128 × 64 | ``Re = 71.5``, ``\sigma = -0.0077`` | ``Re = 82.7``, ``\sigma = +0.0076`` | 77.2 |
| 256 × 128 | ``Re = 64.6``, ``\sigma = -0.0051`` | ``Re = 74.3``, ``\sigma = +0.0100`` | 67.9 |
| 512 × 256 | ``Re = 63.8``, ``\sigma = -0.0041`` | ``Re = 67.4``, ``\sigma = +0.0015`` | 66.4 |

The solver puts the onset at ``Re_c \approx 66`` for this channel. The cylinder diameter is 13, 26 and 51 cells on the three grids. In the shedding runs the Strouhal number ``St = D / (T U)``, with the period ``T`` of the probe signal, lies between 0.19 and 0.20.

## Dependence on the grid

The threshold drops by 9 from the coarsest to the middle grid and by only 1.5 to the finest (right panel); on 256 × 128 it is within about 2 % of the finest.

The direction is expected: first-order upwind adds a numerical viscosity of order ``|V| \Delta x / 2``, so a coarse grid needs a higher nominal Reynolds number to go unstable. On 128 × 64 this is about 0.06 for ``U \approx 0.8``, three times ``\eta \approx 0.021`` at the threshold. An error proportional to ``\Delta x`` would halve with each refinement, but the second step changes much less; we have not investigated why and do not extrapolate. The finest-grid value is our result.

## Comparison with the open-flow value

Our threshold of 66 lies above the open-flow 49, as expected since the walls delay shedding. How much is due to the walls we cannot say, because two features of the setup also matter:

- **The inlet is close.** It is 2.5 diameters upstream of the cylinder centre and prescribes the pressure, not the velocity, so the inflow is already deflected: near the threshold on 256 × 128, the centreline velocity was 0.79 of the mean and the maximum, 1.36 times the mean, lay off the centreline.
- **The channel is short.** The outlet is 7.5 diameters behind the cylinder.

A quantitative comparison with confined-cylinder results would need a longer channel with a prescribed inflow profile.

## Reproducing the runs

Each run is one call of [scripts/shedding_onset.jl](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/shedding_onset.jl), which writes the time series to [docs/shedding](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/tree/main/docs/shedding):

```
julia --project=. scripts/shedding_onset.jl 0.0225 --nx=256 --nt=30000
```

On daint, [scripts/sbatch_daint_shedding.sh](https://github.com/pdes-on-gpus-julia-course/cutCellNavierStokes.jl/blob/main/scripts/sbatch_daint_shedding.sh) runs several viscosities at once, one GPU each (8 to 16 minutes per run on a GH200 at 256 × 128, 30 to 60 at 512 × 256).

```
sbatch scripts/sbatch_daint_shedding.sh "0.025 0.0225 0.02" --nx=256 --nt=30000
```

The table and figures are made from the stored time series:

```
julia --project=. scripts/plot_shedding_onset.jl
```

## References

- C. H. K. Williamson (1996). Vortex dynamics in the cylinder wake. *Annual Review of Fluid Mechanics* 28, 477–539. [doi:10.1146/annurev.fl.28.010196.002401](https://doi.org/10.1146/annurev.fl.28.010196.002401)
