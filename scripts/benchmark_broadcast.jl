# Benchmark of the serial broadcasting reference (test/broadcast_reference_2d.jl), the
# solver before the kernel port:
#
#     julia --project=. --threads=1 scripts/benchmark_broadcast.jl [nx ...] [--time=S]
#          [--out=FILE]
#
# Sizes as in benchmark.jl. The reference does not time itself, so t_it is the difference of
# the wall times of calls with 10 and `n2` pressure iterations, `n2` chosen so that a call
# takes about `--time` seconds (default 2). `--out` records have the variant `broadcast` and
# t_out = NaN.
using CutCellNavierStokes
using LinearAlgebra
using Printf

include("benchmark_common.jl")
include(joinpath(@__DIR__, "..", "test", "broadcast_reference_2d.jl"))
using .BroadcastReference2D

check_options(ARGS, (), ("time", "out"))
const TARGET = option(ARGS, "time", Float64, 2.0)
const OUT = option(ARGS, "out", String, nothing)
const NT = 4
const N1 = 10
size_args = filter(a -> !startswith(a, "--"), ARGS)
sizes =
    isempty(size_args) ? [(nx, div(nx, 2)) for nx in (64, 128, 256, 512, 1024, 2048)] :
    parse_size.(size_args)

# fastest wall time of 3 calls with NT steps of exactly niter pressure iterations
function wall(n, niter)
    return minimum(1:3) do _
        GC.gc()
        @elapsed navier_stokes_2d_broadcast(;
            nx = n[1],
            ny = n[2],
            nt = NT,
            fixed_iters(niter)...,
        )
    end
end

BLAS.set_num_threads(1)
wall((32, 16), N1)  # compile

println("CutCellNavierStokes 2D broadcasting reference, scripts/benchmark_broadcast.jl")
@printf("Julia %s, %s, %s\n", VERSION, Sys.cpu_info()[1].model, Sys.MACHINE)
println("t_it: difference of nt = $NT calls with niter = $N1 and niter = n2, min of 3 each")
println()
@printf("%6s %6s %6s %10s %12s\n", "nx", "ny", "n2", "t_it [ms]", "T_eff [GB/s]")
const HEADER = record_header("benchmark_broadcast.jl")
for n in sizes
    t1 = wall(n, N1)
    estimate = (wall(n, 5 * N1) - t1) / (NT * 4 * N1)
    n2 = max(10 * N1, 10 * ceil(Int, TARGET / (NT * max(estimate, 1e-9)) / 10))
    t_it = (wall(n, n2) - t1) / (NT * (n2 - N1))
    @printf("%6d %6d %6d %10.4f %12.2f\n", n..., n2, 1e3 * t_it, a_eff(n...) / t_it)
    flush(stdout)
    OUT === nothing || append_record(
        OUT,
        HEADER,
        SOLVER_COLUMNS,
        (job_id(), "broadcast", 1, 1, 1, 1, n..., n2, NT, t_it, NaN),
    )
end
