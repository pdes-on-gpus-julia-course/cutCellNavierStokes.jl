# Peak memory throughput T_peak of the device (or of the CPU with the Threads backend),
# measured as in the course "Solving PDEs in parallel on GPUs with Julia": a triad
# C2 = C + A over nx x ny Float64 arrays (two arrays read, one written, 3 nx ny 8 B per
# launch) as a ParallelStencil kernel, compared with a plain device copy `copyto!(B, A)`
# (one array read, one written, 2 nx ny 8 B).
#
#     julia --project=. scripts/benchmark_memcopy.jl [nx ...] [--nrep=N] [--nsamples=N]
#
# Without arguments the sizes of scripts/benchmark.jl are run (ny = nx / 2 from 64 to
# 16384, then 4096x4096, 8192x8192 and 16384x16384); sizes are given as `nx` (ny = nx / 2)
# or `nx`x`ny`. Each sample times `nrep` launches (default 20) after warm-up, with a
# synchronisation before and after; the time per kernel is the minimum over `nsamples`
# samples (default 10), T = bytes / time. The last lines give the maximum of both and the
# values on the largest grid. Grids whose arrays fit in the cache of the device (on a GH200
# the 50 MB L2 holds the arrays up to about 2048 x 1024) show a higher T than the memory;
# T_peak is the value on the large grids, the upper bound of T_eff of scripts/benchmark.jl.
#
# The script runs in Main, so it sets up ParallelStencil itself, for the backend the
# package was configured with.
using CutCellNavierStokes
using Printf

include("benchmark_common.jl")

const BACKEND = CutCellNavierStokes.BACKEND
@static if BACKEND == "CUDA"
    using CUDA
end
using ParallelStencil
@static if BACKEND == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2, inbounds = false)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds = false)
end
using ParallelStencil.FiniteDifferences2D

@parallel function triad!(C2, C, A)
    @all(C2) = @all(C) + @all(A)
    return
end

function opt_arg(name, default)
    i = findlast(startswith("--$name="), ARGS)
    return i === nothing ? default : parse(Int, split(ARGS[i], "=")[2])
end
const NREP_K = opt_arg("nrep", 20)
const NSAMPLES = opt_arg("nsamples", 10)

# minimum time per call of f over NSAMPLES samples of NREP_K calls each
function min_time(f)
    f()
    @synchronize()
    best = Inf
    for _ = 1:NSAMPLES
        @synchronize()
        t0 = time_ns()
        for _ = 1:NREP_K
            f()
        end
        @synchronize()
        best = min(best, (time_ns() - t0) / 1e9 / NREP_K)
    end
    return best
end

const NX_SWEEP = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
size_args = filter(a -> !startswith(a, "--"), ARGS)
sizes = if isempty(size_args)
    squares = [(4096, 4096), (8192, 8192), (16384, 16384)]
    vcat([(nx, div(nx, 2)) for nx in NX_SWEEP], squares)
else
    parse_size.(size_args)
end

println("CutCellNavierStokes memory-copy benchmark, scripts/benchmark_memcopy.jl")
println("backend: ", CutCellNavierStokes.backend_info())
@printf("Julia %s, %s, %s\n", VERSION, Sys.cpu_info()[1].model, Sys.MACHINE)
println(provenance())
println("min of $NSAMPLES samples of $NREP_K launches, synchronised, after warm-up")
println("triad: C2 = C + A (ParallelStencil kernel), T = 3 nx ny 8 B / t")
println("copy:  copyto!(B, A),                       T = 2 nx ny 8 B / t")
println()
@printf(
    "%6s %6s %12s %12s %14s %14s\n",
    "nx",
    "ny",
    "triad [ms]",
    "copy [ms]",
    "triad [GB/s]",
    "copy [GB/s]"
)
best_triad, best_copy = 0.0, 0.0
last_triad, last_copy = 0.0, 0.0
for (nx, ny) in sizes
    C2 = @zeros(nx, ny)
    C = @ones(nx, ny)
    A = @ones(nx, ny)
    B = @zeros(nx, ny)

    t_triad = min_time(() -> @parallel triad!(C2, C, A))
    t_copy = min_time(() -> copyto!(B, A))
    T_triad = 3 * nx * ny * sizeof(Float64) / t_triad / 1e9
    T_copy = 2 * nx * ny * sizeof(Float64) / t_copy / 1e9
    global best_triad = max(best_triad, T_triad)
    global best_copy = max(best_copy, T_copy)
    global last_triad, last_copy = T_triad, T_copy

    @printf(
        "%6d %6d %12.5f %12.5f %14.2f %14.2f\n",
        nx,
        ny,
        1e3 * t_triad,
        1e3 * t_copy,
        T_triad,
        T_copy
    )
    C2 = C = A = B = nothing
    GC.gc()
    BACKEND == "CUDA" && CUDA.reclaim()
end
@printf("maximum:       triad %.2f GB/s, copy %.2f GB/s\n", best_triad, best_copy)
@printf(
    "last (%dx%d): triad %.2f GB/s, copy %.2f GB/s\n",
    sizes[end][1],
    sizes[end][2],
    last_triad,
    last_copy
)
