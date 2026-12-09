# Peak memory throughput T_peak of the device (or of the CPU with the Threads backend),
# measured as in the course "Solving PDEs in parallel on GPUs with Julia" (lecture 5): a
# memory copy B = A over nx x ny Float64 arrays as a kernel, one array read and one written,
#
#     A_eff = 2 nx ny 8 B,   T_peak = A_eff / t_it,   t_it = t_toc / niter
#
# For comparison, a triad C2 = C + A is timed the same way (two arrays read, one written,
# 3 nx ny 8 B).
#
#     julia --project=. [--threads=N,0] scripts/benchmark_memcopy.jl [nx ...] [--time=S]
#          [--out=FILE]
#
# Without arguments a sweep is run (ny = nx / 2 from
# 64 to 16384, then 4096x4096, 8192x8192 and 16384x16384); sizes are given as `nx`
# (ny = nx / 2) or `nx`x`ny`. Both kernels are ParallelStencil kernels, timed as in the
# course and as the solver times itself (src/timing.jl): NWARMUP launches, then `niter`
# launches between two time stamps, each launch waiting for its kernel (`@parallel`), and
# t_it = t_toc / niter, the mean time of a launch. `niter` is chosen from calibration runs
# so that the timed launches take about `--time` seconds (default 1), and
# is at least NITER_MIN. On small grids both are launch-latency-bound, and up to 2048x1024
# the arrays fit in
# the L2 cache of the GPU (50 MB on a GH200), so T_peak is read off the largest grid: the
# last line gives the copy throughput there, the upper bound of T_eff of scripts/benchmark.jl.
#
# With `--out=FILE` a line per grid is appended to FILE, in the format of MEMCOPY_COLUMNS in
# scripts/benchmark_common.jl (times in seconds).
#
# The script runs in Main, so it sets up ParallelStencil itself, for the backend the
# package was configured with. The kernels use their own @inbounds, as the solver's
# (ParallelStencil's `inbounds = true` has no effect with Threads).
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

@parallel_indices (ix, iy) function memcopy!(B, A)
    @inbounds B[ix, iy] = A[ix, iy]
    return
end

@parallel_indices (ix, iy) function triad!(C2, C, A)
    @inbounds C2[ix, iy] = C[ix, iy] + A[ix, iy]
    return
end

const NWARMUP = 10     # launches before the timed ones (compilation, caches, clocks)
const NITER_MIN = 10   # timed launches at least

# mean time of one launch of `launch!()`, which waits for its kernel: NWARMUP launches,
# then `niter` launches between two time stamps
function time_launches(launch!, niter)
    for _ = 1:NWARMUP
        launch!()
    end
    t_tic = time_ns()
    for _ = 1:niter
        launch!()
    end
    t_toc = (time_ns() - t_tic) / 1e9
    return t_toc / niter
end

# t_it with about `target` seconds of timed launches. Calibration: the number of launches
# doubles until they take at least target / 20, so that a single slow launch hardly
# changes the estimate
function time_kernel(launch!, target)
    n = NITER_MIN
    t_cal = time_launches(launch!, n)
    while n * t_cal < target / 20
        n *= 2
        t_cal = time_launches(launch!, n)
    end
    niter = max(NITER_MIN, ceil(Int, target / t_cal))
    return time_launches(launch!, niter), niter
end

const NX_SWEEP = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
check_options(ARGS, (), ("time", "out"))
const TARGET = option(ARGS, "time", Float64, 1.0)
TARGET > 0 || error("--time must be positive")
const OUT = option(ARGS, "out", String, nothing)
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
println(
    "per kernel: $NWARMUP warm-up launches, then niter launches in about $TARGET s, ",
    "t_it = t_toc / niter",
)
println("copy:  B = A (ParallelStencil kernel),      T = 2 nx ny 8 B / t")
println("triad: C2 = C + A (ParallelStencil kernel), T = 3 nx ny 8 B / t")
println()
@printf(
    "%6s %6s %8s %12s %12s %14s %14s\n",
    "nx",
    "ny",
    "niter",
    "copy [ms]",
    "triad [ms]",
    "copy [GB/s]",
    "triad [GB/s]"
)
last_copy = 0.0
const HEADER = record_header("benchmark_memcopy.jl")
# times of copy and triad on an nx x ny grid, in a function so that the timed closures
# capture local arrays (no dynamic dispatch per launch)
function measure(nx, ny)
    B = @zeros(nx, ny)
    A = @ones(nx, ny)
    C = @ones(nx, ny)
    C2 = @zeros(nx, ny)
    # @parallel waits for the kernel after each launch
    t_copy, n_copy = time_kernel(() -> @parallel(memcopy!(B, A)), TARGET)
    t_triad, _ = time_kernel(() -> @parallel(triad!(C2, C, A)), TARGET)
    return t_copy, n_copy, t_triad
end

for (nx, ny) in sizes
    t_copy, n_copy, t_triad = measure(nx, ny)
    T_copy = 2 * nx * ny * sizeof(Float64) / t_copy / 1e9
    T_triad = 3 * nx * ny * sizeof(Float64) / t_triad / 1e9
    global last_copy = T_copy

    @printf(
        "%6d %6d %8d %12.5f %12.5f %14.2f %14.2f\n",
        nx,
        ny,
        n_copy,
        1e3 * t_copy,
        1e3 * t_triad,
        T_copy,
        T_triad
    )
    flush(stdout)
    OUT === nothing || append_record(
        OUT,
        HEADER,
        MEMCOPY_COLUMNS,
        (job_id(), Threads.nthreads(), nx, ny, t_copy, t_triad),
    )
    GC.gc()
    BACKEND == "CUDA" && CUDA.reclaim()
end
@printf("T_peak (largest grid, copy): %.2f GB/s\n", last_copy)
