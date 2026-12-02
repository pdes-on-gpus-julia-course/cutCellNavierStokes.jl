# Backend of the kernels (Threads or CUDA), ParallelStencil set-up and kernel launch.

using Preferences

# Backend of the kernels, fixed when the package is precompiled: "Threads" (default, CPU) or
# "CUDA" (Nvidia GPU). Set with `CutCellNavierStokes.set_backend("CUDA")`, which writes the
# preference to LocalPreferences.toml of the active project; a change takes effect after
# restarting Julia (the package is then precompiled again).
const BACKENDS = ("Threads", "CUDA")
const BACKEND = @load_preference("backend", "Threads")
BACKEND in BACKENDS || error(
    "unknown backend \"$BACKEND\" in the preferences of CutCellNavierStokes, use one of $BACKENDS",
)

# CUDA is loaded before ParallelStencil and ImplicitGlobalGrid so that their CUDA extensions
# are active
@static if BACKEND == "CUDA"
    using CUDA
end
using ParallelStencil
using ImplicitGlobalGrid
import MPI
# Bounds checks: each kernel body is wrapped in @inbounds. ParallelStencil's own
# `inbounds = true` is not used: with Threads (v0.17) it puts @inbounds around the
# Threads.@threads loop, outside the closure holding the loop body, where it has no effect.
# Julia started with --check-bounds=yes (as Pkg.test does) ignores @inbounds, so the tests
# catch out-of-bounds indices in the kernels.
# `ndims` (2 here) is only a default for `@parallel` kernels and the splat syntax of
# `@parallel_indices` (`I...`), neither of which is used: a `@parallel_indices` kernel takes its
# dimension from its index tuple, so the 3D kernels with `(ix, iy, iz)` run unchanged.
@static if BACKEND == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2, inbounds = false)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds = false)
end

# Launch of a kernel over explicit index ranges: ParallelStencil's `@parallel ranges kernelcall`
# with its handling of memory-optimised and double-buffered kernels switched off. Left on
# (the default of v0.17), that handling adds closures assigning to the kernel arguments at
# every launch; they never run for the `@parallel_indices` kernels used here, but they make
# Julia box every variable passed to a kernel, so that the whole solver loop is type-unstable.
macro launch(ranges, kernelcall)
    return esc(:(@parallel memopt = false swap_double_buffers = false $ranges $kernelcall))
end

# With the Threads backend BLAS runs on one thread, for the whole Julia session. The only BLAS
# calls of the solver are two dot products every `ndrel` pressure iterations; with the 8
# default OpenBLAS threads next to the Julia threads of the kernels, the default case
# (256 x 128) ran 2 (one Julia thread) to 17 (four) times slower on the Apple M1 Pro. On the
# GPU the dot products run in cuBLAS and the setting is left alone.
function __init__()
    @static if BACKEND == "Threads"
        BLAS.set_num_threads(1)
    end
    return
end

"""
    CutCellNavierStokes.set_backend(backend)

Select the backend of the kernels, `"Threads"` (CPU, default) or `"CUDA"` (Nvidia GPU). The
choice is stored in LocalPreferences.toml of the active project and takes effect after
restarting Julia.
"""
function set_backend(backend::AbstractString)
    backend in BACKENDS ||
        throw(ArgumentError("unknown backend \"$backend\", use one of $BACKENDS"))
    @set_preferences!("backend" => String(backend))
    if backend != BACKEND
        @info "CutCellNavierStokes backend set to $backend, restart Julia to use it"
    end
    return backend
end

# number of GPUs visible to this process (0 with Threads)
function visible_devices()
    @static if BACKEND == "CUDA"
        return length(CUDA.devices())
    else
        return 0
    end
end

"""
    CutCellNavierStokes.backend_info()

Backend of this session as a string: thread count for Threads, device name for CUDA, and the
number of MPI processes (one per device) when MPI is initialised.
"""
function backend_info()
    @static if BACKEND == "CUDA"
        info = "CUDA, device: $(CUDA.name(CUDA.device()))"
    else
        info = "Threads, $(Threads.nthreads()) Julia threads"
    end
    if MPI.Initialized() && !MPI.Finalized()
        info *= ", $(MPI.Comm_size(MPI.COMM_WORLD)) MPI processes"
    end
    return info
end
