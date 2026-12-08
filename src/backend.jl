# Backend of the kernels (Threads or CUDA), ParallelStencil set-up and kernel launch.

using Preferences

# Backend, fixed at precompile time: "Threads" (default) or "CUDA".
# Change it with `CutCellNavierStokes.set_backend("CUDA")` and restart Julia.
const BACKENDS = ("Threads", "CUDA")
const BACKEND = @load_preference("backend", "Threads")
BACKEND in BACKENDS || error(
    "unknown backend \"$BACKEND\" in the preferences of CutCellNavierStokes, use one of $BACKENDS",
)

# load CUDA first so that the CUDA extensions of ParallelStencil and ImplicitGlobalGrid load
@static if BACKEND == "CUDA"
    using CUDA
end

using ParallelStencil
using ImplicitGlobalGrid
import MPI

# Kernels use their own @inbounds: ParallelStencil's `inbounds = true` has no effect with
# Threads (v0.17). Tests run with --check-bounds=yes and so still catch bad indices.
# ndims = 2 is only a default; the 3D kernels take their dimension from (ix, iy, iz).
@static if BACKEND == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2, inbounds = false)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds = false)
end

# If true, every launch waits for its kernel (old behaviour, for reproducing earlier
# timings). Set by the `sync_kernels` keyword of `navier_stokes_2d`.
const SYNC_KERNELS = Ref(false)

# Launch a kernel without waiting for it. Kernels on one stream run in order, so waits are
# only needed before halo exchanges (sync_before_exchange) and host reads (copies wait).
# memopt and swap_double_buffers are off: they make the solver loop type-unstable.
macro launch(ranges, kernelcall)
    return esc(
        quote
            @parallel_async memopt = false swap_double_buffers = false $ranges $kernelcall
            SYNC_KERNELS[] && @synchronize()
        end,
    )
end

function synchronize_device()
    @static if BACKEND == "CUDA"
        CUDA.device_synchronize()
    else
        @synchronize()
    end
    return
end

# Halo exchanges run on their own streams, so queued kernels must finish first.
function sync_before_exchange(grid)
    grid.nprocs > 1 && @synchronize()
    return
end

# One BLAS thread with Threads: OpenBLAS threads next to the kernel threads made the
# solver up to 17x slower on an M1 Pro.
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
