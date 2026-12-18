# Wall-clock timing of the time loop, returned as `perf` by the solvers: the first step is a
# warm-up, after it the device is synchronised before and after every pressure solve.

const NT_WARMUP = 1

# A_eff in GB: P and DP are read and written (2 · 2 arrays), the right-hand side and the
# face fractions (two in 2D, three in 3D) are only read
a_eff_2d(nx, ny) = (2 * 2 + 1 + 2) * nx * ny * sizeof(Float64) / 1e9
a_eff_3d(nx, ny, nz) = (2 * 2 + 1 + 3) * nx * ny * nz * sizeof(Float64) / 1e9

mutable struct LoopTimer
    t_start::UInt64      # time_ns() at the start of the first timed step
    t_loop::Float64      # wall time of the timed steps [s]
    t_pressure::Float64  # wall time of their pressure solves [s]
    niter::Int           # pressure iterations of the timed steps
    nt::Int              # timed steps
end

LoopTimer() = LoopTimer(0, 0.0, 0.0, 0, 0)

is_timed(it) = it > NT_WARMUP

function start_step!(timer::LoopTimer, it)
    if it == NT_WARMUP + 1
        synchronize_device()
        timer.t_start = time_ns()
    end
    return
end

function pressure_tic(it)
    is_timed(it) || return UInt64(0)
    synchronize_device()
    return time_ns()
end

function pressure_toc!(timer::LoopTimer, it, t0, iters)
    is_timed(it) || return
    synchronize_device()
    timer.t_pressure += (time_ns() - t0) / 1e9
    timer.niter += iters
    timer.nt += 1
    return
end

function stop_timer!(timer::LoopTimer)
    timer.nt > 0 || return
    synchronize_device()
    timer.t_loop = (time_ns() - timer.t_start) / 1e9
    return
end

function performance(timer::LoopTimer, a_eff, comm)
    t_pressure = global_max(timer.t_pressure, comm)
    t_loop = global_max(timer.t_loop, comm)
    (; niter, nt) = timer
    t_it = niter > 0 ? t_pressure / niter : NaN
    T_eff = a_eff / t_it
    t_out = nt > 0 ? (t_loop - t_pressure) / nt : NaN
    return (;
        t_it,
        T_eff,
        t_out,
        niter_timed = niter,
        nt_timed = nt,
        t_pressure,
        t_loop,
        A_eff = a_eff,
    )
end

function print_performance(perf, me)
    me == 0 || return
    if perf.niter_timed > 0
        @printf(
            "Time = %1.3e s, T_eff = %1.2f GB/s (niter = %d)\n",
            perf.t_pressure,
            perf.T_eff,
            perf.niter_timed
        )
    else
        println("no timed pressure iterations (the first $NT_WARMUP step(s) are a warm-up)")
    end
    return
end
