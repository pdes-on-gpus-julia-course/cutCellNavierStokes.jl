#!/bin/bash -l
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# One job of the benchmark campaign of the 2D and the 3D solver on daint.
# scripts/benchmark_daint.sh submits it, with the nodes, tasks, time limit and log files of
# each job; it is not meant to be submitted by hand:
#
#     sbatch [options] --chdir=<repository> scripts/sbatch_daint_bench.sh <job> <rundir>
#
# All jobs run Julia in the project of the repository (--project=.). The CPU jobs need the
# Threads backend and the GPU jobs the CUDA backend, so the CPU jobs run first and the GPU
# jobs after them; prep-cpu and prep-gpu switch the backend in between.
#
# Jobs (raw data in <rundir>/data/<experiment>.<jobid>.txt, see scripts/benchmark_common.jl):
#
#     prep-cpu          set the backend to Threads (LocalPreferences.toml of the repository),
#                       instantiate and precompile
#     prep-gpu          the same with the CUDA backend
#     cpu-sweep         one Grace CPU, 1 to 72 threads: memory copy (cpu-memcopy) and grid
#                       sweep (cpu-sweep) at each thread count; the variants of the solver
#                       only with all cores
#     gpu-single        one GH200: memory copy (gpu-memcopy) and grid sweep (gpu-sweep)
#     gpu-weak          MPI, one process per GPU, 1 to 16: weak scaling, 4096x4096 per GPU
#     gpu-weak-large    the same with 8192x8192 per GPU
#     gpu-strong        strong scaling, 16384x16384
#     gpu-strong-small  strong scaling, 4096x4096 (blocks down to 1024x1024)
#     cpu-sweep-3d      the 3D solver: grid sweep of one Grace CPU at 1 to 72 threads
#     gpu-single-3d     grid sweep on one GH200 (gpu-sweep-3d)
#     gpu-weak-3d       weak scaling on 1 to 16 GH200, 256x256x256 per GPU
#     gpu-strong-3d     strong scaling, 512x256x256 (the grid of the 3D videos)
#     collect           merge the raw data of all jobs per experiment into
#                       <out>/docs/benchmarks/<experiment>.txt and plot them into
#                       <out>/results (scripts/plot_benchmark.jl), then restore the
#                       LocalPreferences.toml of before the campaign
#
# The 3D jobs run the same scripts with `--3d`. They measure no memory copy: it does not
# depend on the solver, and the figures of the 3D solver take it from the 2D jobs.
#
# Environment (set by scripts/benchmark_daint.sh): QUICK=1 for the short test campaign,
# CPUS (cores per Grace CPU, default 72), OUT (destination of collect).

set -euo pipefail

job=$1
rundir=$2
data=$rundir/data
id=${SLURM_JOB_ID:-local}
QUICK=${QUICK:-0}
CPUS=${CPUS:-72}

# --------------------------------------------------------------------- parameters

if [[ $QUICK == 1 ]]; then
    # a few minutes per job, on one node: tests the whole pipeline
    PROCS="1 2 4"
    THREADS="1 2 4"
    SWEEP="64 128 256 512x512"
    CPU_SWEEP="$SWEEP"
    WEAK=256x256         # gpu-weak: block per process
    WEAK_LARGE=512x512   # gpu-weak-large
    STRONG=512x512       # gpu-strong: global grid
    STRONG_SMALL=256x256 # gpu-strong-small
    SWEEP_3D="32 64 128"
    CPU_SWEEP_3D="$SWEEP_3D"
    WEAK_3D=64x64x64     # gpu-weak-3d: block per process
    STRONG_3D=128x64x64  # gpu-strong-3d: global grid
    TIMING=(--nt=2 --time=0.5)
else
    PROCS="1 2 4 8 16"
    # powers of two up to the cores of one Grace CPU, and all its cores
    THREADS=$(printf '%s\n' 1 2 4 8 16 32 64 128 "$CPUS" | awk -v c="$CPUS" '$1 <= c' | sort -nu | xargs)
    SWEEP="64 128 256 512 1024 2048 4096 8192 16384 4096x4096 8192x8192 16384x16384"
    CPU_SWEEP="64 128 256 512 1024 2048 4096 8192 4096x4096"
    WEAK=4096x4096
    WEAK_LARGE=8192x8192
    STRONG=16384x16384
    STRONG_SMALL=4096x4096
    # in 3D `nx` is nx x nx/2 x nx/2; 256x256x256 has the cells of 4096x4096
    SWEEP_3D="32 64 128 256 512 256x256x256 512x512x512"
    CPU_SWEEP_3D="32 64 128 256 256x256x256"
    WEAK_3D=256x256x256
    STRONG_3D=512x256x256
    TIMING=()
fi

# the 3D jobs (names ending in -3d) run the 3D solver on the 3D grids
if [[ $job == *-3d ]]; then
    DIM=(--3d)
    SWEEP=$SWEEP_3D
    CPU_SWEEP=$CPU_SWEEP_3D
    WEAK=$WEAK_3D
    STRONG=$STRONG_3D
else
    DIM=()
fi

# variants of the solver (VARIANTS in scripts/benchmark_common.jl). One process has no halo
# exchange, and with the Threads backend sync_kernels has no effect either, so the CPU runs
# only the fusion variants (with the largest thread count; the others run the default).
GPU_VARIANTS=default,sync,no-hide,no-event,igg-halo,no-fuse-update,no-fuse,none
GPU_SINGLE_VARIANTS=default,sync,no-fuse-update,no-fuse,none
CPU_VARIANTS=default,no-fuse-update,no-fuse

# --------------------------------------------------------------------- helpers

# jl "SRUN OPTIONS" JULIA ARGS...: Julia in the uenv, in the project of the repository
jl() {
    local opts=$1
    shift
    # shellcheck disable=SC2086 # the options are split on purpose
    srun $opts --uenv julia/26.3:v1 --view=juliaup julia --project=. "$@"
}

# the backend the package was precompiled with must be the one of the job
check_backend() {
    jl "--ntasks=1" -e '
        using CutCellNavierStokes
        CutCellNavierStokes.BACKEND == ARGS[1] ||
            error("backend $(CutCellNavierStokes.BACKEND), expected $(ARGS[1]): did prep fail?")
        ' "$1"
}

nodes_for() { echo $((($1 + 3) / 4)); } # 4 GPUs or Grace CPUs per node

# one process with all cores of one Grace CPU; the threads stay on these cores
CPU_ONE="--ntasks=1 --cpus-per-task=$CPUS --cpu-bind=cores"

echo "===== job $job ($id) in $(pwd), commit $(git rev-parse --short=12 HEAD)"
date

# --------------------------------------------------------------------- jobs

case "$job" in
prep-cpu | prep-gpu)
    if [[ $job == prep-cpu ]]; then backend=Threads; else backend=CUDA; fi
    echo "===== backend $backend"
    jl "--ntasks=1" -e '
        using Pkg
        Pkg.instantiate()
        using Preferences
        # the package is the active project: this writes its LocalPreferences.toml
        set_preferences!(Base.UUID("a08bacd5-59da-4a83-8db7-f043cda67e67"), "backend" => ARGS[1]; force = true)
        ' "$backend"
    jl "--ntasks=1" -e '
        using Pkg
        Pkg.precompile()
        using CutCellNavierStokes
        println(CutCellNavierStokes.backend_info())
        ' "$backend"
    check_backend "$backend"
    ;;

cpu-sweep | cpu-sweep-3d)
    check_backend Threads
    for n in $THREADS; do
        echo "===== $n threads"
        if ((n == ${THREADS##* })); then variants=$CPU_VARIANTS; else variants=default; fi
        if [[ $job == cpu-sweep ]]; then
            # shellcheck disable=SC2086
            jl "$CPU_ONE" --threads="$n",0 scripts/benchmark_memcopy.jl $CPU_SWEEP \
                --out="$data/cpu-memcopy.$id.txt"
        fi
        # shellcheck disable=SC2086
        jl "$CPU_ONE" --threads="$n",0 scripts/benchmark.jl "${DIM[@]}" $CPU_SWEEP \
            "${TIMING[@]}" --variants=$variants --out="$data/$job.$id.txt"
    done
    ;;

gpu-single | gpu-single-3d)
    check_backend CUDA
    if [[ $job == gpu-single ]]; then
        # shellcheck disable=SC2086
        jl "--ntasks=1" scripts/benchmark_memcopy.jl $SWEEP --out="$data/gpu-memcopy.$id.txt"
    fi
    # shellcheck disable=SC2086
    jl "--ntasks=1" scripts/benchmark.jl "${DIM[@]}" $SWEEP "${TIMING[@]}" \
        --variants=$GPU_SINGLE_VARIANTS --out="$data/${job/single/sweep}.$id.txt"
    ;;

gpu-weak | gpu-weak-large | gpu-strong | gpu-strong-small | gpu-weak-3d | gpu-strong-3d)
    check_backend CUDA
    export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
    export IGG_CUDAAWARE_MPI=1         # halo exchange from device memory
    case "$job" in
    gpu-weak | gpu-weak-3d) size=("$WEAK") ;;
    gpu-weak-large) size=("$WEAK_LARGE") ;;
    gpu-strong | gpu-strong-3d) size=(--global "$STRONG") ;;
    gpu-strong-small) size=(--global "$STRONG_SMALL") ;;
    esac
    for n in $PROCS; do
        echo "===== $n processes"
        jl "--nodes=$(nodes_for "$n") --ntasks=$n" scripts/benchmark_scaling.jl "${DIM[@]}" \
            "${size[@]}" "${TIMING[@]}" --variants=$GPU_VARIANTS --out="$data/$job.$id.txt"
    done
    ;;

collect)
    out=${OUT:?OUT must name the destination}
    mkdir -p "$out/docs/benchmarks" "$out/results"
    shopt -s nullglob
    for exp in cpu-memcopy cpu-sweep gpu-memcopy gpu-sweep gpu-weak gpu-weak-large gpu-strong \
        gpu-strong-small cpu-sweep-3d gpu-sweep-3d gpu-weak-3d gpu-strong-3d; do
        files=("$data/$exp".*.txt)
        if ((${#files[@]} == 0)); then
            echo "no data for $exp"
            continue
        fi
        cat "${files[@]}" >"$out/docs/benchmarks/$exp.txt"
        echo "$exp: ${#files[@]} job(s)"
    done
    jl "--ntasks=1" scripts/plot_benchmark.jl --data="$out/docs/benchmarks" \
        --results="$out/results" --summary="$out/docs/benchmarks/summary.md" || status=$?
    # the preferences of before the campaign (saved by scripts/benchmark_daint.sh)
    if [[ -f $rundir/LocalPreferences.toml.orig ]]; then
        cp "$rundir/LocalPreferences.toml.orig" LocalPreferences.toml
    elif [[ -f $rundir/LocalPreferences.toml.none ]]; then
        rm -f LocalPreferences.toml
    fi
    echo "LocalPreferences.toml restored"
    exit "${status:-0}"
    ;;

*)
    echo "unknown job $job" >&2
    exit 1
    ;;
esac
date
