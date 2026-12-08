#!/bin/bash -l
#SBATCH --uenv-passthrough=ignore # allow submitting from inside a uenv session; srun below loads its own uenv

# One job of the benchmark campaign of the 2D solver on daint. scripts/benchmark_daint.sh
# submits it, with the nodes, tasks, time limit and log files of each job; it is not meant
# to be submitted by hand:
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
#     cpu-single        one Grace CPU, all its cores: memory copy (cpu-memcopy) and grid
#                       sweep (cpu-sweep)
#     cpu-threads       one Grace CPU, 1 to 72 threads: strong scaling on a fixed grid
#                       (cpu-threads-strong), weak scaling with a fixed band of rows per
#                       thread (cpu-threads-weak)
#     cpu-weak          MPI, one process per Grace CPU, 1 to 16: weak scaling (cpu-weak)
#     cpu-strong        the same, strong scaling (cpu-strong)
#     gpu-single        one GH200: memory copy (gpu-memcopy) and grid sweep (gpu-sweep)
#     gpu-weak          MPI, one process per GPU, 1 to 16: weak scaling, 4096x4096 per GPU
#     gpu-weak-large    the same with 8192x8192 per GPU
#     gpu-strong        strong scaling, 16384x16384
#     gpu-strong-small  strong scaling, 4096x4096 (blocks down to 1024x1024)
#     collect           merge the raw data of all jobs per experiment into
#                       <out>/docs/benchmarks/<experiment>.txt and plot them into
#                       <out>/results (scripts/plot_benchmark.jl), then restore the
#                       LocalPreferences.toml of before the campaign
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
    CPU_STRONG=512x512   # cpu-threads-strong, global grid
    CPU_WEAK_NX=512      # cpu-threads-weak, grid CPU_WEAK_NX x (CPU_WEAK_NY * threads)
    CPU_WEAK_NY=64
    WEAK=256x256         # cpu-weak, gpu-weak: block per process
    WEAK_LARGE=512x512   # gpu-weak-large
    STRONG=512x512       # cpu-strong, gpu-strong: global grid
    STRONG_SMALL=256x256 # gpu-strong-small
    TIMING=(--nt=2 --time=0.5)
else
    PROCS="1 2 4 8 16"
    THREADS="1 2 4 8 16 32 64 $CPUS"
    SWEEP="64 128 256 512 1024 2048 4096 8192 16384 4096x4096 8192x8192 16384x16384"
    CPU_SWEEP="64 128 256 512 1024 2048 4096 8192 4096x4096 8192x8192"
    CPU_STRONG=4096x4096
    CPU_WEAK_NX=4096
    CPU_WEAK_NY=512
    WEAK=4096x4096
    WEAK_LARGE=8192x8192
    STRONG=16384x16384
    STRONG_SMALL=4096x4096
    TIMING=()
fi

# variants of the solver (VARIANTS in scripts/benchmark_common.jl). With the Threads
# backend, sync_kernels, hide_comm and event_wait have no effect, so the CPU runs only the
# variants that change something there.
GPU_VARIANTS=default,sync,no-hide,no-event,igg-halo,no-fuse-update,no-fuse,none
GPU_SINGLE_VARIANTS=default,sync,no-fuse-update,no-fuse,none # one GPU: no halo exchange
CPU_VARIANTS=default,igg-halo,no-fuse-update,no-fuse
CPU_SINGLE_VARIANTS=default,no-fuse-update,no-fuse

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

cpu-single)
    check_backend Threads
    # shellcheck disable=SC2086
    jl "$CPU_ONE" --threads="$CPUS",0 scripts/benchmark_memcopy.jl $CPU_SWEEP \
        --out="$data/cpu-memcopy.$id.txt"
    # shellcheck disable=SC2086
    jl "$CPU_ONE" --threads="$CPUS",0 scripts/benchmark.jl $CPU_SWEEP "${TIMING[@]}" \
        --variants=$CPU_SINGLE_VARIANTS --out="$data/cpu-sweep.$id.txt"
    ;;

cpu-threads)
    check_backend Threads
    for n in $THREADS; do
        echo "===== $n threads"
        jl "$CPU_ONE" --threads="$n",0 scripts/benchmark.jl "$CPU_STRONG" "${TIMING[@]}" \
            --out="$data/cpu-threads-strong.$id.txt"
        jl "$CPU_ONE" --threads="$n",0 scripts/benchmark.jl \
            "${CPU_WEAK_NX}x$((CPU_WEAK_NY * n))" "${TIMING[@]}" \
            --out="$data/cpu-threads-weak.$id.txt"
    done
    ;;

cpu-weak | cpu-strong)
    check_backend Threads
    if [[ $job == cpu-weak ]]; then size=("$WEAK"); else size=(--global "$STRONG"); fi
    for n in $PROCS; do
        echo "===== $n processes"
        jl "--nodes=$(nodes_for "$n") --ntasks=$n --cpus-per-task=$CPUS --cpu-bind=cores" \
            --threads="$CPUS",0 scripts/benchmark_scaling.jl "${size[@]}" \
            "${TIMING[@]}" --variants=$CPU_VARIANTS --out="$data/$job.$id.txt"
    done
    ;;

gpu-single)
    check_backend CUDA
    # shellcheck disable=SC2086
    jl "--ntasks=1" scripts/benchmark_memcopy.jl $SWEEP --out="$data/gpu-memcopy.$id.txt"
    # shellcheck disable=SC2086
    jl "--ntasks=1" scripts/benchmark.jl $SWEEP "${TIMING[@]}" \
        --variants=$GPU_SINGLE_VARIANTS --out="$data/gpu-sweep.$id.txt"
    ;;

gpu-weak | gpu-weak-large | gpu-strong | gpu-strong-small)
    check_backend CUDA
    export MPICH_GPU_SUPPORT_ENABLED=1 # CUDA-aware MPI
    export IGG_CUDAAWARE_MPI=1         # halo exchange from device memory
    case "$job" in
    gpu-weak) size=("$WEAK") ;;
    gpu-weak-large) size=("$WEAK_LARGE") ;;
    gpu-strong) size=(--global "$STRONG") ;;
    gpu-strong-small) size=(--global "$STRONG_SMALL") ;;
    esac
    for n in $PROCS; do
        echo "===== $n processes"
        jl "--nodes=$(nodes_for "$n") --ntasks=$n" scripts/benchmark_scaling.jl "${size[@]}" \
            "${TIMING[@]}" --variants=$GPU_VARIANTS --out="$data/$job.$id.txt"
    done
    ;;

collect)
    out=${OUT:?OUT must name the destination}
    mkdir -p "$out/docs/benchmarks" "$out/results"
    shopt -s nullglob
    for exp in cpu-memcopy cpu-sweep cpu-threads-strong cpu-threads-weak cpu-weak cpu-strong \
        gpu-memcopy gpu-sweep gpu-weak gpu-weak-large gpu-strong gpu-strong-small; do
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
