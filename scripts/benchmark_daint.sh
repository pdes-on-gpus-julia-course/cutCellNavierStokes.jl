#!/bin/bash
# All benchmarks of the 2D solver, or with `--3d` of the 3D solver, on daint, with one
# command on a login node, from the repository root:
#
#     scripts/benchmark_daint.sh [--3d] [--quick] [--repeats=N] [--jobs="..."] [--account=A]
#         [--rundir=DIR] [--no-copy] [--cpus=N] [--dry-run]
#
# The command submits the jobs of scripts/sbatch_daint_bench.sh and returns. The jobs run in
# this checkout, in the project of the repository, so leave the checkout alone until they
# have finished: a job reads the code when it starts, not when it is submitted. Every
# result records the commit it ran with (with "+changes" if tracked files were modified),
# so commit before submitting.
#
# The backend is a preference of the package, fixed when it is precompiled, so the CPU
# jobs run first and the GPU jobs after them:
#
# 1. `prep-cpu` sets the backend to Threads in LocalPreferences.toml, instantiates and
#    precompiles. Then the CPU job runs `--repeats` times (default 3), as separate jobs, so
#    that the spread between jobs and nodes shows in the results:
#
#        cpu-sweep                  1 node: one Grace CPU, grid sweep at 1 to 72 threads
#
# 2. When all CPU jobs have ended, `prep-gpu` sets the backend to CUDA and precompiles.
#    Then the GPU jobs run, again each `--repeats` times:
#
#        gpu-single                 1 node: one GH200
#        gpu-weak, gpu-weak-large,  4 nodes: up to 16 GH200, one MPI process each
#        gpu-strong, gpu-strong-small
#
#    The sizes, variants and process counts are at the top of scripts/sbatch_daint_bench.sh.
#
#    With `--3d` the jobs are those of the 3D solver instead, the same without memory copy
#    and with fewer scaling experiments:
#
#        cpu-sweep-3d               1 node: one Grace CPU, grid sweep at 1 to 72 threads
#        gpu-single-3d              1 node: one GH200
#        gpu-weak-3d, gpu-strong-3d 4 nodes: up to 16 GH200, one MPI process each
# 3. When all have ended, `collect` merges the raw data per experiment into
#    docs/benchmarks/<experiment>.txt of this repository, plots the figures of the
#    documentation into results/ and writes the tables docs/benchmarks/summary.md
#    (scripts/plot_benchmark.jl), the 2D and the 3D experiments found there. Experiments
#    without data in this campaign keep their files. With `--no-copy` the results go to
#    <rundir>/collected instead.
#    Finally it restores LocalPreferences.toml as it was before the campaign.
#
# While the campaign runs, the backend of the checkout is that of the current phase: Julia
# sessions started in it meanwhile use that backend and recompile the package.
#
# `--quick` runs a short campaign on one node (small grids, 1 to 4 processes or threads,
# 1 repeat), which takes some minutes per job, to test the pipeline; its results always go
# to <rundir>/collected. `--jobs` selects some of the benchmark jobs, 2D and 3D, e.g.
# --jobs="gpu-weak gpu-strong-3d". `--cpus` is the number of cores per Grace CPU (default
# 72). `--dry-run` prints the commands without running them.
#
# The run directory is bench-runs/<date>-<commit>[-3d] in the checkout (not committed) or
# DIR with --rundir=DIR. The logs are in <rundir>/logs/<job>.<jobid>.{o,e}, the raw data of
# each job in <rundir>/data. Monitor with `squeue --me`.

set -euo pipefail
shopt -s inherit_errexit # a failing command in $(...) stops the script too

JOBS_2D="cpu-sweep gpu-single gpu-weak gpu-weak-large gpu-strong gpu-strong-small"
JOBS_3D="cpu-sweep-3d gpu-single-3d gpu-weak-3d gpu-strong-3d"
ALL_JOBS="$JOBS_2D $JOBS_3D"

three_d=0
quick=0
repeats=
jobs=
account=pde-on-gpu-2026
rundir=
copy=1
cpus=72
dry=0
for a in "$@"; do
    case "$a" in
    --3d) three_d=1 ;;
    --quick) quick=1 ;;
    --repeats=*) repeats=${a#*=} ;;
    --jobs=*) jobs=${a#*=} ;;
    --account=*) account=${a#*=} ;;
    --rundir=*) rundir=${a#*=} ;;
    --no-copy) copy=0 ;;
    --cpus=*) cpus=${a#*=} ;;
    --dry-run) dry=1 ;;
    -h | --help)
        sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    *)
        echo "unknown option $a (see --help)" >&2
        exit 1
        ;;
    esac
done
if [[ $three_d == 1 ]]; then
    jobs=${jobs:-$JOBS_3D}
    dim_suffix=-3d
else
    jobs=${jobs:-$JOBS_2D}
    dim_suffix=
fi
if [[ $quick == 1 ]]; then
    suffix=$dim_suffix-quick
    repeats=${repeats:-1}
    big_nodes=1 # nodes of the multi-node jobs
else
    suffix=$dim_suffix
    repeats=${repeats:-3}
    big_nodes=4
fi
for j in $jobs; do
    [[ " $ALL_JOBS " == *" $j "* ]] || {
        echo "unknown job $j, use some of: $ALL_JOBS" >&2
        exit 1
    }
done

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse --short=12 HEAD)
if [[ -n $(git -C "$repo" status --porcelain --untracked-files=no) ]]; then
    echo "warning: uncommitted changes, the results will name commit $commit+changes" >&2
    commit=$commit+changes
fi
rundir=${rundir:-$repo/bench-runs/$(date +%Y%m%d-%H%M%S)-$commit$suffix}
if [[ $quick == 0 && $copy == 1 ]]; then out=$repo; else out=$rundir/collected; fi

run() {
    if [[ $dry == 1 ]]; then
        echo "+ $*" >&2
        echo "<jobid>"
    else
        "$@"
    fi
}

echo "commit $commit, run directory $rundir"
echo "results of collect go to $out"

run mkdir -p "$rundir/data" "$rundir/logs" >/dev/null

# submit NAME DEPENDENCY SBATCH-OPTIONS...: prints the job id
submit() {
    local name=$1 dep=$2
    shift 2
    local id
    id=$(run sbatch --parsable --account="$account" --job-name="cutcell-$name" \
        --output="$rundir/logs/$name.%j.o" --error="$rundir/logs/$name.%j.e" \
        --chdir="$repo" ${dep:+--dependency=$dep --kill-on-invalid-dep=yes} \
        --export=ALL,QUICK=$quick,CPUS=$cpus,OUT=$out "$@" \
        "$repo/scripts/sbatch_daint_bench.sh" "$name" "$rundir")
    id=${id%%;*} # without the cluster name
    if [[ $dry == 0 && ! $id =~ ^[0-9]+$ ]]; then
        echo "submitting $name failed (sbatch printed \"$id\")" >&2
        exit 1
    fi
    echo "$id"
}

# nodes and time limit of each job
limit() { if [[ $quick == 1 ]]; then echo 00:30:00; else echo "$1"; fi; }
CPU_NODE=(--ntasks-per-node=1 --cpus-per-task="$cpus")
GPU_NODES=(--ntasks-per-node=4 --gpus-per-task=1)

# the preferences of before the campaign, restored by collect
if [[ -f $repo/LocalPreferences.toml ]]; then
    run cp "$repo/LocalPreferences.toml" "$rundir/LocalPreferences.toml.orig" >/dev/null
else
    run touch "$rundir/LocalPreferences.toml.none" >/dev/null
fi

# submit the jobs of one phase (cpu or gpu) after the jobs in $1 (may be empty); sets
# `phase_ids` to their ids
phase_ids=()
submit_phase() {
    local after=$1 phase=$2
    phase_ids=()
    local selected=()
    for j in $jobs; do
        if [[ $j == "$phase"-* ]]; then selected+=("$j"); fi
    done
    ((${#selected[@]} > 0)) || return 0
    local prep
    prep=$(submit "prep-$phase" "${after:+afterany:$after}" --nodes=1 --ntasks=1 \
        --gpus-per-task=1 --time="$(limit 01:00:00)")
    echo "prep-$phase: $prep"
    phase_ids=("$prep")
    for r in $(seq "$repeats"); do
        for j in "${selected[@]}"; do
            case "$j" in
            cpu-sweep*) opts=(--nodes=1 "${CPU_NODE[@]}" --time="$(limit 02:30:00)") ;;
            gpu-single*) opts=(--nodes=1 --ntasks-per-node=1 --gpus-per-task=1 --time="$(limit 01:30:00)") ;;
            *) opts=(--nodes="$big_nodes" "${GPU_NODES[@]}" --time="$(limit 02:30:00)") ;;
            esac
            local id
            id=$(submit "$j" "afterok:$prep" "${opts[@]}")
            phase_ids+=("$id")
            echo "$j (repeat $r): $id"
        done
    done
}

# 1. CPU phase, 2. GPU phase after the end of the CPU phase
submit_phase "" cpu
cpu_ids=("${phase_ids[@]}")
submit_phase "$(IFS=:; echo "${cpu_ids[*]}")" gpu
gpu_ids=("${phase_ids[@]}")
ids=("${cpu_ids[@]}" "${gpu_ids[@]}")

# 3. collect, after all jobs, whether they succeeded or not
deps=$(IFS=:; echo "${ids[*]}")
collect=$(submit collect "afterany:$deps" --nodes=1 --ntasks=1 --gpus-per-task=1 --time="$(limit 00:30:00)")
echo "collect: $collect"

[[ $dry == 1 ]] || cat >"$rundir/README" <<EOF
benchmark campaign of CutCellNavierStokes, scripts/benchmark_daint.sh $*
commit $commit of $repo, submitted $(date)
CPU phase ${cpu_ids[*]}, GPU phase ${gpu_ids[*]}, collect $collect
results of collect: $out
EOF
echo "monitor with: squeue --me; logs in $rundir/logs"
