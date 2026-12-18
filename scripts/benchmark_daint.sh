#!/bin/bash
# Submits all benchmarks of the 2D solver, or with `--3d` the 3D solver, on daint, from a
# login node in the repository root:
#
#     scripts/benchmark_daint.sh [--3d] [--quick] [--repeats=N] [--jobs="..."] [--account=A]
#         [--rundir=DIR] [--no-copy] [--cpus=N] [--dry-run]
#
#     --quick       short test campaign on one node, results in <rundir>/collected
#     --repeats=N   separate jobs per benchmark (default 3, with --quick 1)
#     --jobs="..."  only these jobs, e.g. --jobs="gpu-weak gpu-strong-3d"
#     --rundir=DIR  logs and raw data (default bench-runs/<date>-<commit>[-3d])
#     --no-copy     collected results to <rundir>/collected instead of the repository
#     --cpus=N      cores per Grace CPU (default 72)
#     --dry-run     print the commands without submitting
#
# The jobs read the code of this checkout when they start, so commit first and leave the
# checkout alone until they have finished. Jobs and sizes: scripts/sbatch_daint_bench.sh;
# workflow: docs/src/daint.md.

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
