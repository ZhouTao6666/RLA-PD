#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
mkdir -p runs
script=experiments/gateway/gateway.slurm
ids=$(mktemp runs/gateway-XXXXXX)
echo "Recording Slurm IDs in $ids"
submit_one() {
    local rep="$1" job
    shift
    job=$(sbatch --parsable "$@") || return 1
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || return 1
    echo "$rep $job" >> "$ids"
    echo "rep$rep $job" >&2
    echo "$job"
}
a=$(submit_one 1 "$script" 1)
b=$(submit_one 2 --dependency="afterok:$a" --kill-on-invalid-dep=yes "$script" 2)
c=$(submit_one 3 --dependency="afterok:$b" --kill-on-invalid-dep=yes "$script" 3 "$a" "$b")
echo "Summary after success: runs/$c/routing-6rps.csv"
