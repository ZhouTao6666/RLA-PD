#!/bin/bash
set -eu
mkdir -p runs
a=$(sbatch --parsable scripts/stress.slurm 1)
echo "rep1 $a"
b=$(sbatch --parsable --dependency=afterany:${a%%;*} scripts/stress.slurm 2)
echo "rep2 $b"
c=$(sbatch --parsable --dependency=afterany:${b%%;*} scripts/stress.slurm 3 "${a%%;*}" "${b%%;*}")
echo "rep3 $c"
