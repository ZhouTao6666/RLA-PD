#!/bin/bash
set -eu
mkdir -p runs
a=$(sbatch --parsable scripts/scale.slurm 1)
echo "rep1 $a"
b=$(sbatch --parsable --dependency=afterany:${a%%;*} scripts/scale.slurm 2)
echo "rep2 $b"
c=$(sbatch --parsable --dependency=afterany:${b%%;*} scripts/scale.slurm 3 "${a%%;*}" "${b%%;*}")
echo "rep3 $c"
