#!/bin/bash
set -eu
mkdir -p runs
a=$(sbatch --parsable scale.slurm 1)
echo "rep1 $a"
b=$(sbatch --parsable --dependency=afterany:${a%%;*} scale.slurm 2)
echo "rep2 $b"
c=$(sbatch --parsable --dependency=afterany:${b%%;*} scale.slurm 3 "${a%%;*}" "${b%%;*}")
echo "rep3 $c"
