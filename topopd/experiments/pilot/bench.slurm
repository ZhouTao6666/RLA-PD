#!/bin/bash
#SBATCH -J pd-bench
#SBATCH -N1
#SBATCH -n1
#SBATCH -c96
#SBATCH --gres=dcu:8
#SBATCH --mem=340G
#SBATCH -t 00:24:00
#SBATCH -o runs/bench-%j.log
set -e
source /etc/profile.d/modules.sh
module load apptainer/1.2.4
srun -n1 bash scripts/launch.sh experiments/pilot/bench.py "$@"
