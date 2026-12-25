#!/bin/bash
#SBATCH -J fanin8
#SBATCH -N1
#SBATCH -n1
#SBATCH -c32
#SBATCH --gres=dcu:8
#SBATCH --mem=96G
#SBATCH -t 00:08:00
#SBATCH -o runs/fanin-%j.log
set -e
source /etc/profile.d/modules.sh
module load apptainer/1.2.4
srun -n1 bash scripts/launch.sh profile/fanin.py
