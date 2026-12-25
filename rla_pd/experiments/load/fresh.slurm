#!/bin/bash
#SBATCH -J q8-fresh
#SBATCH -N1
#SBATCH -n1
#SBATCH -c96
#SBATCH --gres=dcu:8
#SBATCH --mem=340G
#SBATCH -t 00:30:00
#SBATCH -o runs/q8-fresh-%j.log
set -e
source /etc/profile.d/modules.sh
module load apptainer/1.2.4
export MODEL_PATH="$(realpath ../../../models/Qwen3-8B)"
test -s "$MODEL_PATH/model-00005-of-00005.safetensors"
echo "Qwen3-8B $MODEL_PATH"
srun -n1 bash scripts/launch.sh experiments/load/run_fresh.py --p 3 --context 16384
