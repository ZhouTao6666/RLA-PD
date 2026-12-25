#!/bin/bash
#SBATCH -J q8-rla
#SBATCH -N1
#SBATCH -n1
#SBATCH -c96
#SBATCH --gres=dcu:8
#SBATCH --mem=340G
#SBATCH -t 00:35:00
#SBATCH -o runs/q8-rla-%j.log
set -e
source /etc/profile.d/modules.sh
module load apptainer/1.2.4
export MODEL_PATH="$(realpath ../../../models/Qwen3-8B)"
test -s "$MODEL_PATH/model-00005-of-00005.safetensors"
echo "Qwen3-8B $MODEL_PATH"
srun -n1 bash scripts/launch.sh experiments/v1/run_rla.py --p 3 --context 16384
