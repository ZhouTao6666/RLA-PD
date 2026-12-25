#!/bin/bash
#SBATCH -J q8-profile
#SBATCH -N1
#SBATCH -n1
#SBATCH -c16
#SBATCH --gres=dcu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --mem=60G
#SBATCH -t 00:24:00
#SBATCH -o runs/profile-%j.log
set -e
source /etc/profile.d/modules.sh
module load apptainer/1.2.4
export MODEL_PATH="$(realpath ../../../models/Qwen3-8B)"
grep -q 'MODEL READY' profile/download.log
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/scratch/inductor APPTAINERENV_TRITON_CACHE_DIR=/scratch/triton APPTAINERENV_XDG_CACHE_HOME=/scratch/.cache APPTAINERENV_HF_HOME=/scratch/hf APPTAINERENV_HIP_VISIBLE_DEVICES=0
srun -n1 bash scripts/launch.sh profile/run.py
