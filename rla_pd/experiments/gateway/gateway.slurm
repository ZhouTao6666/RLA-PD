#!/bin/bash
#SBATCH -J q8-gateway
#SBATCH -N1
#SBATCH -n1
#SBATCH -c96
#SBATCH --gres=dcu:8
#SBATCH --mem=340G
#SBATCH -t 00:35:00
#SBATCH -o runs/q8-gateway-%j.log
set -e
source /etc/profile.d/modules.sh
module load apptainer/1.2.4
export MODEL_PATH="$(realpath ../../../models/Qwen3-8B)"
test -s "$MODEL_PATH/model-00005-of-00005.safetensors"
srun -n1 bash scripts/launch.sh experiments/gateway/run.py --rep "$1"
if [ "$1" = 3 ]; then
  apptainer exec --cleanenv -B "$PWD:/project" --pwd /project ../../sglang.sif \
      python3 -B -m experiments.gateway.report --gateway "runs/$2" "runs/$3" "runs/$SLURM_JOB_ID" \
      --output "runs/$SLURM_JOB_ID/routing-6rps.csv"
fi
