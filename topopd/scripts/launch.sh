set -eu
umask 077
hostname
ids=${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:?}}
echo "DCU=$ids HIP=$HIP_VISIBLE_DEVICES"
export APPTAINERENV_PD_IDS="$ids" APPTAINERENV_PD_LOGICAL="$HIP_VISIBLE_DEVICES"
dir=$PWD/runs/$SLURM_JOB_ID
mkdir -p "$dir"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_OMP_NUM_THREADS=2
exec apptainer exec --cleanenv --home "$dir:/scratch" --pwd /scratch \
  -B /opt/hyhal -B "$PWD:/src:ro" -B "${MODEL_PATH:-$HOME/models/Qwen3-0.6B}:/model:ro" \
  ../../sglang.sif sh -c '
    # Keep the image libraries available to both the driver and its PCI probes.
    export PYTHONPATH="/src${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 -u "$@"
  ' topopd "/src/$1" "${@:2}"
