set -eu
umask 077
hostname
ids=${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:?}}
echo "DCU=$ids HIP=$HIP_VISIBLE_DEVICES"
export APPTAINERENV_PD_IDS="$ids" APPTAINERENV_PD_LOGICAL="$HIP_VISIBLE_DEVICES"
dir=$PWD/runs/$SLURM_JOB_ID
mkdir -p "$dir"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_OMP_NUM_THREADS=2
binds=(-B /opt/hyhal -B "$PWD:/src:ro")
case "$1" in
  profile/topo.py|profile/fanin.py) ;;  # Hardware probes do not load weights.
  *) binds+=(-B "${MODEL_PATH:-$HOME/models/Qwen3-0.6B}:/model:ro") ;;
esac
exec apptainer exec --cleanenv --home "$dir:/scratch" --pwd /scratch \
  "${binds[@]}" \
  ../../sglang.sif sh -c '
    # Keep the image libraries available to both the driver and its PCI probes.
    export PYTHONPATH="/src${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 -u "$@"
  ' rla_pd "/src/$1" "${@:2}"
