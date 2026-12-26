#!/bin/bash
set -euo pipefail
if [[ "$#" == 0 ]]; then
  names=(code conv conversation toolagent synthetic)
elif [[ "$#" == 1 && "${1:-}" == --toolagent ]]; then
  names=(toolagent)
else
  echo "Usage: bash scripts/fetch.sh [--toolagent]" >&2
  exit 2
fi
check_sha256() {
  if command -v sha256sum >/dev/null; then
    sha256sum -c -
  else
    shasum -a 256 -c -
  fi
}
mkdir -p data runs
for name in "${names[@]}"; do
 case $name in
 code|conv) src=Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_$name.csv;;
 *) src=kvcache-ai/Mooncake/main/FAST25-release/traces/${name}_trace.jsonl;;
 esac
 file=data/${src##*/}
 if ! test -s "$file"; then
  curl -fsSL --retry 5 --retry-all-errors --max-time 180 "https://raw.githubusercontent.com/$src" -o "$file.part"
  mv "$file.part" "$file"
 fi
done
if [[ "$#" == 1 ]]; then
  grep '  data/toolagent_trace\.jsonl$' scripts/SHA256SUMS | check_sha256
  # run_scale also replays a fixed-length synthetic workload.
  python3 -c 'from benchmarks.traces import generate; generate()'
else
  check_sha256 < scripts/SHA256SUMS
  python3 -m benchmarks.traces
fi
