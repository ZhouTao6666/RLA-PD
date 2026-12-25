#!/bin/bash
set -eu
mkdir -p data runs
for name in code conv conversation toolagent synthetic; do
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
sha256sum -c scripts/SHA256SUMS
python3 -m benchmarks.traces
