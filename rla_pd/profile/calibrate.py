"""Aggregate SGLang one_batch timings. Run from the rla_pd directory."""
from pathlib import Path
import json,statistics,csv,sys,collections
root=Path(sys.argv[1])
hw=json.loads((root/'hardware.json').read_text())
peak=max(v['median'] for k,v in hw.items() if k.startswith('gemm'))
bw=max(v['median'] for k,v in hw.items() if k.startswith('copy'))
kv=36*2*8*128*2
embed=151936*4096
weights=16381470720-2*embed
by=collections.defaultdict(list)
for line in (root/'samples.jsonl').read_text().splitlines():
 r=json.loads(line);by[r['batch_size'],r['input_len']].append(r)
with (root/'calibration.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('batch input prefill_ms step_ms prefill_tok_s decode_tok_s gemm_equiv_TF roofline_P_ms hbm_equiv_GBs roofline_D_ms prefill_range_pct step_range_pct'.split())
 for (b,s),samples in sorted(by.items()):
  if len(samples)<4:continue
  trials=samples[-3:]
  pf=[r['prefill_latency']*1000 for r in trials]
  steps=[r['median_decode_latency']*1000 for r in trials]
  p,d=map(statistics.median,[pf,steps])
  # Dense Qwen3, causal attention triangle, one LM head projection per request.
  flops=b*((weights-2*embed)*s+2*36*4096*s*s+2*embed)
  traffic=weights+(s+16)*b*kv
  vals=[p,d,b*s*1000/p,b*1000/d,flops/(p*1e9),flops/(peak*1e9),traffic/(d*1e6),traffic/(bw*1e6),100*(max(pf)-min(pf))/p,100*(max(steps)-min(steps))/d]
  w.writerow([b,s]+[round(x,6) for x in vals])
print('groups',len(by),'peak proxy TFLOPS',peak,'copy GB/s',bw)
