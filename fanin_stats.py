import csv,sys,statistics
from pathlib import Path
root=Path(sys.argv[1])
rows=list(csv.DictReader((root/'fanin.csv').open()))
assert len(rows)==528 and all(r['ok']=='1' for r in rows)
baseline={(r['src'],r['dst']):float(r['GBps']) for r in rows if r['mode']=='1'}
assert len(baseline)==48
with (root/'fanin_summary.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['senders','median_GBps_per_sender','median_GBps_per_group','median_retention'])
 for n in range(1,7):
  batch=[r for r in rows if int(r['mode'])==n]
  agg={};speeds=[];ratios=[]
  for r in batch:
   key=(r['dst'],r['round'] if n>1 else r['src'])
   agg[key]=float(r['aggregate_GBps'])
   speeds.append(float(r['GBps']))
   ratios.append(speeds[-1]/baseline[r['src'],r['dst']])
  assert len(agg)==(48 if n==1 else 24)
  line=[n]+[round(statistics.median(x),4) for x in [speeds,agg.values(),ratios]]
  w.writerow(line);print(*line)
