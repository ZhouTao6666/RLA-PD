"""Steady-state capacity estimates for independent, balanced TP1 workers."""
from pathlib import Path
import argparse,csv,sys,statistics,math,json,bisect
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.traces import specs
ap=argparse.ArgumentParser()
ap.add_argument('root',type=Path)
ap.add_argument('--limit',type=int,default=16384)
ap.add_argument('--fan',type=Path,default=Path('results/fanin/fanin_summary.csv'))
args=ap.parse_args();root=args.root
assert 0<args.limit<=16384
grid={}
for row in csv.DictReader((root/'calibration.csv').open()):
 b=int(row['batch']);x=int(row['input'])
 grid.setdefault(b,{})[x]=(float(row['prefill_ms'])/b,float(row['step_ms'])/b)
band=[0]+[float(r['median_GBps_per_group']) for r in csv.DictReader(args.fan.open())]
kv=147456
def interp(batch,x,col):
 table=grid[batch];xs=sorted(table)
 i=min(len(xs)-1,max(1,bisect.bisect_left(xs,x)))
 lo,hi=xs[i-1:i+1]
 if x<=xs[0]:return table[xs[0]][col]
 if x>xs[-1]:return table[hi][col]*x/hi
 return table[lo][col]+(table[hi][col]-table[lo][col])*(x-lo)/(hi-lo)
def calc(p,pt,dt,byte):
 d=8-p;q,r=divmod(p,d)
 # distribute simultaneous writes as evenly as possible among destinations
 capacity=(d-r)*band[q]+r*band[q+1]
 caps={'P':p*1000/pt,'D':d*1000/dt if dt else math.inf,'KV':capacity*1e9/byte}
 return min(caps.values()),min(caps,key=caps.get),caps
loads=['balanced','prefill','decode','shift','azure_conv','toolagent']
choices=list(range(2,7))
with (root/'ranking.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('dataset P_batch D_batch kept total P_ms D_ms mean_KV_MiB rank P D req_s bottleneck P_cap D_cap KV_cap'.split())
 for name in loads:
  raw=list(specs(name))
  rows=[(x,y) for _,x,y,*_ in raw if min(x,y)>0 and x+y<=args.limit]
  if not rows:continue
  byte=statistics.mean(((x+63)//64)*64*kv for x,y in rows)
  max_context=max(x+(y-1)/2 for x,y in rows)
  for pb in [1,4,8]:
   if pb not in grid or max(grid[pb])*1.05<max(x for x,y in rows):continue
   pt=statistics.mean(interp(pb,x,0) for x,y in rows)
   for db in sorted(grid):
    if max(grid[db])*1.05<max_context:continue
    dt=statistics.mean((y-1)*interp(db,x+(y-1)/2-16,1) for x,y in rows)
    rank=sorted(((p,*calc(p,pt,dt,byte)) for p in choices),key=lambda z:-z[1])
    if pb==1 and db==8:print(name,len(rows),round(pt,2),round(dt,2),[(p,round(v,3),k) for p,v,k,_ in rank])
    for i,(p,v,k,caps) in enumerate(rank,1):
     w.writerow([name,pb,db,len(rows),len(raw),round(pt,6),round(dt,6),round(byte/2**20,4),i,p,8-p,round(v,6),k]+[round(x,6) for x in caps.values()])
