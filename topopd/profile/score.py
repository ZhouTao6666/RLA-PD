from pathlib import Path
import sys,csv,statistics,math
root=Path(sys.argv[1])
allrows=list(csv.DictReader((root/'ranking.csv').open()))
def select(pb,db):
 rows=[r for r in allrows if int(r['P_batch'])==pb and int(r['D_batch'])==db]
 sets={r['dataset'] for r in rows}
 if len(sets)!=6:return []
 out=[]
 for p in range(2,7):
  ratios=[]
  for name in sorted(sets):
   g=[r for r in rows if r['dataset']==name]
   assert len(g)==5 and {int(x['P']) for x in g}==set(range(2,7))
   assert all(int(x['P'])+int(x['D'])==8 for x in g)
   assert [float(x['req_s']) for x in g]==sorted([float(x['req_s']) for x in g],reverse=True)
   best=float(g[0]['req_s'])
   ratios.append(float(next(x for x in g if int(x['P'])==p)['req_s'])/best)
  out.append((statistics.geometric_mean(ratios),p,min(ratios),ratios.count(1)))
 return sorted(out,reverse=True)
with (root/'scores.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('P_batch D_batch rank P D relative_geomean worst_case wins'.split())
 for pb in [1,4,8]:
  for db in [1,4,8,16,32,64]:
   for rank,(score,p,low,wins) in enumerate(select(pb,db),1):
    w.writerow([pb,db,rank,p,8-p,round(score,6),round(low,6),wins])
    if (pb,db)==(1,8):print(rank,f'{p}P{8-p}D',round(score,4),round(low,4),wins)
assert select(1,8)
