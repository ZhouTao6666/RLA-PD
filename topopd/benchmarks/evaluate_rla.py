from routing.rla import Model,CUT
import csv,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'/'v1'
from benchmarks.traces import specs
rows=[r[:3] for r in specs('toolagent') if min(r[1:3])>0 and sum(r[1:3])<=16384]
rows.sort(key=lambda x:x[0])
model=Model(rows)
assert len(model.all)==12633
test=[r for r in rows if r[0]>=CUT][:450]
with (root/'rla-validation.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['window','progress','n','fixed_mae','conditional_mae','rla_mae'])
 for label,part in [('all',test)]+[(i+1,test[i*150:(i+1)*150]) for i in range(3)]:
  for k in [0,16,32,64,128,256]:
   b=[(n,o-k) for t,n,o in part if o>k]
   fixed=statistics.median(model.all)
   conditional=statistics.median(o-k for o in model.all if o>k)
   def mae(fn):return round(statistics.mean(abs(v-fn(n)) for n,v in b),3)
   w.writerow([label,k,len(b),mae(lambda n:fixed),mae(lambda n:conditional),mae(lambda n:model.remaining(n,k))])
