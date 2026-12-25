import csv,json
from collections import Counter
from routing.rla import strict,choose
with open('results/v2/v2-prior.csv') as f:
 groups={}
 for stage,b,w,base,old,c in csv.reader(f):
  b,w=json.loads(b),json.loads(w)
  base,old,c=int(base)-3,int(old)-3,int(c)
  assert choose(b,w,c)==old
  new=strict(b,w,c)
  assert b[new]==min(b)
  g=groups.setdefault(stage,Counter())
  g.update(n=1,vs_v1=int(new!=old),vs_load=int(new!=base),neither=int(new not in (old,base)))
 for tag,g in groups.items(): print(tag,g)
 for w in ['toolagent','prefill']:print(w,sum((g for tag,g in groups.items() if tag.startswith(w)),Counter()))
