import csv,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
import sys
root=Path(sys.argv[1])
def save(name,rows):
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
groups=defaultdict(list)
for r in csv.DictReader((root/'requests.csv').open()):
 x={k:float(r[k]) for k in ('sent','first','last','p_response_ms')}
 x.update({k:int(r[k]) for k in ('i','input','output','d','base_d')})
 x['end']=x['sent']+x['p_response_ms']/1000
 x['before']=json.loads(r['d_before'])
 groups[r['stage']].append(x)
assert len(groups)==18 and sum(map(len,groups.values()))==2430
for w in ['prefill','toolagent']:
 assert len({tuple((x['i'],x['input'],x['output']) for x in g) for tag,g in groups.items() if tag.startswith(w)})==1
lengths=[x['output'] for x in groups['toolagent-1-load']]
train,test=lengths[:60],lengths[60:]
land=[]
for k in [0,8,16,32,64,128,256]:
 a=[v-k for v in train if v>k];b=[v-k for v in test if v>k]
 naive=max(0,st.median(train)-k);pred=st.median(a)
 mae=lambda p:st.mean(abs(v-p) for v in b)
 land.append(dict(generated=k,train=len(a),test=len(b),naive_remaining=naive,conditional_remaining=pred,actual_median=st.median(b),naive_mae=mae(naive),conditional_mae=mae(pred)))
save('length.csv',land)
# Product-limit conditional survival. Events use only already finished streams.
def survival(obs,age,h):
 prob=1
 for u in sorted(set(t for t,done in obs if done and age<t<=age+h)):
  risk=sum(t>=u for t,_ in obs)
  if risk<5:break
  prob*=1-sum(t==u and done for t,done in obs)/risk
 return prob
events=[];summary=[]
for tag,g in groups.items():
 w,rep,policy=tag.split('-')
 g.sort(key=lambda x:x['sent'])
 for i,x in enumerate(g):
  now=x['sent'];past=g[:i];base=x['base_d']-3
  live=[y for y in past if y['last']>now]
  def counts(a):return [sum(y['d']==j for y in a) for j in range(3,8)]
  c=counts(live)
  assert x['before'][base]==min(x['before'])
  obs=[(min(now,y['last'])-y['first'],y['last']<=now) for y in past if y['first']<=now]
  known=[y['end']-y['sent'] for y in past if y['end']<=now]
  h=st.median(known) if known else 0
  score=[0.]*5
  for y in live:
   score[y['d']-3]+=1 if y['first']>now else survival(obs,now-y['first'],h)
  choices=[j for j in range(5) if x['before'][j]==min(x['before'])]
  pick=lambda js:min(js,key=lambda j:(round(score[j],8),(j-base)%5))
  tie=pick(choices);free=pick(range(5))
  for label,t,alltraffic in [('P',x['end'],False),('P_all',x['end'],True),('first',x['first'],False)]:
   future=counts([y for y in (g if alltraffic else live) if y is not x and y['sent']<t<y['last']])
   best=min(future);gap=future[base]-best
   events.append(dict(stage=tag,clock=label,i=x['i'],snapshot_ok=int(c==x['before']),base=base+3,tie=tie+3,free=free+3,
    predicted_s=h,actual_s=t-now,abs_err_s=abs(h-(t-now)),base_gap=gap,not_min=int(gap>0),
    tie_oracle_gap=min(future[j] for j in choices)-best,tie_gap=future[tie]-best,free_gap=future[free]-best,
    tie_change=int(tie!=base),free_change=int(free!=base),tie_win=int(future[tie]<future[base]),tie_loss=int(future[tie]>future[base]),
    avoid8=int(future[base]>=8>best),tie8=int(future[tie]>=8>best),free8=int(future[free]>=8>best),
    future=future))
for tag in groups:
 for label in ['P','P_all','first']:
  a=[v for v in events if v['stage']==tag and v['clock']==label]
  summary.append(dict(stage=tag,clock=label,n=len(a),**{k:round(st.mean(v[k] for v in a),6) for k in list(a[0])[7:-1]},mismatch=sum(not v['snapshot_ok'] for v in a)))
save('decisions.csv',events);save('stages.csv',summary)
for w in ['toolagent','prefill']:
 for label in ['P','P_all','first']:
  a=[v for v in events if v['stage'].startswith(w) and v['stage'].endswith('load') and v['clock']==label]
  print(w,label,len(a),sum(not v['snapshot_ok'] for v in a),{k:round(sum(v[k] for v in a),3) for k in list(a[0])[7:-1]})
from benchmarks.traces import specs
trace=[(round(t*1000),i,o) for t,i,o,*_ in specs('toolagent') if min(i,o)>0 and i+o<=16384]
trace.sort(key=lambda x:x[0])
assert [v[2] for v in trace[:150]]==lengths
cut=trace[int(.6*len(trace))][0]
prior=[v for v in trace if v[0]<cut]
later=[v for v in trace if v[0]>=cut]
print(len(trace),cut,len(prior),len(later))
table=[]
for k in (0,8,16,32,64,128,256):
 a=[o-k for t,i,o in prior if o>k]
 b=[(i,o-k) for t,i,o in later if o>k]
 median=st.median(a)
 fixed=st.median(o for _,_,o in prior)
 bins=defaultdict(list)
 for t,i,o in prior:
  if o>k:bins[int(math.log2(i))].append(o-k)
 est={j:st.median(v) for j,v in bins.items() if len(v)>=50}
 def err(f):return round(st.mean(abs(y-f(i)) for i,y in b),3)
 table.append(dict(generated=k,train=len(a),test=len(b),median_remaining=median,actual_median=st.median(y for _,y in b),fixed_mae=err(lambda i:fixed),subtract_mae=err(lambda i:max(fixed-k,0)),conditional_mae=err(lambda i:median),input_bin_mae=err(lambda i:est.get(int(math.log2(i)),median))))
save('validation.csv',table)
