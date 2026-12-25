from pathlib import Path
import csv,json,random,datetime,statistics,math,hashlib
DATA=Path(__file__).resolve().parents[1]/'data'
def specs(name):
 if name.startswith('azure_'):
  filename=DATA/('AzureLLMInferenceTrace_'+name[6:]+'.csv')
  rows=[]
  with filename.open(newline='') as f:
   for i,d in enumerate(csv.DictReader(f)):
    rows.append((datetime.datetime.fromisoformat(d['TIMESTAMP'][:26]),int(d['ContextTokens']),int(d['GeneratedTokens']),[],i))
  rows.sort(key=lambda x:x[0])
  for t,a,b,h,i in rows:yield ((t-rows[0][0]).total_seconds(),a,b,h,i)
 elif name in ['conversation','toolagent','synthetic']:
  with (DATA/(name+'_trace.jsonl')).open() as f:
   for i,line in enumerate(f):
    row=json.loads(line)
    yield row['timestamp']/1000,row['input_length'],row['output_length'],row['hash_ids'],i
 else:
  with (DATA/(name+'.jsonl')).open() as f:
   for line in f:
    d=json.loads(line)
    yield d['arrival_s'],d['input_tokens'],d['output_tokens'],[],d['prompt_seed']
def generate():
 for name,weights in [('balanced',(0,1)),('prefill',(1,1)),('decode',(0,0)),('shift',None),('pilot',None)]:
  r=random.Random(42);t=0
  with (DATA/(name+'.jsonl')).open('w') as f:
   for i in range(600):
    t+=r.expovariate(1);u=r.random();seed=r.getrandbits(32)
    a,b=weights or [(0.7,0.9),(0.15,0.85),(0.1,0.3)][i//200]
    x,y=(8192,256) if u<a else (512,512) if u<b else (512,2048)
    if name=='pilot':x,y=[(128,32),(512,16),(1024,32),(256,64)][i%4]
    print(json.dumps(dict(id=i,arrival_s=t,input_tokens=x,output_tokens=y,prompt_seed=seed)),file=f)
def tokens(row):
 _,n,_,hashes,seed=row
 ids=[]
 for j in range((n+511)//512):
  key='block'+str(hashes[j]) if j<len(hashes) else f'private{seed}-{j}'
  ids.extend(random.Random(key).choices(range(1000,30000),k=min(512,n-len(ids))))
 return ids
if __name__=='__main__':
 generate()
 with (DATA/'summary.csv').open('w') as out:
  w=csv.writer(out);w.writerow('name n avg_in p50_in p95_in p99_in avg_out p50_out p95_out p99_out valid_16k valid_32k seconds'.split())
  for name in ('azure_code','azure_conv','conversation','toolagent','synthetic','balanced','prefill','decode','shift','pilot'):
   rows=list(specs(name));result=[name,len(rows)]
   for col in (1,2):
    v=sorted(r[col] for r in rows);result.extend([round(statistics.mean(v),1)]+[v[math.ceil(len(v)*q)-1] for q in (.5,.95,.99)])
   result.extend(sum(a>0 and b>0 and a+b<=lim for _,a,b,*_ in rows) for lim in (16384,32768))
   result.append(round(max(r[0] for r in rows)-min(r[0] for r in rows),2))
   print(*result);w.writerow(result)
