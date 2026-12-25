import asyncio,aiohttp,json,math,random,time
from pathlib import Path
from benchmarks.traces import tokens
clock=time.monotonic
async def main(a,plan,route,procs,urls,boots):
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180),connector=aiohttp.TCPConnector(limit=512)) as client:
  pending=set(range(8))
  for _ in range(330):
   for i,proc in enumerate(procs):
    if proc.poll() is not None:raise RuntimeError(f'card{i} exited')
    if i not in pending:continue
    try:
     async with client.get(urls[i]+'/v1/models',timeout=2) as r:
      if r.status==200:pending.remove(i);print('ready',i)
    except (aiohttp.ClientError,asyncio.TimeoutError):pass
   if not pending:break
   await asyncio.sleep(2)
  if pending:raise TimeoutError(pending)
  async def post(card,body,stream):
   async with client.post(urls[card]+'/generate',json=body) as r:
    if r.status!=200:raise RuntimeError((card,r.status,(await r.text())[:400]))
    if not stream:
     obj=await r.json()
     if 'error' in obj:raise RuntimeError(obj['error'])
     return
    first=None;count=0;last=None
    async for line in r.content:
     if not line.startswith(b'data:'):continue
     raw=line[5:].strip()
     if raw==b'[DONE]':break
     obj=json.loads(raw)
     if 'error' in obj:raise RuntimeError(obj['error'])
     meta=obj['meta_info']
     if meta.get('completion_tokens',0)>count:
      last=clock();first=first or last;count=meta['completion_tokens']
    if not count:raise RuntimeError('empty stream')
    return first,last,count
  async def request(i,r,pair,due):
   pref,dec=pair
   body=dict(input_ids=tokens(r),sampling_params=dict(temperature=0,max_new_tokens=r[2],ignore_eos=True),stream=True)
   await asyncio.sleep(max(0,due-clock()))
   sent=clock()
   if pref is not None:
    body.update(bootstrap_host='127.0.0.1',bootstrap_port=boots[pref],bootstrap_room=random.randrange(1,2**53))
    pp=dict(body,stream=False,sampling_params=dict(body['sampling_params'],max_new_tokens=1))
    _,ret=await asyncio.gather(post(pref,pp,False),post(dec,body,True))
   else:ret=await post(dec,body,True)
   first,last,n=ret
   if n!=r[2]:raise ValueError((i,n,r[2]))
   return dict(i=i,p=pref,d=dec,input=r[1],output=n,delay_ms=(sent-due)*1000,ttft_ms=(first-sent)*1000,tpot_ms=(last-first)*1000/(n-1) if n>1 else None,e2e_ms=(last-sent)*1000)
  for i in range(8):await request(i,(0,128,8,[],100000+i),(i%a.p,a.p+i%(8-a.p)) if a.p else route(i),clock())
  print('warmup done')
  results=[];errors=[]
  start_time=clock()
  with open('requests.jsonl','w',buffering=1) as log:
   async def measure(i,dt,pair,r):
    try:rec=await request(i,r,pair,start_time+dt);results.append(rec)
    except Exception as e:
     rec={'i':i,'error':repr(e)};errors.append(rec);print(rec)
    print(json.dumps(rec),file=log)
   await asyncio.gather(*(measure(i,*args) for i,args in enumerate(plan())))
  elapsed=clock()-start_time
  good=sum(r['ttft_ms']<=a.ttft_ms and (r['tpot_ms'] is None or r['tpot_ms']<=a.tpot_ms) for r in results)
  summary=dict(n=len(results),failed=len(errors),seconds=elapsed,goodput_rps=good/elapsed,output_tps=sum(r['output'] for r in results)/elapsed)
  for col in ('ttft_ms','tpot_ms','e2e_ms','delay_ms'):
   v=sorted(r[col] for r in results if r[col]!=None)
   if v:summary[col]={str(q):v[math.ceil(len(v)*q/100)-1] for q in (50,95,99)}
  print('RESULT',summary);Path('summary.json').write_text(json.dumps(summary,indent=2))
  if errors:raise RuntimeError('request errors')
