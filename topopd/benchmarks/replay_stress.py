import asyncio,aiohttp,json,math,random,time
from pathlib import Path
from routing.rla import Router
from benchmarks.traces import tokens
clock=time.monotonic
async def main(a,series,route,procs,urls,boots):
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360),connector=aiohttp.TCPConnector(limit=1400,force_close=True)) as client:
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
  async def post(card,body,stream,idx=None):
   async with client.post(urls[card]+'/generate',json=body) as r:
    if r.status!=200:raise RuntimeError((card,r.status,(await r.text())[:400]))
    if not stream:
     obj=await r.json()
     if 'error' in obj:raise RuntimeError(obj['error'])
     return clock()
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
      if idx is not None:router.progress(idx,count)
    if not count:raise RuntimeError('empty stream')
    return first,last,count
  async def request(i,r,pair,due):
   snapshot={}
   body=dict(input_ids=prepared[i] if prepared else tokens(r),sampling_params=dict(temperature=0,max_new_tokens=r[2],ignore_eos=True),stream=True)
   await asyncio.sleep(max(0,due-clock()))
   sent=clock()
   if pair is None:
    pref,dec,snapshot=router.reserve(i,r[1])
   else:pref,dec=pair
   if pref is not None:
    body.update(bootstrap_host='127.0.0.1',bootstrap_port=boots[pref],bootstrap_room=random.randrange(1,2**53))
    pp=dict(body,stream=False,sampling_params=dict(body['sampling_params'],max_new_tokens=1))
    ops=[post(pref,pp,False),post(dec,body,True,i if pair is None else None)]
    if pair is None:ops=[router.track(pref,r[1],ops[0]),router.decode(i,ops[1])]
    pend,ret=await asyncio.gather(*ops,return_exceptions=True)
    for card,value in zip((pref,dec),(pend,ret)):
     if isinstance(value,BaseException):print("FAILED LEG",i,card,pref,dec,body["bootstrap_room"],repr(value))
    for value in (pend,ret):
     if isinstance(value,BaseException):raise value
   else:ret=await post(dec,body,True)
   first,last,n=ret
   if n!=r[2]:raise ValueError((i,n,r[2]))
   return dict(**snapshot,due=due,sent=sent,first=first,last=last,p_response_ms=1000*(pend-sent),i=i,p=pref,d=dec,input=r[1],output=n,delay_ms=(sent-due)*1000,ttft_ms=(first-sent)*1000,tpot_ms=(last-first)*1000/(n-1) if n>1 else None,e2e_ms=(last-sent)*1000)
  prepared=[]
  for i in range(8):await request(i,(0,128,8,[],100000+i),(i%a.p,a.p+i%(8-a.p)) if a.p else route(i),clock())
  for i in range(3):await request(i,(0,8192,16,[],200000+i),route(i),clock())
  print('warmup done')
  for stage,(tag,plan) in enumerate(series()):
   router=Router(tag.split('-')[-1],a.model)
   folder=Path(tag);folder.mkdir(exist_ok=True)
   prepared=[tokens(r) for _,_,r in plan]
   # Disjoint first-token ranges prevent cross-stage cache hits.
   for ids in prepared:ids[0]=31000+stage*6400+ids[0]%6400
   print('BEGIN',tag,time.time())
   offsets={i:Path(f'card{i}.log').stat().st_size for i in range(8)}
   results=[];errors=[]
   start_time=clock()
   with open(folder/'requests.jsonl','w',buffering=1) as log:
    async def measure(i,dt,pair,r):
     try:rec=await request(i,r,pair,start_time+dt);results.append(rec)
     except Exception as e:
      rec=dict(i=i,due=start_time+dt,input=r[1],output=r[2],error=repr(e));errors.append(rec);print(rec)
     print(json.dumps(rec),file=log)
    await asyncio.gather(*(measure(i,*args) for i,args in enumerate(plan)))
   elapsed=clock()-start_time
   assert not any(router.p+router.d+router.work) and not router.live and router.updates>=len(results)
   good=sum(r['ttft_ms']<=a.ttft_ms and (r['tpot_ms'] is None or r['tpot_ms']<=a.tpot_ms) for r in results)
   summary=dict(updates=router.updates,tag=tag,n=len(results),failed=len(errors),seconds=elapsed,goodput_rps=good/elapsed,output_tps=sum(r['output'] for r in results)/elapsed)
   for col in ('ttft_ms','tpot_ms','e2e_ms','delay_ms','p_response_ms'):
    v=sorted(r[col] for r in results if r[col]!=None)
    if v:summary[col]={str(q):v[math.ceil(len(v)*q/100)-1] for q in (50,95,99)}
   print('RESULT',summary);(folder/'summary.json').write_text(json.dumps(summary,indent=2))
   for i,pos in offsets.items():
    with open(f'card{i}.log','rb') as f:
     f.seek(pos)
     (folder/f'card{i}.txt').write_bytes(b''.join(x for x in f if b'Decode batch' in x or b'Prefill batch' in x))
   print('END',tag,time.time())
   if not results or any(p.poll() is not None for p in procs):raise RuntimeError('stage unavailable')
