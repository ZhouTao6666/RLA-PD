"""Launch the official gateway or direct RR and time each request at the client."""
import asyncio
import csv
import json
import math
import os
import random
import signal
import socket
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from benchmarks.traces import tokens

clock = time.monotonic
POLICIES = ('gw_rr', 'gw_p2c', 'client_rr')
GATEWAY_POLICIES = {'gw_rr': 'round_robin', 'gw_p2c': 'power_of_two'}
HOST = '127.0.0.1'
_used = set()

def freeport():
    while True:
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
        if port not in _used:
            _used.add(port)
            return port

def launch_args(policy, urls, boots, port, metrics):
    name = GATEWAY_POLICIES[policy]
    args = [sys.executable,'-u','-m','sglang_router.launch_router',
            '--pd-disaggregation','--host',HOST,'--port',str(port),
            '--prometheus-host',HOST,'--prometheus-port',str(metrics),
            '--policy',name,'--prefill-policy',name,'--decode-policy',name,
            '--disable-retries','--request-timeout-secs','360',
            '--worker-startup-timeout-secs','100','--worker-startup-check-interval','1',
            '--health-check-endpoint','/v1/models','--shutdown-grace-period-secs','3',
            '--log-level','info']
    for url, b in zip(urls[:3],boots):
        args.extend(['--prefill',url,str(b)])
    for url in urls[3:]:
        args.extend(['--decode',url])
    return args

@asynccontextmanager
async def gateway(policy, urls, boots, client, folder, timeout=120):
    import aiohttp
    port, metrics = freeport(), freeport()
    url = f'http://{HOST}:{port}'
    args = launch_args(policy, urls, boots, port, metrics)
    (folder/'gateway-args.json').write_text(json.dumps(args,indent=2))
    env = dict(os.environ, NO_PROXY=HOST+',localhost', no_proxy=HOST+',localhost')
    log = folder/'gateway.log'
    with log.open('w') as out:
        proc = await asyncio.create_subprocess_exec(*args, stdout=out, stderr=out, env=env, start_new_session=True)
    try:
        deadline=time.monotonic()+timeout
        last=''
        while time.monotonic()<deadline:
            if proc.returncode is not None:
                raise RuntimeError(f'Gateway {policy} exited {proc.returncode}: {log.read_text()[-1200:]}')
            try:
                async with client.get(url+'/workers',timeout=3) as r:
                    last=await r.text()
                    if r.status != 200:
                        await asyncio.sleep(.3)
                        continue
                    workers=json.loads(last)['workers']
                    want={u:'prefill' if i<3 else 'decode' for i,u in enumerate(urls)}
                    found={w['url'].rstrip('/'):w['worker_type'] for w in workers if w['is_healthy']}
                    if len(workers)==8 and found==want:
                        (folder/'workers.json').write_text(last)
                        print('Gateway ready:',policy,url,flush=True)
                        break
            except (aiohttp.ClientError,asyncio.TimeoutError):
                pass
            await asyncio.sleep(.5)
        else:
            raise TimeoutError(f'Gateway worker registration {last[:500]} {log.read_text()[-1100:]}')
        yield url
        if proc.returncode is not None:
            raise RuntimeError(f'Gateway exited unexpectedly: {proc.returncode}')
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(),10)
            except asyncio.TimeoutError:
                os.killpg(proc.pid,signal.SIGKILL)
                await proc.wait()


async def post(client,url,body,stream):
    async with client.post(url+'/generate',json=body) as resp:
        if resp.status != 200:
            raise RuntimeError((resp.status,(await resp.text())[:350]))
        if not stream:
            obj=await resp.json()
            if 'error' in obj:
                raise RuntimeError(str(obj['error'])[:350])
            return clock()
        first=last=None
        count=0
        async for line in resp.content:
            if not line.startswith(b'data:'):
                continue
            raw=line[5:].strip()
            if raw==b'[DONE]':
                break
            if not raw:
                continue
            obj=json.loads(raw)
            if 'error' in obj:
                raise RuntimeError(str(obj['error'])[:350])
            current=obj['meta_info'].get('completion_tokens',0)
            if current>count:
                last=clock()
                first=first or last
                count=current
        if not count:
            raise ValueError('empty stream')
        return first,last,count

async def request(client,urls,boots,gw,i,ids,nout,due):
    body=dict(input_ids=ids,sampling_params=dict(temperature=0,max_new_tokens=nout,ignore_eos=True),stream=True)
    await asyncio.sleep(max(0,due-clock()))
    sent=clock()
    pair={}
    if gw is None:
        # C shares one bootstrap room between the two direct HTTP requests.
        p,d=i%3,3+(i%5)
        pair=dict(p=p,d=d)
        body.update(bootstrap_host='127.0.0.1',bootstrap_port=boots[p],bootstrap_room=random.randrange(1,2**53))
        pre=dict(body,stream=False,sampling_params=dict(body['sampling_params'],max_new_tokens=1))
        responses=await asyncio.gather(post(client,urls[p],pre,False), post(client,urls[d],body,True),return_exceptions=True)
        for val in responses:
            if isinstance(val,BaseException):
                raise val
        first,last,n=responses[1]
    else:
        first,last,n=await post(client,gw,body,True)
    if n!=nout:
        raise ValueError(f'expected {nout} generated tokens, received {n}')
    return dict(i=i,**pair,input=len(ids),output=n,due=due,sent=sent,first=first,last=last,
                delay_ms=1000*(sent-due),ttft_ms=1000*(first-sent),e2e_ms=1000*(last-sent),
                tpot_ms=1000*(last-first)/(n-1) if n>1 else None)

async def warmup(client,urls,boots,procs):
    import aiohttp
    pending=set(range(8))
    deadline=clock()+660
    while pending:
        for i,proc in enumerate(procs):
            if proc.poll() is not None:
                raise RuntimeError(f'card {i} exited')
            if i in pending:
                try:
                    async with client.get(urls[i]+'/v1/models',timeout=2) as resp:
                        if resp.status==200:
                            print('ready',i)
                            pending.remove(i)
                except (aiohttp.ClientError,asyncio.TimeoutError):
                    pass
        if clock()>deadline:
            raise TimeoutError(pending)
        if pending:
            await asyncio.sleep(2)
    for total,x,y,seed in [(8,128,8,100000),(3,8192,16,200000)]:
        for i in range(total):
            await request(client,urls,boots,None,i,tokens((0,x,y,[],seed+i)),y,clock())
    print('warmup done',flush=True)

@asynccontextmanager
async def route(policy,client,urls,boots,folder):
    if policy=='client_rr':
        yield None
    else:
        async with gateway(policy,urls,boots,client,folder) as gw:
            yield gw

def summarize(rep,policy,records,seconds):
    good=[r for r in records if 'error' not in r]
    if not good:
        raise RuntimeError(f'No successes for {policy}, see requests.jsonl')
    passed=sum(r['ttft_ms']<=1000 and (r['tpot_ms'] is None or r['tpot_ms']<=100) for r in good)
    row=dict(workload='tool6',rep=rep,policy=policy,n=len(records),failed=len(records)-len(good),
             seconds=seconds,passed=passed,goodput=passed/seconds,
             output_tps=sum(r['output'] for r in good)/seconds)
    for key in ('ttft','tpot','e2e','delay'):
        vals=sorted(r[key+'_ms'] for r in good if r[key+'_ms'] is not None)
        for q in (50,95,99):
            row[f'{key}{q}_ms']=vals[math.ceil(len(vals)*q/100)-1] if vals else None
    return row

async def replay(cfg,schedule,procs,urls,boots):
    import aiohttp
    rep=cfg['rep']
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360),
                                    connector=aiohttp.TCPConnector(limit=1400,force_close=True)) as client:
        await warmup(client,urls,boots,procs)
        with Path('trials.csv').open('x',newline='') as csvout:
            for k,policy in enumerate(cfg['order']):
                assert all(proc.poll() is None for proc in procs)
                folder=Path(f'tool6-{rep}-{policy}')
                folder.mkdir()
                prepared=[tokens(r) for _,r in schedule]
                # Give each arm a disjoint prefix namespace, as in replay_scale.
                for ids in prepared:
                    ids[0]=31000+k*6400+ids[0]%6400
                async with route(policy,client,urls,boots,folder) as gw:
                    print('BEGIN',folder,time.time(),flush=True)
                    records=[]
                    with (folder/'requests.jsonl').open('w',buffering=1) as log:
                        async def measure(i,dt,r):
                            try:
                                rec=await request(client,urls,boots,gw,i,prepared[i],r[2],start+dt)
                            except Exception as exc:
                                rec=dict(i=i,input=r[1],expected=r[2],error=repr(exc)[:500])
                                if len(records)<8: print('ERROR',rec,flush=True)
                            records.append(rec)
                            print(json.dumps(rec),file=log)
                        start=clock()
                        await asyncio.gather(*(measure(i,dt,r) for i,(dt,r) in enumerate(schedule)))
                        seconds=clock()-start
                    assert len(records)==len(schedule)
                    row=summarize(rep,policy,records,seconds)
                    (folder/'summary.json').write_text(json.dumps(row,indent=2))
                    if k==0:
                        writer=csv.DictWriter(csvout,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    csvout.flush()
                    print('RESULT',row,flush=True)
                    if gw:
                        async with client.get(gw+'/workers',timeout=6) as resp:
                            (folder/'workers-end.json').write_text(await resp.text())
                    if row['failed']:
                        raise RuntimeError(f'Incomplete run for {policy}: {row["failed"]} errors')
                    assert sum(r['output'] for r in records)==sum(r[2] for _,r in schedule)
                    assert all(proc.poll() is None for proc in procs)
                print('END',folder,time.time(),flush=True)
