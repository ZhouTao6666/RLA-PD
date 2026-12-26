"""CPU-only loopback test with the real SGLang router and 8 fake endpoints."""
import asyncio, json, tempfile
from pathlib import Path
import logging, os, csv
from types import SimpleNamespace
from aiohttp import web
from experiments.gateway.replay import freeport, HOST, POLICIES, replay
logging.getLogger('aiohttp.server').setLevel(logging.CRITICAL)

async def main(root):
    urls=[f'http://{HOST}:{freeport()}' for _ in range(8)]
    boots=[freeport() for _ in urls]
    old=Path.cwd()
    log=[]
    seen=set()
    async def handler(r):
        i=urls.index('http://'+r.host)
        if r.method=='GET':
            if r.path not in seen:
                print('Worker GET', r.path)
                seen.add(r.path)
            if r.path=='/v1/models':
                return web.json_response(dict(object='list',data=[dict(id='/model',object='model',created=1,owned_by='sglang')]))
            if 'load' in r.path:
                return web.json_response([])
            return web.json_response(dict(model_path='/model',served_model_name='/model',model_id='/model',is_generation=True,disaggregation_mode='prefill' if i<3 else 'decode',disaggregation_bootstrap_port=boots[i]))
        assert r.path=='/generate'
        data=await r.json()
        log.append((i,data))
        length=data['sampling_params']['max_new_tokens']
        if data.get('stream'):
            body=''.join('data: '+json.dumps({'text':'ok','meta_info':{'completion_tokens':k}})+'\n\n' for k in (1,length))+'data: [DONE]\n\n'
            return web.Response(text=body,content_type='text/event-stream')
        return web.json_response(dict(text='ok',meta_info=dict(completion_tokens=1)))
    app=web.Application()
    app.router.add_route('*','/{tail:.*}',handler)
    runner=web.AppRunner(app,access_log=None)
    await runner.setup()
    try:
        for url in urls:
            await web.TCPSite(runner,HOST,int(url.rsplit(':',1)[1])).start()
        os.chdir(root)
        cfg=dict(rep=1,order=POLICIES)
        schedule=[(j*0.01,(0,128,4,[],j)) for j in range(15)]
        await replay(cfg,schedule,[SimpleNamespace(poll=lambda:None)]*8,urls,boots)
        groups={}
        for i,data in log:
            groups.setdefault(data['bootstrap_room'],[]).append((i,data))
        assert len(groups)==11+45
        pairs=[[],[],[]]
        for events in groups.values():
            (i,p),(d,q)=sorted(events)
            assert i<3<=d and p['bootstrap_port']==q['bootstrap_port']==boots[i]
            assert q['input_ids']==p['input_ids'] and q['sampling_params']['ignore_eos']
            if q['input_ids'][0]>=31000:
                pairs[(q['input_ids'][0]-31000)//6400].append((i,d))
        with open('trials.csv') as trials:
            rows=list(csv.DictReader(trials))
        assert len(rows)==3 and all(r['n']=='15' and r['failed']=='0' for r in rows)
        for name,legs in zip(POLICIES,pairs):
            assert len(legs)==15
            print('PASS',name,legs)
            if name.endswith('_rr'):
                assert set(sum(([p,d] for p,d in legs),[]))==set(range(8))
    finally:
        os.chdir(old)
        await runner.cleanup()

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        try: asyncio.run(main(Path(tmp)))
        except Exception:
            for log in Path(tmp).glob('*/gateway.log'):
                print(log.read_text()[-1650:])
            raise
