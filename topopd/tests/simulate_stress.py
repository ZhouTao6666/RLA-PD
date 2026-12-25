import tempfile,csv,sys,os,json,asyncio,contextlib,io,types
from unittest.mock import patch
from pathlib import Path
from tests.test_v2 import Fake
from benchmarks.compare_stress import analyze,aggregate
from benchmarks import traces
source=Path.cwd()
with tempfile.TemporaryDirectory(dir=source) as temp:
 roots=[]
 mock=types.SimpleNamespace(ClientSession=Fake,ClientTimeout=Fake,TCPConnector=Fake)
 with patch.dict('sys.modules',{'aiohttp':mock}):
  from benchmarks.replay_stress import main
  for rep in (1,2,3):
   root=Path(temp)/str(rep)
   root.mkdir()
   roots.append(root)
   os.chdir(root)
   try:
    traces.DATA=root
    traces.generate()
    with open('toolagent_trace.jsonl','w') as out:
     for j in range(12633+1100):
      t=j*100 if j<12633 else 2214000+(j-12633)*120
      print(json.dumps(dict(timestamp=t,input_length=500+j%300,output_length=1+j%90,hash_ids=[])),file=out)
    ctx={'__name__':'__main__'}
    with patch.object(sys,'argv',['run_stress.py','--p','3','--context','16384','--rep',str(rep)]):
     exec((source/'benchmarks/run_stress.py').read_text().split('if a.dry_run:')[0],ctx)
    stages=list(ctx['series']())
    print(rep,[(t,len(p),round(p[-1][0],2)) for t,p in stages])
    cfg=dict(p=3,d=5,rep=rep,tool_ids=[r[4] for r in ctx['tool']],pci=list(range(8)),ttft_ms=1000,tpot_ms=100,stages=[(t,len(p),p[-1][0]) for t,p in stages])
    Path('config.json').write_text(json.dumps(cfg))
    for i in range(8):Path(f'card{i}.log').touch()
    proc=types.SimpleNamespace(poll=lambda:None)
    with contextlib.redirect_stdout(io.StringIO()),patch('benchmarks.replay_stress.tokens',lambda r:[1234]):
     from time import monotonic
     real_sleep=asyncio.sleep
     with patch('benchmarks.replay_stress.clock',monotonic),patch('benchmarks.replay_stress.asyncio.sleep',lambda x:real_sleep(0)):
      asyncio.run(main(ctx['a'],ctx['series'],ctx['route'],[proc]*8,['test']*8,list(range(8))))
     analyze(root)
   finally:os.chdir(source)
 aggregate(roots)
 with (roots[-1]/'all_trials.csv').open() as trials:
  assert len(list(csv.DictReader(trials)))==18
 print('PASS 10800')
