"""Offline integration test. No cluster, model, or measurements required."""
import asyncio
import contextlib
import io
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.cca.compare_cca import analyze


class Fake:
    status = 200

    def __init__(self, *args, **kwargs):
        self.count = kwargs.get('count')

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def get(self, *args, **kwargs):
        return self

    def post(self, url, json):
        return Fake(count=json['sampling_params']['max_new_tokens'])

    async def json(self):
        return {}

    @property
    def content(self):
        async def stream():
            for n in (1,self.count):
                yield b'data: '+json.dumps(dict(meta_info=dict(completion_tokens=n))).encode()
                await asyncio.sleep(0)
            yield b'data: [DONE]'
        return stream()


def series():
    for k in range(1,4):
        for name,n in [('prefill',120),('toolagent',150)]:
            for policy in ['rr','load','cca']:
                yield f'{name}-{k}-{policy}', [(i/10000,None,(0,i%7+2,5,[],i)) for i in range(n)]


class Pipeline(unittest.TestCase):
    def test_replay_and_compare(self):
        fake = types.SimpleNamespace(ClientSession=Fake,ClientTimeout=Fake,TCPConnector=Fake)
        with patch.dict('sys.modules', {'aiohttp':fake}):
            from experiments.cca.replay_cca import main
            args = types.SimpleNamespace(p=3,ttft_ms=1000,tpot_ms=100)
            proc = types.SimpleNamespace(poll=lambda:None)
            root = Path.cwd()
            with tempfile.TemporaryDirectory(dir=root) as tmp, contextlib.redirect_stdout(io.StringIO()):
                os.chdir(tmp)
                try:
                    for i in range(8):
                        Path(f'card{i}.log').touch()
                    cfg=dict(vars(args),d=5,pci=list(range(8)),stages=[(s,len(p),p[-1][0]) for s,p in series()])
                    Path('config.json').write_text(json.dumps(cfg))
                    asyncio.run(main(args,series,lambda i:(i%3,3+i%5),[proc]*8,['local']*8,list(range(8))))
                    analyze(Path.cwd())
                    self.assertEqual(len(Path('requests.csv').read_text().splitlines()),2431)
                    self.assertEqual(len(Path('trials.csv').read_text().splitlines()),19)
                    f = Path('prefill-1-load/requests.jsonl')
                    records = list(map(json.loads,f.read_text().splitlines()))
                    records[0]['p_before'][records[0]['p']] += 999
                    f.write_text(''.join(json.dumps(x)+'\n' for x in records))
                    with self.assertRaises(AssertionError):
                        analyze(Path.cwd())
                finally:
                    os.chdir(root)

if __name__=='__main__':
    unittest.main()

class Contention(unittest.TestCase):
    def test_choice(self):
        from routing.cca import Router, payload, cost
        r=Router('cca')
        for i in range(5):r.reserve(i,8192)
        self.assertEqual(r.d,[1]*5)
        r.release_kv(1)
        r.release_kv(1)
        self.assertEqual(r.reserve(5,8192)[1],4)
        self.assertEqual(payload(8192),1207959552)
        self.assertEqual(cost([100,200,0],0,100)[0],2)
        self.assertEqual(cost([100,200,0],2,100)[0],3)
        r.d=[0,1,1,1,1]
        self.assertEqual(r.reserve(6,8192)[1],3)
