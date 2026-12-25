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
from experiments.v2.compare_v2 import analyze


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
            for policy in ['load','rla','v2']:
                yield f'{name}-{k}-{policy}', [(i/10000,None,(0,i%7+2,5,[],i)) for i in range(n)]


class Pipeline(unittest.TestCase):
    def test_replay_and_compare(self):
        fake = types.SimpleNamespace(ClientSession=Fake,ClientTimeout=Fake,TCPConnector=Fake)
        with patch.dict('sys.modules', {'aiohttp':fake}):
            from experiments.v2.replay_v2 import main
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
                    from routing.rla import Model
                    args.model=Model([(1,8,9)])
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

class Residual(unittest.IsolatedAsyncioTestCase):
    def test_cut_and_median(self):
        from routing.rla import Model
        m=Model([(0,128,3)]*50+[(1,128,100)]*51+[(1,1024,9)]*500+[(2214,128,2)]*900)
        self.assertEqual(len(m.all),601)
        self.assertEqual(m.remaining(128,0),100)
        self.assertEqual(m.remaining(128,32),68)
        self.assertEqual(m.remaining(128,100),1)

    def test_limits(self):
        from routing.rla import choose
        self.assertEqual(choose([7,8,8,8,8],[100,1,1,1,1],0),0)
        self.assertEqual(choose([2,3,4,4,4],[100,50,1,1,1],0),1)

    async def test_stream(self):
        from routing.rla import Model,Router
        r=Router('rla',Model([(1,128,10)]*60+[(2,128,200)]*50))
        r.reserve(0,128)
        self.assertEqual(r.work[0],10)
        r.progress(0,12)
        self.assertEqual(r.work[0],188)
        async def fail():raise TimeoutError
        with self.assertRaises(TimeoutError):await r.decode(0,fail())
        self.assertFalse(any(r.work+r.d) or r.live)

    def test_strict(self):
        from routing.rla import strict
        self.assertEqual(strict([2,3,4,4,4],[100,50,1,1,1],0),0)
        self.assertEqual(strict([8,8,9,8,9],[90,40,5,40,1],2),3)
        self.assertEqual(strict([2,2,2,2,2],[5]*5,4),4)

    def test_live_progress(self):
        from routing.rla import Router,Model
        r=Router('v2',Model([(1,128,10)]*60+[(2,128,200)]*50))
        for i in range(5): r.reserve(i,128)
        r.progress(0,12)
        _,d,s=r.reserve(5,128)
        self.assertEqual((d,s['base_d']),(4,3))

    def test_conditional_median_and_fallback(self):
        from routing.rla import Model
        # A 128-token prompt shares a bucket with 255, but not with 256.
        rows = [(0, 128, 10)] * 60 + [(0, 255, 20)] * 25 + [(0, 255, 40)] * 25
        rows += [(0, 256, 100)] * 100
        model = Model(rows)
        self.assertEqual(model.remaining(128, 10), 20)  # 50 survivors, median 30
        rows.pop(60)
        self.assertEqual(Model(rows).remaining(128, 10), 90)  # 49, use global median
