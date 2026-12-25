"""Audit paired trials from stage JSONL logs and compute nearest-rank quantiles."""
from routing.rla import choose
import csv
import json
import math
from pathlib import Path
import statistics
import sys


def save(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quant(rows, key, q=95):
    v = sorted(x[key] for x in rows if x[key] is not None)
    return v[math.ceil(q*len(v)/100)-1]


def analyze(root):
    cfg = json.loads((root/'config.json').read_text())
    assert len(set(cfg['pci'])) == 8 and (cfg['p'], cfg['d']) == (3,5)
    trials, plans, raw = [], {}, []
    for tag, n, span in cfg['stages']:
        name, k, policy = tag.split('-')
        folder = root/tag
        summary = json.loads((folder/'summary.json').read_text())
        rows = sorted(map(json.loads,(folder/'requests.jsonl').read_text().splitlines()), key=lambda x:x['i'])
        assert [x['i'] for x in rows] == list(range(n))
        assert summary['n']+summary['failed']==n and summary['n']>0
        start = rows[0]['due']
        plan = [(round(x['due']-start, 5),x['input'],x['output']) for x in rows]
        ref = plans.setdefault((name,k), plan)
        assert abs(span-plan[-1][0])<1e-4 and len(ref)==n
        assert all(abs(a[0]-b[0])<1e-4 and a[1:]==b[1:] for a,b in zip(ref,plan))
        for x in rows:
            raw.append(dict(stage=tag,**x))
        rows=[x for x in rows if 'error' not in x]
        assert len(rows)==summary['n']
        avoid_p, avoid_d, over, passed = 0,0,0,0
        for x in rows:
            p,d = x['p'],x['d']-3
            assert 0<=p<3 and 0<=d<5 and x['sent']<=x['first']<=x['last']
            a,b = x['p_before'],x['d_before']
            assert min(a+b)>=0
            avoid_p += a[p]>min(a)
            avoid_d += b[d]>min(b)
            over += b[d]>=8
            assert not avoid_p
            # Independently reconstruct the lexicographic choice from the dispatch snapshot.
            light=[j for j in range(5) if b[j]==min(b)]
            low=min(x['work'][j] for j in light)
            v2=next(j for j in [(x['cursor']+k)%5 for k in range(5)] if j in light and x['work'][j]==low)
            assert x['v2_d']==v2+3
            best=choose(b,x['work'],x['cursor'])
            base=min(range(5),key=lambda j:(b[j],(j-x['cursor'])%5))
            assert (base+3,best+3)==(x['base_d'],x['rla_d'])
            assert d=={'v2':v2,'load':base,'rla':best}[policy]
            passed += x['ttft_ms']<=cfg['ttft_ms'] and (x['tpot_ms'] is None or x['tpot_ms']<=cfg['tpot_ms'])
        seconds = summary['seconds']
        rate = sum(x['output'] for x in rows)/seconds
        assert abs(rate-summary['output_tps'])<1e-5
        assert abs(quant(rows,'ttft_ms')-summary['ttft_ms']['95'])<1e-5
        trials.append(dict(workload=name,rep=int(k),policy=policy,n=n,failed=summary['failed'],success_rate=len(rows)/n,
                           ttft95_ms=quant(rows,'ttft_ms'),ttft99_ms=quant(rows,'ttft_ms',99),output_tps=rate,
                           tpot95_ms=quant(rows,'tpot_ms'),ttft50_ms=quant(rows,'ttft_ms',50),
                           e2e95_ms=quant(rows,'e2e_ms'),p_response95_ms=quant(rows,'p_response_ms'),
                           delay95_ms=quant(rows,'delay_ms'),seconds=seconds,passed=passed,
                           goodput=passed/seconds,
                           changed_vs_base=sum(x['d']!=x['base_d'] for x in rows),
                           v2_vs_base=sum(x['v2_d']!=x['base_d'] for x in rows),
                           v2_vs_v1=sum(x['v2_d']!=x['rla_d'] for x in rows),
                           tied_min=sum(x['d_before'].count(min(x['d_before']))>1 for x in rows),
                           updates=summary['updates'],initial_mae=statistics.mean(abs(x['output']-x['estimate']) for x in rows),
                           p_nonmin=avoid_p,d_nonmin=avoid_d,
                           d_inflight_ge8=over,pairs=len({(x['p'],x['d']) for x in rows})))
    assert len(trials)==6 and len(raw)==3600
    assert {x['rep'] for x in trials}=={cfg['rep']}
    assert len(set(cfg['tool_ids']))==600
    assert {(x['workload'],x['policy']) for x in trials}=={(w,p) for w in ('tool8','tool10') for p in ('load','rla','v2')}
    for tag, n, span in cfg['stages']:
        w=tag.split('-')[0]
        assert n==(600 if w.startswith('tool') else 180)
        assert abs(span-(n-1)/int(w[4:]))<1e-5
    for k in ('tool8',):
        assert [r[1:] for r in plans[k,str(cfg['rep'])]]==[r[1:] for r in plans['tool10',str(cfg['rep'])]]
    for x in raw:x.setdefault('error','')
    raw.sort(key=lambda x:bool(x['error']))
    save(root/'requests.csv',raw)
    save(root/'trials.csv',trials)

def aggregate(roots):
    groups={}
    ids=None
    for root in roots:
        cfg=json.loads((root/'config.json').read_text())
        if ids is None:ids=cfg['tool_ids']
        assert ids==cfg['tool_ids']
        with (root/'trials.csv').open() as f:
            for row in csv.DictReader(f):
                key=row['workload'],row['policy'],int(row['rep'])
                assert key not in groups
                groups[key]=row
    assert len(groups)==18
    results=[]
    for name in ('tool8','tool10'):
        for policy,ref in [('v2','load'),('rla','load'),('v2','rla')]:
            for m in ['ttft95_ms','ttft99_ms','failed','success_rate','ttft50_ms','output_tps','tpot95_ms','e2e95_ms','goodput','passed','delay95_ms','d_nonmin']:
                a,b=[[float(groups[name,p,i][m]) for i in range(1,4)] for p in (ref,policy)]
                x,y=statistics.mean(a),statistics.mean(b)
                delta=[v-u for u,v in zip(a,b)]
                results.append(dict(workload=name,metric=m,policy=policy,ref=ref,ref_mean=x,mean=y,
                    change_pct=(y/x-1)*100 if x else '',delta1=delta[0],delta2=delta[1],delta3=delta[2],
                    delta_sd=statistics.stdev(delta),n_lower=sum(t<0 for t in delta)))
    save(roots[-1]/'comparison.csv',results)
    save(roots[-1]/'all_trials.csv',list(groups.values()))

if __name__=='__main__':
    if len(sys.argv)==2:analyze(Path(sys.argv[1]))
    elif len(sys.argv)==4:aggregate(list(map(Path,sys.argv[1:])))
    else:raise SystemExit('give one raw run or three audited runs')
