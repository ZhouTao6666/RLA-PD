from pathlib import Path
import csv,statistics,json,sys
src=Path(sys.argv[1])
dest=Path(sys.argv[2])
dest.mkdir(exist_ok=True)
if src.is_file():
 with src.open() as f: rows=list(csv.DictReader(f))
else:
 rows=[]
 if len(sys.argv)!=9:raise SystemExit('Supply six job directory names after output path')
 for j in sys.argv[3:]:
  root=src/str(j)
  cfg=json.loads((root/'config.json').read_text())
  if not rows:ids=cfg['tool_ids']
  assert ids==cfg['tool_ids']
  for x in csv.DictReader((root/'trials.csv').open()):
   if not x['workload'].startswith('tool'):continue
   assert int(x['n'])==600 and int(x['rep'])==cfg['rep']
   x.setdefault('failed','0')
   rows.append(dict(job=j,**x))
assert len(rows)==45
def save(name,items):
 with (dest/name).open('w',newline='') as f:
  w=csv.DictWriter(f,lineterminator='\n',fieldnames=list(dict.fromkeys(k for r in items for k in r)))
  w.writeheader();w.writerows(items)
save('stress-trials.csv',rows)
metrics=['ttft95_ms','output_tps','goodput','tpot95_ms','e2e95_ms','passed','failed','delay95_ms']
def values(rate,p,m):
 group=[x for x in rows if x['workload']=='tool'+str(rate) and x['policy']==p]
 assert [r['rep'] for r in group]==['1','2','3']
 return [float(r[m]) for r in group]
def avg(rate,p,m):return statistics.mean(values(rate,p,m))
totals=[]
for rate in [2,4,6,8,10]:
 for p in ['load','rla','v2']:
  r=dict(rate=rate,policy=p)
  for m in metrics:
   a=values(rate,p,m); b=values(rate,'load',m)
   r[m]=statistics.mean(a)
   r[m+'_pct_vs_PD']=(r[m]/statistics.mean(b)-1)*100 if sum(b) else ''
   r[m+'_lower']=sum(x<y for x,y in zip(a,b))
  totals.append(r)
  print(rate,p,*[round(r[k],3) for k in metrics])
save('stress-means.csv',totals)
h="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RLA-PD · 负载曲线</title>
<style>body{font:16px/1.6 system-ui;background:#f4f7fa;color:#1b3145;margin:3% auto;padding:0 4%;max-width:1080px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}article,div{background:white;border-radius:14px;padding:16px;overflow:auto}h2{font-size:18px;margin:0}table{font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap;width:100%;text-align:right}th,td{padding:7px;border-bottom:1px solid #e0e8ee}tr:nth-child(3n+1) td{background:#edf8f6}svg{width:100%}small{color:#47607a}</style>
<small>RLA-PD / 3P5D / Qwen3-8B FP16 / ToolAgent</small>
<h1>从 2 到 10 RPS 的路由压力测试</h1>
<p>每点为三次部署的均值。每组 600 条相同轨迹，保留突发到达，轮换策略顺序。横轴为目标平均请求速率。</p>"""
pol={'load':('P/D Load-Aware','#445575'),'rla':('RLA-v1','#bd5817'),'v2':('RLA-v2','#00766a')}
h+=''.join(f'<b style="color:{c}">● {n}　</b>' for n,c in pol.values())+'<section>'
for m,title,unit in [('ttft95_ms','首 token P95（秒）',1000),('output_tps','输出吞吐（token/s）',1),('goodput','SLO 达标吞吐（请求/s）',1),('e2e95_ms','端到端 P95（秒）',1000)]:
 top=max(r[m] for r in totals)*1.1 or 1
 h+=f'<article><h2>{title}</h2><svg viewBox="0 0 460 230" font-size="13">'
 for i in range(5):
  y=192-i*42
  h+=f'<path d="M55 {y}H440" stroke="#dde7ed"/><text x="50" y="{y+4}" text-anchor="end">{top*i/4/unit:.2f}</text><text x="{60+i*93}" y="216" text-anchor="middle">{2*i+2}</text>'
 for p,(name,c) in pol.items():
  pts=[(60+i*93,192-168*avg(2*i+2,p,m)/top) for i in range(5)]
  h+='<polyline fill="none" stroke="'+c+'" stroke-width="2.5" points="'+' '.join(f'{x},{y}' for x,y in pts)+'"/>'
  for i,(x,y) in enumerate(pts):
   h+=f'<circle cx="{x}" cy="{y}" r="4" fill="{c}"><title>{name} · {2*i+2} RPS · {avg(2*i+2,p,m)/unit:.3f}</title></circle>'
 h+='</svg></article>'
h+='</section><h3>分档结果</h3><div><table><tr><th>RPS</th><th>策略</th><th>TTFT P95 秒</th><th>输出 token/s</th><th>达标请求/s</th><th>TPOT P95 ms</th><th>端到端 P95 秒</th><th>失败总数</th></tr>'
for r in totals:
 h+=f'<tr><td>{r["rate"]}</td><td>{pol[r["policy"]][0]}</td>'+''.join(f'<td>{r[m]/(1000 if m in ["ttft95_ms","e2e95_ms"] else 1):.3f}</td>' for m in metrics[:5])+f'<td>{round(r["failed"]*3)}</td></tr>'
h+='</table></div><p>达标条件为 TTFT ≤ 1 秒，TPOT ≤ 100 毫秒（单 token 请求忽略 TPOT）。延迟仅统计成功请求。吞吐计入排空。各轮分别计算 P95 后取均值。2–6 与 8–10 RPS 分两批运行，跨档有节点差异，各档内配对比较更可靠。</p></html>'
(dest/'stress.html').write_text(h)
