"""Validate the two complete directed matrices. Write CSVs and an offline HTML report."""
import sys,json,csv,statistics,itertools,html
from pathlib import Path
root=Path(sys.argv[1])
pci=json.loads((root/'pci.json').read_text())
assert len(set(pci))==8
rows=list(csv.DictReader((root/'links.csv').open()))
links={(i,j) for i in range(8) for j in range(8) if i!=j}
mat={m:{(int(r['src']),int(r['dst'])):float(r['GBps']) for r in rows if r['mode']==m} for m in ['solo','four']}
assert len(rows)==112 and all(set(a)==links for a in mat.values()) and all(r['ok']=='1' and float(r['GBps'])>0 for r in rows)
solo,four=mat.values()
ratios=[four[k]/solo[k] for k in links]
agg=[]
for r in range(14):
 pairs=[x for x in rows if x['mode']=='four' and int(x['round'])==r]
 assert len(pairs)==4 and len({x[k] for x in pairs for k in ('src','dst')})==8
 agg.append(float(pairs[0]['aggregate_GBps']))
def stats(v):
 return [round(x,3) for x in (min(v),statistics.median(v),max(v))]
summary={'solo':stats(solo.values()),'four':stats(four.values()),'four_total':stats(agg),'retention':stats(ratios)}
print(summary)
(root/'stats.json').write_text(json.dumps(summary,indent=2))
doc="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>TopoPD | 8 卡 HIP IPC</title>
<style>body{font:16px/1.65 system-ui;color:#112f41;background:#f3f6f7;margin:4% auto;max-width:1000px;padding:0 18px}section{overflow:auto;background:white;padding:1.25em;margin:1em 0;border-radius:14px}h1,h2{line-height:1.3}table{width:100%;border-spacing:3px;text-align:center;font-variant-numeric:tabular-nums}td,th{padding:8px;border-radius:4px}small{color:#486575}b{color:#116963}code{font-size:14px}</style>
<small>TopoPD &nbsp; / &nbsp; HIP IPC &nbsp; / &nbsp; 32 MiB</small><h1>八卡通信带宽实测</h1>"""
doc+=f"<p>作业 {html.escape(root.name)} · 行为发送卡，列为接收卡。两张表使用相同色阶，颜色越深，带宽越高。单位为十进制 GB/s。</p>"
doc+=f"<p>四对并发时，每条链路相对单独传输的带宽保留率中位数为 <b>{statistics.median(ratios):.1%}</b>，14 轮聚合带宽中位数为 <b>{statistics.median(agg):.1f} GB/s</b>。</p>"
lo,hi=min(min(v.values()) for v in mat.values()),max(max(v.values()) for v in mat.values())
for name,label in [('solo','单对传输'),('four','四对并发')]:
 d=mat[name]
 doc+=f'<section><h2>{label}</h2><p>最小值、中位数、最大值为 {stats(d.values())} GB/s。</p><table><tr><th>源 ↓ / 目标 →</th>'+''.join(f'<th>{i}</th>' for i in range(8))+'</tr>'
 with (root/(name+'.csv')).open('w') as f:
  w=csv.writer(f);w.writerow(['src/dst']+list(range(8)))
  for i in range(8):
   w.writerow([i]+[d.get((i,j),'') for j in range(8)])
   doc+=f'<tr><th>{i}</th>'
   for j in range(8):
    if i==j:doc+='<td>—</td>';continue
    v=d[i,j];z=(v-lo)/max(hi-lo,.001)
    color='white' if z>.55 else '#112f41'
    doc+=f'<td style="background:hsl(177,57%,{94-66*z:.1f}%);color:{color}">{v:.1f}</td>'
   doc+='</tr>'
 doc+='</table></section>'
doc+='<section><h2>测量口径</h2><p>8 个独立进程，逐方向核验 32 MiB 接收内容。每次预热 3 次，再测 40 次，使用单次拷贝与同步的中位耗时。四对并发按最早开始到最晚结束计算聚合带宽。每个方向只测一种并发组合，结果不代表所有竞争情况，也不是模型吞吐。</p><code>'+html.escape(' · '.join(f'{i} {x}' for i,x in enumerate(pci)))+'</code></section></html>'
(root/'topology.html').write_text(doc)
