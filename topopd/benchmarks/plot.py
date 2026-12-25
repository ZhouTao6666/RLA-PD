"""Render the README figure from the measured means, without extra dependencies."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'results'
with (root / 'stress-means.csv').open() as f:
    rows = list(csv.DictReader(f))
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 360" width="960" height="360" font-family="sans-serif" fill="#19354b" font-size="15">',
       '<rect width="960" height="360" rx="16" fill="#f5f8fc"/>',
       '<text x="32" y="35" font-weight="bold">ToolAgent  /  3P5D  ·  3 runs per rate</text>']
styles = [('load','PD-Aware','#435d86'),('rla','RLA-v1','#bc5313'),('v2','RLA-v2','#007966')]
for j,(_,name,color) in enumerate(styles):
    x = 547 + j*134
    svg.append(f'<circle cx="{x}" cy="29" r="5" fill="{color}"/><text x="{x+12}" y="35">{name}</text>')
for x,metric,title,top in [(70,'ttft95_ms','Time to first token · P95 (s)',40),(554,'goodput','SLO goodput (requests/s)',1.2)]:
    svg.append(f'<text x="{x}" y="77" font-size="18" font-weight="bold">{title}</text>')
    for i in range(5):
        y=288-46*i
        svg.append(f'<path d="M{x} {y}h352" stroke="#cfdae6"/><text x="{x-12}" y="{y+5}" text-anchor="end">{i*top/4:g}</text>')
        svg.append(f'<text x="{x+88*i}" y="312" text-anchor="middle">{2*i+2}</text>')
    svg.append(f'<text x="{x+176}" y="343" text-anchor="middle">Offered load (RPS)</text>')
    for j,(key,_,color) in enumerate(styles):
        series=[float(r[metric])/(1000 if metric=='ttft95_ms' else 1) for r in rows if r['policy']==key]
        pts=[(x+88*i,288-v/top*184) for i,v in enumerate(series)]
        line=' '.join(f'{u},{v:.2f}' for u,v in pts)
        dash=['6 4','3 3','none'][j]
        svg.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
        for u,v in pts:
            svg.append(f'<circle cx="{u}" cy="{v:.2f}" r="{6-j*1.6}" fill="{color}"/>')
(root/'pressure.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
