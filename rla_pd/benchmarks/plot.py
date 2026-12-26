"""Render the README figures using the standard library."""
import argparse
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'results'


def plot_pressure():
    with (root / 'stress-means.csv').open() as f:
        rows = list(csv.DictReader(f))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 360" width="960" height="360" font-family="sans-serif" fill="#19354b" font-size="15">',
           '<rect width="960" height="360" rx="16" fill="#f5f8fc"/>',
           '<text x="32" y="35" font-weight="bold">ToolAgent  /  3P5D  ·  3 runs per rate</text>']
    styles = [('load','P/D Load-Aware','#435d86'),('rla','RLA-v1','#bc5313'),('v2','RLA-v2','#007966')]
    for j,(_,name,color) in enumerate(styles):
        x = (495, 681, 815)[j]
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


def plot_prompt_lengths():
    """Use the same time-ordered ToolAgent window as run_scale and run_stress."""
    from benchmarks.traces import specs
    from routing.rla import CUT

    rows = sorted(
        ((t, n) for t, n, out, *_ in specs('toolagent')
         if t >= CUT and min(n, out) > 0 and n + out <= 16384),
        key=lambda r: r[0],
    )[450:1050]
    if len(rows) != 600:
        raise ValueError('Expected the 600-request ToolAgent benchmark window')
    bins = [0] * 8
    for _, length in rows:
        bins[length // 2048] += 1

    labels = [f'{2*i}–{2*i+2}K' for i in range(len(bins))]
    summary = '，'.join(f'{label} 有 {n} 条' for label, n in zip(labels, bins))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 360" width="960" height="360" '
        'role="img" aria-labelledby="title desc" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif" '
        'font-size="16" fill="#19354b">',
        '<title id="title">ToolAgent 测试窗口的输入长度分布</title>',
        f'<desc id="desc">每组 2,048 个 token，包含下界，不含上界。{summary}。</desc>',
        '<rect width="960" height="360" rx="16" fill="#f5f8fc"/>',
        '<text x="32" y="40" font-size="22" font-weight="bold">ToolAgent 输入长度分布</text>',
        f'<text x="928" y="39" text-anchor="end" fill="#455d76">{len(rows)} 条请求　·　1K = 1,024 tokens</text>',
    ]
    base = 307
    for pct in range(0, 51, 10):
        y = base - pct * 4.4
        svg.append(f'<path d="M72 {y:g}H928" stroke="#d7e2eb"/>')
        svg.append(f'<text x="58" y="{y+5:g}" fill="#51677d" text-anchor="end">{pct}%</text>')

    for i, (label, count) in enumerate(zip(labels, bins)):
        x = 125.5 + i * 107
        share = count / len(rows)
        height = 440 * share
        top = base - height
        peak = count == max(bins)
        color = '#007966' if peak else '#516e96'
        ink = '#006456' if peak else '#19354b'
        svg.extend([
            f'<g text-anchor="middle" fill="{ink}">',
            f'<rect x="{x-39}" y="{top:.2f}" width="78" height="{height:.2f}" fill="{color}" rx="3"/>',
            f'<rect x="{x-36}" y="{top-46:.2f}" width="72" height="43" fill="#f5f8fc"/>',
            f'<text x="{x}" y="{top-30:.2f}" font-weight="bold" font-size="18">{share:.2%}</text>',
            f'<text x="{x}" y="{top-9:.2f}" font-size="15">{count} 条</text>',
            f'<text x="{x}" y="338" font-weight="bold">{label}</text>',
            '</g>',
        ])
    (root/'prompt-lengths.svg').write_text('\n'.join(svg+['</svg>'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt-lengths', action='store_true',
                        help='Plot the ToolAgent input lengths after running scripts/fetch.sh')
    if parser.parse_args().prompt_lengths:
        plot_prompt_lengths()
    else:
        plot_pressure()
