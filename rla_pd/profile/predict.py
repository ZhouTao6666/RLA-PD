"""Steady-state capacity estimates for independent, balanced TP1 workers."""
import argparse
import bisect
import csv
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.traces import specs
from routing.rla import CUT

LOADS = ('balanced', 'prefill', 'decode', 'shift', 'azure_conv', 'toolagent')
KV_BYTES = 147456
SPLITS = range(2, 7)


def read_calibration(root, fan):
    grid = {}
    with (root / 'calibration.csv').open() as f:
        for row in csv.DictReader(f):
            b, x = int(row['batch']), int(row['input'])
            grid.setdefault(b, {})[x] = (float(row['prefill_ms']) / b, float(row['step_ms']) / b)
    with fan.open() as f:
        band = {int(r['senders']): float(r['median_GBps_per_group']) for r in csv.DictReader(f)}
    band[0] = 0
    return grid, band


def interp(table, x, col):
    xs = sorted(table)
    i = min(len(xs) - 1, max(1, bisect.bisect_left(xs, x)))
    lo, hi = xs[i-1:i+1]
    if x <= xs[0]:
        return table[xs[0]][col]
    if x > xs[-1]:
        return table[hi][col] * x / hi
    return table[lo][col] + (table[hi][col] - table[lo][col]) * (x - lo) / (hi - lo)


def capacity(p, pt, dt, kv_bytes, band):
    # Distribute simultaneous writes as evenly as possible among destinations.
    d = 8 - p
    q, r = divmod(p, d)
    bandwidth = (d - r) * band[q] + r * band[q + 1]
    caps = {'P': p * 1000 / pt, 'D': d * 1000 / dt if dt else math.inf,
            'KV': bandwidth * 1e9 / kv_bytes}
    return p, min(caps.values()), min(caps, key=caps.get), caps


def rankings(rows, grid, band, p_batches=(1, 4, 8), d_batches=None):
    """Share interpolation, coverage checks and throughput limits across windows."""
    if not rows:
        return
    kv_bytes = statistics.mean(((x + 63) // 64) * 64 * KV_BYTES for x, y in rows)
    max_input = max(x for x, y in rows)
    max_context = max(x + (y - 1) / 2 for x, y in rows)
    for pb in p_batches:
        if pb not in grid or max(grid[pb]) * 1.05 < max_input:
            continue
        pt = statistics.mean(interp(grid[pb], x, 0) for x, y in rows)
        for db in (sorted(grid) if d_batches is None else d_batches):
            if db not in grid or max(grid[db]) * 1.05 < max_context:
                continue
            dt = statistics.mean((y - 1) * interp(grid[db], x + (y - 1) / 2 - 16, 1)
                                 for x, y in rows)
            ranked = sorted((capacity(p, pt, dt, kv_bytes, band) for p in SPLITS),
                            key=lambda result: -result[1])
            yield pb, db, pt, dt, kv_bytes, ranked


def eligible(raw, limit, before=None):
    return [(x, y) for t, x, y, *_ in raw
            if min(x, y) > 0 and x + y <= limit and (before is None or t < before)]


def compare_windows(raw, grid, band, limit):
    def summarize(before):
        rows = eligible(raw, limit, before)
        batch = next(rankings(rows, grid, band, (1,), (8,)), None)
        if batch is None:
            raise ValueError('Empty window or insufficient calibration for P batch 1 and D batch 8')
        return len(rows), {p: (i, round(v, 6)) for i, (p, v, _, _) in enumerate(batch[-1], 1)}

    full_n, full = summarize(None)
    history_n, history = summarize(CUT)
    return [dict(P=p, D=8-p, P_batch=1, D_batch=8, limit=limit, cut_s=CUT,
                 full_n=full_n, history_n=history_n, full_rank=full[p][0],
                 full_req_s=full[p][1], history_rank=history[p][0], history_req_s=history[p][1])
            for p in SPLITS]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='Directory containing calibration.csv')
    ap.add_argument('--limit', type=int, default=16384)
    ap.add_argument('--fan', type=Path, default=Path('results/fanin/fanin_summary.csv'))
    ap.add_argument('--history-check', action='store_true',
                    help='Compare full and history-only ToolAgent capacity in toolagent-history.csv')
    args = ap.parse_args()
    if not 0 < args.limit <= 16384:
        ap.error('--limit must be between 1 and 16384')
    grid, band = read_calibration(args.root, args.fan)
    if args.history_check:
        raw = [(t, x, y) for t, x, y, *_ in specs('toolagent')]
        result = compare_windows(raw, grid, band, args.limit)
        dest = args.root / 'toolagent-history.csv'
        with dest.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(result)
        print(dest)
        return

    with (args.root / 'ranking.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow('dataset P_batch D_batch kept total P_ms D_ms mean_KV_MiB rank P D req_s bottleneck P_cap D_cap KV_cap'.split())
        for name in LOADS:
            raw = list(specs(name))
            rows = eligible(raw, args.limit)
            for pb, db, pt, dt, kv_bytes, ranked in rankings(rows, grid, band):
                if pb == 1 and db == 8:
                    print(name, len(rows), round(pt, 2), round(dt, 2),
                          [(p, round(v, 3), k) for p, v, k, _ in ranked])
                for i, (p, v, k, caps) in enumerate(ranked, 1):
                    w.writerow([name, pb, db, len(rows), len(raw), round(pt, 6), round(dt, 6),
                                round(kv_bytes / 2**20, 4), i, p, 8-p, round(v, 6), k]
                               + [round(x, 6) for x in caps.values()])


if __name__ == '__main__':
    main()
