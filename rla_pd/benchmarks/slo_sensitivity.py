"""Re-score completed ToolAgent 6 RPS trials, holding TPOT at 100 ms.

Run without arguments to verify the public counts against stress-trials.csv.
Supply --runs with three scale directories to recompute from request logs.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / 'results'
LIMITS = (500, 750, 1000, 1250, 1500, 2000, 3000)
KEYS = [(rep, policy) for rep in (1, 2, 3) for policy in ('load', 'v2')]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_trials(path):
    trials = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('workload', 'tool6') == 'tool6' and row['policy'] in ('load', 'v2'):
                key = (int(row['rep']), row['policy'])
                require(key not in trials, f'duplicate trial {key}')
                trials[key] = row
    return trials


def score(records):
    """Only single-token requests have no TPOT. Both limits are inclusive."""
    eligible = []
    for r in records:
        ttft, tpot = r['ttft_ms'], r['tpot_ms']
        require(math.isfinite(ttft) and ttft >= 0, 'invalid TTFT')
        require((r['output'] == 1) == (tpot is None), 'inconsistent TPOT')
        if tpot is not None:
            require(math.isfinite(tpot) and tpot >= 0, 'invalid TPOT')
            if tpot > 100:
                continue
        eligible.append(ttft)
    return dict(tpot_violations=len(records) - len(eligible),
                **{f'passed_{ms}': sum(t <= ms for t in eligible) for ms in LIMITS})


def from_runs(roots):
    counts, trials = {}, {}
    ids = plan = None
    for root in roots:
        cfg = json.loads((root / 'config.json').read_text())
        require((cfg['model'], cfg['p'], cfg['d'], cfg['context'], cfg['ttft_ms'], cfg['tpot_ms'])
                == ('Qwen3-8B', 3, 5, 16384, 1000, 100), 'unexpected scale configuration')
        if ids is None:
            ids = cfg['tool_ids']
        require(cfg['tool_ids'] == ids and len(ids) == len(set(ids)) == 600, 'different trace IDs')
        for key, trial in read_trials(root / 'trials.csv').items():
            rep, policy = key
            require(rep == cfg['rep'] and key not in trials, f'invalid or duplicate trial {key}')
            path = root / f'tool6-{rep}-{policy}' / 'requests.jsonl'
            with path.open() as stream:
                rows = sorted(map(json.loads, stream), key=lambda r: r['i'])
            require([r['i'] for r in rows] == list(range(600)), f'incomplete sample {key}')
            require(all('error' not in r and min(r['input'], r['output']) > 0 for r in rows),
                    f'failed request in {key}')
            schedule = [(r['due'] - rows[0]['due'], r['input'], r['output']) for r in rows]
            if plan is None:
                plan = schedule
            require(abs(schedule[-1][0] - 599 / 6) < 1e-5 and
                    all(abs(x[0] - y[0]) < 1e-5 and x[1:] == y[1:] for x, y in zip(schedule, plan)),
                    f'input, output or schedule mismatch in {key}')
            trials[key] = trial
            counts[key] = dict(rep=rep, policy=policy, n=len(rows),
                               seconds=float(trial['seconds']), **score(rows))
    return counts, trials


def check(counts, trials):
    require(set(counts) == set(trials) == set(KEYS), 'expected three paired 6 RPS runs')
    for key in KEYS:
        c, t = counts[key], trials[key]
        seconds = float(c['seconds'])
        require(int(c['n']) == int(t['n']) == 600 and int(t.get('failed', 0)) == 0,
                f'incomplete trial {key}')
        require(math.isfinite(seconds) and seconds > 0 and seconds == float(t['seconds']),
                f'invalid duration {key}')
        passed = [int(c[f'passed_{ms}']) for ms in LIMITS]
        require(0 <= passed[0] and passed == sorted(passed)
                and passed[-1] <= 600 - int(c['tpot_violations']) <= 600, f'invalid counts {key}')
        baseline = int(c['passed_1000'])
        require(baseline == int(t['passed']) and math.isclose(baseline / seconds, float(t['goodput'])),
                f'1000 ms does not reproduce the original SLO for {key}')


def report(counts):
    print('TTFT (ms) | P/D Load-Aware (req/s) | RLA-v2 (req/s) | Change | v2 wins')
    for ms in LIMITS:
        rates = {k: int(c[f'passed_{ms}']) / float(c['seconds']) for k, c in counts.items()}
        a, b = [[rates[i, p] for i in (1, 2, 3)] for p in ('load', 'v2')]
        x, y = mean(a), mean(b)
        change = f'{y/x-1:+.2%}' if x else 'n/a'
        print(f'{ms} | {x:.4f} | {y:.4f} | {change} | {sum(v>u for u,v in zip(a,b))}/3')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs=3, metavar='DIR')
    parser.add_argument('--output', type=Path, help='Write the six count rows from --runs')
    args = parser.parse_args()
    if args.runs:
        counts, trials = from_runs(args.runs)
    else:
        if args.output:
            parser.error('--output requires --runs')
        counts = read_trials(RESULTS / 'slo-6rps.csv')
        trials = read_trials(RESULTS / 'stress-trials.csv')
    check(counts, trials)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(counts[KEYS[0]]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(counts[k] for k in KEYS)
    report(counts)


if __name__ == '__main__':
    main()
