"""Rebuild the time-split validation table and describe the held-out replay window."""
import csv
import statistics
from pathlib import Path

from benchmarks.traces import specs
from routing.rla import CUT, Model

OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'v1' / 'rla-validation.csv'
PROGRESS = (0, 16, 32, 64, 128, 256)


def evaluate(model, part):
    """Condition all comparisons at k on streams still active after k tokens."""
    fixed = statistics.median(model.all)
    for k in PROGRESS:
        active = [(n, out - k) for _, n, out in part if out > k]
        conditional = statistics.median(out - k for out in model.all if out > k)

        def mae(predict):
            return round(statistics.mean(abs(left - predict(n)) for n, left in active), 3)

        yield (k, len(active), mae(lambda n: fixed), mae(lambda n: conditional),
               mae(lambda n: model.remaining(n, k)))


def main():
    source = [row[:3] for row in specs('toolagent')]
    rows = sorted((r for r in source if min(r[1:]) > 0 and sum(r[1:]) <= 16384),
                  key=lambda r: r[0])
    model = Model(rows)
    later = [r for r in rows if r[0] >= CUT]
    validation, replay = later[:450], later[450:1050]
    if (len(model.all), len(validation), len(replay)) != (12633, 450, 600):
        raise ValueError('Unexpected ToolAgent window. Check the trace SHA-256.')
    print(f'raw={len(source)} valid={len(rows)} history={len(model.all)} '
          f'validation={len(validation)} replay={len(replay)}')
    for index, name in ((1, 'input'), (2, 'output')):
        values = sorted(r[index] for r in replay)
        print(f'{name} mean={statistics.mean(values):.2f} median={statistics.median(values):g} '
              f'p95={values[569]} max={values[-1]}')
    long_inputs = [n for _, n, _ in replay if n >= 8192]
    print(f'input >= 8192: {len(long_inputs)} requests, '
          f'{sum(long_inputs)/sum(n for _, n, _ in replay):.2%} of input tokens')

    windows = [('all', validation)] + [(i+1, validation[150*i:150*(i+1)]) for i in range(3)]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['window', 'progress', 'n', 'fixed_mae', 'conditional_mae', 'rla_mae'])
        for label, part in windows:
            for row in evaluate(model, part):
                writer.writerow([label, *row])
                if label == 'all':
                    k, count, _, base, rla = row
                    print(f'k={k} n={count} conditional={base:.3f} RLA={rla:.3f} '
                          f'change={rla/base-1:+.2%}')


if __name__ == '__main__':
    main()
