"""Check the public README tables against the published trial counts and timings."""
import csv
from pathlib import Path
import re
from statistics import mean
import unittest

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {'load': 'P/D Load-Aware', 'rla': 'RLA-v1', 'v2': 'RLA-v2'}


def read_csv(name):
    with (ROOT / 'results' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table_after(text, heading):
    # Only the first table under the selected heading is relevant.
    markdown = text.split(heading, 1)[1]
    block = re.search(r'(?m)(?:^\|.*\|[ \t]*\n)+', markdown + '\n').group()
    return [[s.strip().replace('**', '') for s in row.strip()[1:-1].split('|')]
            for row in block.splitlines()[2:]]


def changes(base, candidate, lower=False):
    wins = sum(y < x if lower else y > x for x, y in zip(base, candidate))
    return [f'{mean(candidate) / mean(base) - 1:+.2%}', f'{wins}/{len(base)}']


class ReadmeTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = (ROOT.parent / 'README.md').read_text(encoding='utf-8')

    def test_pressure_tables(self):
        trials = read_csv('stress-trials.csv')
        self.assertEqual(len(trials), 45)
        latency, goodput, extended = [], [], []
        for rate in ('2', '4', '6', '8', '10'):
            ttft, rates = [], []
            for policy, label in POLICIES.items():
                rows = sorted((r for r in trials if r['workload'] == 'tool' + rate
                               and r['policy'] == policy), key=lambda r: r['rep'])
                self.assertEqual([r['rep'] for r in rows], ['1', '2', '3'])
                ttft.append([float(r['ttft95_ms']) / 1000 for r in rows])
                rates.append([int(r['passed']) / float(r['seconds']) for r in rows])
                passed = sum(int(r['passed']) for r in rows)
                n = sum(int(r['n']) for r in rows)
                tp, end, out = [mean(float(r[m]) for r in rows)
                                for m in ('tpot95_ms', 'e2e95_ms', 'output_tps')]
                extended.append([rate, label, f'{tp:.2f}', f'{end/1000:.3f}', f'{out:.2f}',
                                 f'{passed} / {n}', f'{passed/n:.2%}'])
            latency.append([rate, *(f'{mean(v):.3f}' for v in ttft), *changes(ttft[0], ttft[2], True)])
            goodput.append([rate, *(f'{mean(v):.4f}' for v in rates), *changes(rates[0], rates[2])])
        self.assertEqual(table_after(self.page, '### 首 token 延迟 P95'), latency)
        self.assertEqual(table_after(self.page, '### SLO 达标吞吐'), goodput)
        self.assertEqual(table_after(self.page, '<summary>展开查看三种策略'), extended)

    def test_gateway(self):
        rows = read_csv('routing-6rps.csv')
        table = table_after(self.page, '## 补充消融实验')
        self.assertEqual(len(table), 3)
        for group, line, policy in zip('ABC', table, ('gw_rr', 'gw_p2c', 'client_rr')):
            part = [r for r in rows if r['group'] == group]
            self.assertEqual(sorted(r['rep'] for r in part), ['1', '2', '3'])
            self.assertTrue(all(r['policy'] == policy and r['batch'] == 'gateway_comparison' for r in part))
            self.assertTrue(line[0].startswith(group))
            ttft, tp, out = [mean(float(r[k]) for r in part)
                             for k in ('ttft95_ms', 'tpot95_ms', 'output_tps')]
            gp = mean(int(r['passed']) / float(r['seconds']) for r in part)
            passed, n = [sum(int(r[k]) for r in part) for k in ('passed', 'n')]
            self.assertEqual(line[1:], [f'{ttft/1000:.3f}', f'{tp:.2f}', f'{out:.2f}',
                                        f'{gp:.4f}', f'{passed} / {n}'])

    def test_validation(self):
        expected = []
        for row in read_csv('v1/rla-validation.csv'):
            if row['window'] == 'all':
                x, y = float(row['conditional_mae']), float(row['rla_mae'])
                expected.append([row['progress'], row['n'], f'{x:.3f}', f'{y:.3f}', f'{y/x-1:+.2%}'])
        self.assertEqual(table_after(self.page, '## 预测器精度验证'), expected)

    def test_slo_thresholds(self):
        rows = read_csv('slo-6rps.csv')
        paired = {(r['policy'], r['rep']): r for r in rows}
        expected = []
        for field in rows[0]:
            if field.startswith('passed_'):
                rates = {k: int(r[field]) / float(r['seconds']) for k, r in paired.items()}
                a, b = ([rates[p, rep] for rep in '123'] for p in ('load', 'v2'))
                expected.append([field.split('_')[1], f'{mean(a):.4f}', f'{mean(b):.4f}', *changes(a, b)])
        self.assertEqual(table_after(self.page, '### 6 RPS 下的收益与代价'), expected)
