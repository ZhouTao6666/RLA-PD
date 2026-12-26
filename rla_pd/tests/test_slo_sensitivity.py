import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import slo_sensitivity as slo


class SensitivityTest(unittest.TestCase):
    def test_inclusive_bounds_and_single_token(self):
        counts = slo.score([
            dict(ttft_ms=500, tpot_ms=100, output=3),
            dict(ttft_ms=500, tpot_ms=100.01, output=3),
            dict(ttft_ms=500.01, tpot_ms=None, output=1),
        ])
        self.assertEqual(counts['passed_500'], 1)
        self.assertEqual(counts['passed_750'], 2)
        self.assertEqual(counts['tpot_violations'], 1)
        with self.assertRaises(ValueError):
            slo.score([dict(ttft_ms=300, tpot_ms=None, output=2)])

    def test_published_counts(self):
        counts = slo.read_trials(slo.RESULTS / 'slo-6rps.csv')
        trials = slo.read_trials(slo.RESULTS / 'stress-trials.csv')
        slo.check(counts, trials)
        self.assertTrue(all(int(c['tpot_violations']) == 0 for c in counts.values()))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            slo.report(counts)
        self.assertIn('1000 | 0.9226 | 1.1457 | +24.19% | 2/3', out.getvalue())
        counts[1, 'v2']['passed_1000'] = '104'
        with self.assertRaisesRegex(ValueError, 'original SLO'):
            slo.check(counts, trials)

    def test_reject_mismatched_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(model='Qwen3-8B', p=3, d=5, context=16384, ttft_ms=1000,
                          tpot_ms=100, tool_ids=list(range(600)), rep=1)
            (root / 'config.json').write_text(json.dumps(config))
            (root / 'trials.csv').write_text('rep,policy,seconds\n1,load,105\n1,v2,110\n')
            for policy in ('load', 'v2'):
                stage = root / f'tool6-1-{policy}'
                stage.mkdir()
                with (stage / 'requests.jsonl').open('w') as out:
                    for i in range(600):
                        dt = 0.01 if policy == 'v2' and i == 99 else 0
                        print(json.dumps(dict(i=i, input=2, output=1, due=i/6 + dt,
                                              ttft_ms=10, tpot_ms=None)), file=out)
            with self.assertRaisesRegex(ValueError, 'schedule mismatch'):
                slo.from_runs([root])
