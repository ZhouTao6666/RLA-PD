"""Offline checks of the ToolAgent time split and published capacity estimates."""
import csv
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import traces
from routing.rla import CUT

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'profile'


class ProfileHistoryTest(unittest.TestCase):
    def test_cutoff_and_length_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'calibration.csv').write_bytes((RESULTS / 'calibration.csv').read_bytes())
            ranking = out / 'ranking.csv'
            ranking.write_text('unchanged')
            args = [str(ROOT / 'profile' / 'predict.py'), str(out), '--history-check',
                    '--fan', str(ROOT / 'results' / 'fanin' / 'fanin_summary.csv')]

            def rerun(at_cut):
                rows = [(CUT - 1, 128, 16), (CUT, at_cut, 100), (CUT + 1, 64, 8),
                        (CUT - 2, 0, 1), (CUT - 3, 128, 0), (CUT - 4, 16384, 1)]
                with (out / 'toolagent_trace.jsonl').open('w') as stream:
                    for t, x, y in rows:
                        print(json.dumps(dict(timestamp=t*1000, input_length=x,
                                              output_length=y, hash_ids=[])), file=stream)
                with patch.object(traces, 'DATA', out), patch.object(sys, 'argv', args), \
                        patch.object(sys, 'path', sys.path.copy()), patch('builtins.print'):
                    runpy.run_path(args[0], run_name='__main__')
                with (out / 'toolagent-history.csv').open() as stream:
                    return list(csv.DictReader(stream))

            first, second = rerun(1024), rerun(8192)
            self.assertEqual(len(first), 5)
            self.assertTrue(all((r['full_n'], r['history_n']) == ('3', '1') for r in first))
            self.assertEqual([r['history_req_s'] for r in first], [r['history_req_s'] for r in second])
            self.assertNotEqual([r['full_req_s'] for r in first], [r['full_req_s'] for r in second])
            self.assertEqual(ranking.read_text(), 'unchanged')

    def test_published_comparison(self):
        with (RESULTS / 'ranking.csv').open() as stream:
            ranking = {r['P']: r for r in csv.DictReader(stream)
                       if (r['dataset'], r['P_batch'], r['D_batch']) == ('toolagent', '1', '8')}
        with (RESULTS / 'toolagent-history.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 5)
        self.assertEqual({int(row['P']) for row in rows}, set(range(2, 7)))
        for i, row in enumerate(sorted(rows, key=lambda r: -float(r['history_req_s'])), 1):
            original = ranking[row['P']]
            self.assertEqual((row['full_rank'], row['full_req_s']), (original['rank'], original['req_s']))
            self.assertEqual((row['history_n'], row['full_n']), ('12633', original['kept']))
            self.assertEqual(int(row['P']) + int(row['D']), 8)
            self.assertEqual(float(row['cut_s']), CUT)
            self.assertEqual(int(row['history_rank']), i)
