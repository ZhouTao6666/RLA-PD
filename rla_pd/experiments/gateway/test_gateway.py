"""Check the client, gateway command and report offline, with no HTTP service."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from experiments.gateway import replay, report, run
from tests.test_v2 import Fake


class Recorder(Fake):
    def __init__(self):
        self.calls = []

    def post(self, url, json):
        self.calls.append((url, json))
        return super().post(url, json)


class GatewayChecks(unittest.TestCase):
    urls = [f"local{i}" for i in range(8)]
    boots = list(range(8))

    def test_rotation(self):
        rows = [(run.CUT + i, 5751 + (i < 899), 147 + (i < 989), [], i)
                for i in range(1050)]
        for rep, order in enumerate(("ABC", "BCA", "CAB"), 1):
            cfg, schedule = run.schedule_for(rep, rows)
            self.assertEqual("".join(report.GROUP[p] for p in cfg["order"]), order)
            self.assertEqual(cfg["tool_ids"], list(range(450, 1050)))
            self.assertAlmostEqual(schedule[-1][0], 599 / 6)
            self.assertEqual(schedule[0][1][-1], 450 + (rep << 40))

    def test_router_command(self):
        for policy, name in (("gw_rr", "round_robin"), ("gw_p2c", "power_of_two")):
            cmd = replay.launch_args(policy, self.urls, self.boots, 1001, 1002)
            self.assertIn("--pd-disaggregation", cmd)
            self.assertIn("--disable-retries", cmd)
            for flag in ("--policy", "--prefill-policy", "--decode-policy"):
                self.assertEqual(cmd[cmd.index(flag) + 1], name)
            self.assertEqual(cmd.count("--prefill"), 3)
            self.assertEqual(cmd.count("--decode"), 5)

    def test_stream_and_dispatch(self):
        for gateway in ("local-router", None):
            client = Recorder()
            row = asyncio.run(replay.request(client, self.urls, self.boots, gateway,
                                             7, [42, 43], 8, replay.clock()))
            self.assertEqual(row["output"], 8)
            self.assertAlmostEqual(row["ttft_ms"] + 7 * row["tpot_ms"], row["e2e_ms"])
            if gateway:
                self.assertEqual([url for url, _ in client.calls], ["local-router/generate"])
                self.assertNotIn("bootstrap_room", client.calls[0][1])
            else:
                posts = dict(client.calls)
                p, d = posts["local1/generate"], posts["local5/generate"]
                self.assertEqual(p["bootstrap_room"], d["bootstrap_room"])
                self.assertEqual(p["sampling_params"]["max_new_tokens"], 1)
                self.assertTrue(d["stream"])
                self.assertFalse(p["stream"])

    def test_slo(self):
        records = [dict(ttft_ms=x, tpot_ms=y, output=1 if y is None else 2,
                        e2e_ms=x+(y or 0), delay_ms=0)
                   for x, y in [(1000, 100), (999, None), (1001, None), (500, 101)]]
        metrics = replay.summarize(1, "gw_rr", records + [{"error": "timeout"}], 10)
        self.assertEqual(metrics["passed"], 2)
        self.assertEqual(metrics["failed"], 1)
        self.assertEqual(metrics["goodput"], 0.2)
        self.assertEqual(metrics["ttft95_ms"], 1001)
        self.assertEqual(metrics["tpot95_ms"], 101)

    def test_report_rejects_changed_input(self):
        records = [dict(i=i, due=i/6, sent=i/6, first=i/6+0.1, last=i/6+1,
                        input=5751+(i < 449), output=147+(i < 539),
                        ttft_ms=100, tpot_ms=900/(146+(i < 539)), e2e_ms=1000, delay_ms=0)
                   for i in range(600)]
        row = replay.summarize(1, "gw_rr", records, 101)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tool6-1-gw_rr" / "requests.jsonl"
            path.parent.mkdir()
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            timeline, metrics = report.inspect_stage(Path(tmp), row, 1, None)
            self.assertEqual(metrics["passed"], 600)
            timeline[0], timeline[-1] = timeline[-1], timeline[0]
            with self.assertRaisesRegex(ValueError, "arrival schedule"):
                report.inspect_stage(Path(tmp), row, 1, timeline)
            with self.assertRaisesRegex(ValueError, "goodput"):
                report.inspect_stage(Path(tmp), dict(row, goodput=0), 1, None)


if __name__ == "__main__":
    unittest.main()
