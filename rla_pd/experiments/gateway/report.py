"""Audit 6 RPS ToolAgent runs, then export aggregate CSV without request logs."""
import argparse
import csv
import json
import math
from pathlib import Path

from experiments.gateway.replay import POLICIES, summarize
from routing.rla import CUT

SCALE = ("load", "v2")
GROUP = dict(zip(POLICIES + SCALE, "ABCDE"))
FIELDS = ("workload", "batch", "group", "policy", "rep", "n", "failed", "passed",
          "seconds", "ttft95_ms", "tpot95_ms", "e2e95_ms", "output_tps", "goodput")


def inspect_stage(folder, row, rep, reference):
    policy = row["policy"]
    path = folder / f"tool6-{rep}-{policy}" / "requests.jsonl"
    with path.open() as f:
        records = sorted(map(json.loads, f), key=lambda r: r["i"])
    if [r["i"] for r in records] != list(range(600)) or any(
        "error" in r or not r["sent"] <= r["first"] <= r["last"] for r in records
    ):
        raise ValueError(f"Missing or invalid request in {path}")
    timeline = [(r["due"] - records[0]["due"], r["input"], r["output"]) for r in records]
    if (not math.isclose(timeline[-1][0], 599 / 6, abs_tol=1e-5)
            or sum(r["input"] for r in records) != 3451049
            or sum(r["output"] for r in records) != 88739
            or (reference and any(abs(x[0] - y[0]) >= 1e-5 or x[1:] != y[1:]
                                  for x, y in zip(reference, timeline)))):
        raise ValueError(f"Different arrival schedule or token lengths in {path}")
    seconds = float(row["seconds"])
    if not math.isfinite(seconds) or seconds < timeline[-1][0]:
        raise ValueError(f"Invalid elapsed time in {path}")
    metrics = summarize(rep, policy, records, seconds)
    # Scale's trials.csv omits 'failed'. We checked every request above.
    for key in FIELDS[4:]:
        reported = row.get("failed", 0) if key == "failed" else row[key]
        if not math.isclose(float(reported), metrics[key], abs_tol=1e-6):
            raise ValueError(f"{key} differs between trials.csv and {path}")
    return timeline, {key: metrics[key] for key in FIELDS if key in metrics}


def collect(gateway, scale=None):
    trials = []
    ids = reference = None
    batches = [("gateway_comparison", gateway, POLICIES)]
    if scale is not None:
        batches.append(("scale", scale, SCALE))
    for batch, folders, policies in batches:
        for rep, folder in enumerate(folders, 1):
            cfg = json.loads((folder / "config.json").read_text())
            expected = dict(rep=rep, model="Qwen3-8B", p=3, d=5, context=16384,
                            ttft_ms=1000, tpot_ms=100, cut=CUT)
            if batch == "gateway_comparison":
                expected.update(rps=6, order=list(POLICIES[rep-1:] + POLICIES[:rep-1]))
            if any(cfg.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unexpected config or repetition in {folder}")
            if ids is None:
                ids = cfg["tool_ids"]
            if ids != cfg["tool_ids"] or len(ids) != 600 or len(set(ids)) != 600:
                raise ValueError(f"Different request IDs in {folder}")
            with (folder / "trials.csv").open(newline="") as f:
                rows = [r for r in csv.DictReader(f)
                        if r["workload"] == "tool6" and r["policy"] in policies]
            selected = [r["policy"] for r in rows]
            if sorted(selected) != sorted(policies) or selected != expected.get("order", selected):
                raise ValueError(f"Missing, duplicate or out-of-order policies in {folder}")
            for row in rows:
                timeline, metrics = inspect_stage(folder, row, rep, reference)
                if reference is None:
                    reference = timeline
                trials.append(dict(metrics, batch=batch, group=GROUP[row["policy"]]))
    return sorted(trials, key=lambda r: (r["group"], r["rep"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", type=Path, nargs=3, required=True, metavar="RUN")
    parser.add_argument("--scale", type=Path, nargs=3, metavar="RUN")
    parser.add_argument("--output", type=Path, default=Path("build/routing-6rps.csv"))
    args = parser.parse_args()
    rows = collect(args.gateway, args.scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validated {len(rows)} trials and wrote {args.output}")


if __name__ == "__main__":
    main()
