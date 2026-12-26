"""Run a rotation of the 6 RPS gateway experiment on one 3P5D deployment."""
import argparse
import asyncio
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from benchmarks.traces import DATA, specs, tokens
from experiments.gateway.replay import POLICIES, freeport, replay
from routing.rla import CUT


def plan(rep):
    """Use the main experiment's test window, spacing and token seed."""
    trace = DATA / "toolagent_trace.jsonl"
    sha = hashlib.sha256(trace.read_bytes()).hexdigest()
    sums = Path(__file__).resolve().parents[2] / "scripts/SHA256SUMS"
    expected = next(line.split()[0] for line in sums.read_text().splitlines()
                    if line.split()[-1] == "data/toolagent_trace.jsonl")
    if sha != expected:
        raise ValueError("ToolAgent checksum mismatch. Check scripts/fetch.sh.")
    cfg, schedule = schedule_for(rep, specs("toolagent"))
    cfg["trace_sha256"] = sha
    return cfg, schedule


def schedule_for(rep, source):
    valid = (r for r in source if r[0] >= CUT and min(r[1:3]) > 0
             and r[1] + r[2] <= 16384)
    rows = sorted(valid, key=lambda r: r[0])[450:1050]
    ids = [r[4] for r in rows]
    if (len(set(ids)), sum(r[1] for r in rows), sum(r[2] for r in rows)) != (600, 3451049, 88739):
        raise ValueError("Unexpected ToolAgent test window")
    scale = (len(rows) - 1) / (6 * (rows[-1][0] - rows[0][0]))
    schedule = [((r[0] - rows[0][0]) * scale, (*r[:4], r[4] + (rep << 40))) for r in rows]
    k = rep - 1
    cfg = dict(rep=rep, model="Qwen3-8B", p=3, d=5, context=16384, tool_ids=ids, cut=CUT,
               ttft_ms=1000, tpot_ms=100, rps=6, order=POLICIES[k:] + POLICIES[:k],
               span_s=schedule[-1][0])
    return cfg, schedule


def print_bus():
    """Check the HIP mapping in a fresh process with one visible card."""
    lib = ctypes.CDLL("libgalaxyhip.so.5")
    n = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    if lib.hipGetDeviceCount(ctypes.byref(n)) != 0 or n.value != 1:
        raise RuntimeError("Expected one visible DCU")
    if lib.hipDeviceGetPCIBusId(bus, 32, 0) != 0:
        raise RuntimeError("Cannot determine PCI bus")
    print(bus.value.decode())


def start(procs):
    ids = os.environ["PD_LOGICAL"].split(",")
    if len(ids) != 8 or len(set(ids)) != 8:
        raise ValueError("Expected eight distinct logical DCUs")
    urls, pci = [], []
    boots = [freeport() for _ in ids]
    for i, idx in enumerate(ids):
        home = f"/scratch/card{i}"
        Path(home).mkdir(exist_ok=True)
        env = dict(os.environ, HOME=home, HIP_VISIBLE_DEVICES=idx, MC_FORCE_HIP="1",
                   MC_USE_HIP_IPC="1", SGLANG_MOONCAKE_SEND_AUX_TCP="1",
                   TORCHINDUCTOR_CACHE_DIR=home+"/inductor", TRITON_CACHE_DIR=home+"/triton",
                   XDG_CACHE_HOME=home+"/.cache", HF_HOME=home+"/hf",
                   SGLANG_DISAGGREGATION_WAITING_TIMEOUT="90",
                   SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="90")
        for key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES_IDX"):
            env.pop(key, None)
        bus = subprocess.check_output([sys.executable, __file__, "--pci"], env=env,
                                      text=True, timeout=25).strip().splitlines()[-1]
        if bus in pci:
            raise RuntimeError(f"DCU {bus} assigned twice")
        pci.append(bus)
        http = freeport()
        urls.append(f"http://127.0.0.1:{http}")
        role = "prefill" if i < 3 else "decode"
        print("start", i, role, bus, http)
        cmd = [sys.executable, "-u", "-m", "sglang.launch_server", "--model-path", "/model",
               "--host", "127.0.0.1", "--port", str(http), "--context-length", "16384",
               "--page-size", "64", "--mem-fraction-static", "0.78", "--decode-log-interval",
               "10", "--max-total-tokens", "139264", "--max-running-requests", "8",
               "--disable-cuda-graph", "--dtype", "float16", "--skip-server-warmup",
               "--disaggregation-mode", role, "--disaggregation-transfer-backend", "mooncake",
               "--disaggregation-bootstrap-port", str(boots[i])]
        with open(f"card{i}.log", "w") as out:
            procs.append(subprocess.Popen(cmd, env=env, start_new_session=True,
                                         stdout=out, stderr=subprocess.STDOUT))
    return urls, boots, pci


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rep", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg, schedule = plan(args.rep)
    print("PLAN", args.rep, cfg["order"], len(schedule), cfg["span_s"], flush=True)
    if args.dry_run:
        if any(len(tokens(r)) != r[1] for _, r in schedule):
            raise ValueError("Unexpected prompt length")
        print("DRY RUN PASS")
        return

    cfg.update(sglang=version("sglang"), router=version("sglang-router"))
    version("aiohttp")
    procs = []
    try:
        urls, boots, pci = start(procs)
        cfg.update(pci=pci, urls=urls, boots=boots)
        Path("config.json").write_text(json.dumps(cfg, indent=2))
        asyncio.run(replay(cfg, schedule, procs, urls, boots))
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        end = time.monotonic() + 25
        for proc in procs:
            try:
                proc.wait(timeout=max(0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["--pci"]:
        print_bus()
    else:
        run()
