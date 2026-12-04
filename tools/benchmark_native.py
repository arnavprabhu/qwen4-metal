#!/usr/bin/env python3
"""Measure the native executor over six fixed greedy continuation prompts."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

from benchmark import GIB, MemoryGuard, QUESTIONS, power_profile, preflight
from inspect_gguf import ROOT, model_paths

PROMPTS = (
    "In spring, the garden",
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "A lunar eclipse occurs when",
    "The three states of matter are",
    "At dawn the train departed",
)
STAGES = ("ple", "hc", "gdn", "qsa", "moe", "head")
PROFILE = re.compile(r"^profile T=(\d+): " + " ".join(rf"{stage} ([0-9.]+)" for stage in STAGES), re.M)


def sample(config, model, prompt, idle_gpu):
    flags = [
        config["server"], "--model", str(model), "--prompt", prompt, "--ctx", str(config["context"]),
        "--threads", str(config["threads"]), "--max-tokens", "8", *config["args"],
    ]
    environment = os.environ | {"QWEN4_PROFILE": "1"}
    for option in ("metal_batch_q8", "metal_routed_moe", "cpu_routed_moe", "cpu_parallel_gdn", "cpu_fused_hc"):
        variable = "QWEN4_" + option.upper()
        environment.pop(variable, None)
        if option in config:
            environment[variable] = "1" if config[option] else "0"
    process = subprocess.Popen(flags, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               env=environment)
    guard = MemoryGuard(process, config["memory_cap_gib"] * GIB, idle_gpu)
    guard.thread.start()
    try:
        stdout, stderr = process.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.communicate(timeout=30)
        raise
    finally:
        guard.stop.set()
        guard.thread.join()
    if guard.error or process.returncode:
        raise RuntimeError(guard.error or stderr.strip())
    first = re.search(r"^prefill: ([0-9.]+) ms", stdout, re.M)
    prompt_length = re.search(r"^prompt: (\d+) tokens:", stdout, re.M)
    answer = re.search(r"^text: \[(.*)\]\nstate after:", stdout, re.M | re.S)
    top_logits = re.findall(r"^  step \d+ top5: (.+?) \| (\d+)", stdout, re.M)
    if not prompt_length or not answer or not answer[1].strip() or not first or not top_logits:
        raise RuntimeError(f"Incomplete native result for {prompt!r}")
    remaining = int(prompt_length[1])
    stages = []
    for row in PROFILE.findall(stderr):
        if remaining > 0:
            remaining -= int(row[0])
        elif row[0] == "1":
            stages.append(tuple(float(v) for v in row[1:]))
    if remaining != 0 or len(stages) < 2:
        raise RuntimeError(f"Incomplete native timing for {prompt!r}")
    per_stage = dict(zip(STAGES, (statistics.mean(stage) for stage in zip(*stages))))
    return {
        "prompt": prompt, "prefill_ms": float(first[1]), "prompt_tokens": int(prompt_length[1]),
        "decode_forward_count": len(stages),
        "decode_forward_tps": 1000 / sum(per_stage.values()), "mean_stage_ms": per_stage,
        "digest": hashlib.sha256(answer[1].encode()).hexdigest(),
        "top5_logit_digest": hashlib.sha256(repr(top_logits).encode()).hexdigest(),
        "peak_rss_plus_gpu_delta_gib": round(guard.peak / GIB, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    args = parser.parse_args()
    _, shards = model_paths()
    with (ROOT / ".git/qwen4-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in args.configs:
            config = json.loads(path.read_text())
            profile, utilization, idle_gpu = preflight()
            result = {"config": config, "timestamp": datetime.now().astimezone().isoformat(),
                      "gpu_idle_pct": utilization, "workload": "native-forward", "decode": []}
            try:
                prompts = QUESTIONS if config.get("prompt_prefill_panel") else PROMPTS
                for prompt in prompts:
                    value = sample(config, shards[0][0], prompt, idle_gpu)
                    result["decode"].append(value)
                    print(f"{config['id']} {len(result['decode'])}/{len(prompts)}: "
                          f"{value['decode_forward_tps']:.2f} forward tok/s", flush=True)
                result["decode_median_tps"] = statistics.median(x["decode_forward_tps"] for x in result["decode"])
                result["median_prefill_ms"] = statistics.median(x["prefill_ms"] for x in result["decode"])
                result["valid"] = power_profile() == profile
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                result.update(valid=False, error=str(error))
            with (ROOT / "ledger.jsonl").open("a") as output:
                output.write(json.dumps(result) + "\n")
            if not result["valid"]:
                raise RuntimeError(result.get("error", "Power profile changed during the run"))


if __name__ == "__main__":
    main()
