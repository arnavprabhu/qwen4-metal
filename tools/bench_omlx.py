#!/usr/bin/env python3
"""Benchmark Qwen4 oQ4e using the local oMLX throughput runner."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from benchmark import RESULTS, power_profile, preflight
from inspect_gguf import ROOT


def client():
    settings = json.loads((Path.home() / ".omlx/settings.json").read_text())
    port = int(settings["server"]["port"])
    base_url = f"http://127.0.0.1:{port}"
    api_key = settings.get("auth", {}).get("api_key")
    if not api_key:
        raise RuntimeError("oMLX has no saved admin API key in its local settings")

    def request(path, payload=None, timeout=15, method=None):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}
        return urlopen(Request(base_url + path, data, headers, method=method), timeout=timeout)

    return request


def query(request, path, payload=None):
    with request(path, payload) as response:
        return json.load(response)


def wait_for_files(config, seconds):
    directory = Path(config["directory"]).expanduser()
    index = directory / "model.safetensors.index.json"
    stop = time.monotonic() + seconds
    while True:
        if index.is_file():
            weights = set(json.loads(index.read_text())["weight_map"].values())
            if weights and all((directory / name).is_file() for name in weights):
                return
        if time.monotonic() >= stop:
            raise RuntimeError("oMLX oQ4e weights are still downloading")
        time.sleep(10)


def run(config, wait_seconds, chat_eval):
    wait_for_files(config, wait_seconds)
    request = client()
    model = config.get("model_id") or config["repository"].split("/", 1)[1]
    model_path = f"/admin/api/models/{quote(model, safe='')}"
    profile, gpu_idle, _ = preflight()
    active = query(request, "/admin/api/bench/active")
    if active["running"] or active["queue"]:
        raise RuntimeError("Another oMLX benchmark is active")
    if model not in {item["id"] for item in query(request, "/v1/models")["data"]}:
        raise RuntimeError(f"oMLX has not discovered {model}")
    generation_length = config["generation_length"]
    if generation_length == 128:
        raise RuntimeError("Use a custom generation length to keep these results local")
    payload = {
        "model_id": model,
        "prompt_lengths": config["prompt_lengths"],
        "generation_length": generation_length,
        "batch_sizes": config["batch_sizes"],
    }
    run_info = query(request, "/admin/api/bench/start", payload)
    if run_info.get("status") != "started":
        raise RuntimeError(f"oMLX did not start the run: {run_info.get('status')}")
    run_url = f"/admin/api/bench/{run_info['bench_id']}"
    events = []
    terminal = None
    try:
        with request(run_url + "/stream", timeout=420) as stream:
            for line in stream:
                if not line.startswith(b"data:"):
                    continue
                event = json.loads(line[5:])
                events.append(event)
                event_type = event.get("type")
                if event_type in ("progress", "result", "error"):
                    print(json.dumps(event), flush=True)
                if event_type in ("upload_skipped", "error"):
                    terminal = event
                    break
        if terminal is None:
            raise RuntimeError("oMLX benchmark stream closed before the terminal event")
        if terminal["type"] == "error":
            raise RuntimeError(terminal.get("message", "oMLX benchmark failed"))
        if chat_eval:
            from chat_workload import evaluate
            query(request, model_path + "/load", {})
            events.append({"type": "openai_chat", "data": evaluate(request, model, 2)})
        if power_profile() != profile:
            raise RuntimeError("Power profile changed during the oMLX run")
    finally:
        record = {
            "config": config,
            "timestamp": datetime.now().astimezone().isoformat(),
            "gpu_idle_pct": gpu_idle,
            "events": events,
            "result": query(request, run_url + "/results"),
        }
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / (config["id"] + ".json")).write_text(json.dumps(record, indent=2) + "\n")
        active = query(request, "/admin/api/bench/active")
        if not active["running"] and not active["queue"]:
            try:
                query(request, model_path + "/unload", {})
            except HTTPError as error:
                if error.code != 400:
                    raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/omlx.json")
    parser.add_argument("--chat", action="store_true", help="Also run the shared OpenAI chat workload")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    try:
        with (ROOT / ".git/qwen4-gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(config, args.wait_seconds, args.chat)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
