#!/usr/bin/env python3
"""Run a serialized Qwen4 server benchmark under a Mac GPU and memory guard."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from inspect_gguf import ROOT, model_paths

GIB = 1024 ** 3
RESULTS = ROOT / "results"


def command(*args):
    return subprocess.check_output(args, text=True)


def gpu_stats():
    result = command("ioreg", "-r", "-d", "2", "-c", "IOAccelerator")
    usage = [int(v) for v in re.findall(r'"Device Utilization %"=(\d+)', result)]
    memory = [int(v) for v in re.findall(r'"In use system memory"=(\d+)', result)]
    if not usage or not memory:
        raise RuntimeError("Unable to read Apple GPU counters")
    return max(usage), sum(memory)


def power_profile():
    if "AC Power" not in command("pmset", "-g", "batt"):
        raise RuntimeError("Benchmark requires AC power")
    return command("pmset", "-g", "custom").split("AC Power:")[-1].strip()


def preflight():
    profile = power_profile()
    processes = command("ps", "-axo", "pid=,rss=,comm=")
    engines = []
    for line in processes.splitlines():
        pid, rss, executable = line.strip().split(None, 2)
        name = Path(executable).name
        if name == "omlx-server" and omlx_unloaded(pid):
            continue
        if re.match(r"^(llama-(server|bench|cli|completion)|ollama|omlx-server|qwen4-.*)$", name):
            engines.append(f"{pid} {name}")
    if engines:
        raise RuntimeError("Another engine is active: " + ", ".join(engines))
    stats = []
    for _ in range(9):
        stats.append(gpu_stats())
        time.sleep(0.2)
    utilization = [usage for usage, _ in stats]
    print(f"Preflight GPU utilization % {utilization}", flush=True)
    if statistics.median(utilization) >= 15:
        raise RuntimeError(f"GPU utilization median is {statistics.median(utilization)}%")
    return profile, utilization, int(statistics.median(ram for _, ram in stats))


def omlx_unloaded(pid):
    try:
        health = query(8000, "/health", timeout=2)
        return health.get("pid") == int(pid) and health["engine_pool"]["loaded_count"] == 0
    except (OSError, ValueError, KeyError, TypeError):
        return False


class MemoryGuard:
    def __init__(self, process, cap, idle_gpu):
        self.process = process
        self.cap = cap
        self.idle_gpu = idle_gpu
        self.peak = 0
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def watch(self):
        while not self.stop.is_set() and self.process.poll() is None:
            try:
                rss = int(command("ps", "-o", "rss=", "-p", str(self.process.pid)).strip()) * 1024
                _, gpu = gpu_stats()
                self.peak = max(self.peak, rss + max(0, gpu - self.idle_gpu))
                if self.peak > self.cap:
                    self.error = f"Memory guard tripped at {self.peak / GIB:.2f} GiB"
                    self.process.send_signal(signal.SIGINT)
                    return
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
                if self.process.poll() is None and not self.stop.is_set():
                    self.error = f"Memory guard could not read counters: {error}"
                    self.process.send_signal(signal.SIGINT)
                return
            self.stop.wait(0.5)


def request(port, route, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}", data, {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def query(port, route, payload=None, timeout=300):
    with request(port, route, payload, timeout) as response:
        return json.load(response)


def wait_ready(port, server):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited with code {server.returncode}")
        try:
            if query(port, "/health", timeout=2)["status"] == "ok":
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.25)
    raise RuntimeError("Server did not become healthy within 180 seconds")


QUESTIONS = (
    "Explain why the phases of the Moon repeat and how a lunar eclipse differs from a new moon.",
    "Describe how a city could redesign its public library to serve visitors with limited mobility.",
    "Write a short story about a botanist who finds an unfamiliar plant while repairing a greenhouse.",
    "Explain why rainbows appear at a particular angle and how a secondary rainbow forms.",
    "Outline a clear lesson that teaches a beginner how to recognize common logical fallacies.",
    "Describe how to plan a long train journey through unfamiliar cities, with practical examples.",
)


def completion(port, prompt, tokens, *, ignore_eos=False):
    stats = None
    text = []
    first = None
    start = time.monotonic()
    with request(port, "/completion", {
        "prompt": prompt, "n_predict": tokens, "cache_prompt": False,
        "stream": True, "seed": 47, "temperature": 0, "ignore_eos": ignore_eos,
    }) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            packet = json.loads(data)
            if packet.get("error"):
                raise RuntimeError(str(packet["error"]))
            content = packet.get("content", "")
            if content:
                if first is None:
                    first = time.monotonic() - start
                text.append(content)
            if packet.get("stop"):
                stats = packet["timings"]
    if first is None or not stats:
        raise RuntimeError("Completion stream did not return text and timings")
    output = "".join(text)
    words = output.lower().split()
    grams = list(zip(words, words[1:], words[2:], words[3:], words[4:], words[5:]))
    return {
        "ttft_ms": first * 1000,
        "wall_ms": (time.monotonic() - start) * 1000,
        "timings": stats,
        "digest": hashlib.sha256(output.encode()).hexdigest(),
        "unique_sixgrams_fraction": len(set(grams)) / len(grams) if grams else None,
        "preview": output[:100],
    }


def tokenize(port, text, *, parse_special=False):
    return query(port, "/tokenize", {
        "content": text, "add_special": False, "parse_special": parse_special,
    })["tokens"]


def prefill(port, length):
    units = (
        "The observatory uses a blue filter at dawn. The railway station records every weekday "
        "arrival. Community gardeners mark separate plots with small wooden signs. "
    )
    tokens = tokenize(port, "Recorded observations. " + units * length)[:length - 12]
    tokens += tokenize(port, "\nSummarize the observations above in one sentence.")[:12]
    return completion(port, tokens, 1)


def code_workload(port):
    path = Path("/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt")
    text = path.read_text(encoding="utf-8")
    samples = {}
    for length in (1024, 4096):
        prefix = f"BENCH-{hashlib.sha256(str(length).encode()).hexdigest()[:32]} "
        tokens = tokenize(port, prefix + text)
        if len(tokens) < length:
            raise ValueError("The installed oMLX corpus is too short for this workload")
        samples[str(length)] = completion(port, tokens[:length], 64, ignore_eos=True)
    return samples


def needle(port, budget, target="CATALOG-47291"):
    paragraph = (
        "The observatory catalog contains information about astronomical instruments and their repair. "
        "On rainy days the curators update the history of the mountain station. "
    )
    intro = tokenize(port, "<|im_start|>user\nAnswer using the records. Find the access code for Marina's record.\n",
                     parse_special=True)
    haystack = tokenize(port, paragraph * budget)
    marker = tokenize(port, f"\nMarina's access code is {target}.\n")
    suffix = tokenize(port, "\nQuestion: What is Marina's access code? Reply with only the code."
                      "<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True)
    middle = budget // 2
    pad = budget - len(intro) - len(marker) - len(suffix)
    prompt = intro + haystack[:middle] + marker + haystack[middle:pad] + suffix
    outcome = completion(port, prompt, 28)
    outcome["found"] = target in outcome["preview"]
    return outcome


def qualify_chat(port):
    route = "/v1/chat/completions"
    model = query(port, "/v1/models")["data"][0]["id"]
    base = {"model": model, "temperature": 0, "max_tokens": 160}

    def reply(messages, **extra):
        return query(port, route, base | {"messages": messages} | extra)["choices"][0]["message"]

    reasoning = reply(
        [{"role": "user", "content": "Two teams have seven people each. Three people leave. Give the final count in one sentence."}],
        max_tokens=512,
        chat_template_kwargs={"reasoning_effort": "high", "enable_thinking": True},
    )
    lookup = {
        "type": "function",
        "function": {
            "name": "lookup_catalog",
            "description": "Look up an item in the internal test catalog.",
            "parameters": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]},
        },
    }
    messages = [{"role": "user", "content": "Use lookup_catalog to find the code for 'river'. Reply with the code only."}]
    settings = {"reasoning_effort": "off", "enable_thinking": False}
    asked = reply(messages, tools=[lookup], tool_choice="required", chat_template_kwargs=settings)
    calls = asked.get("tool_calls", [])
    completed = False
    if len(calls) == 1 and calls[0]["function"]["name"] == "lookup_catalog":
        messages.extend([asked, {
            "role": "tool", "tool_call_id": calls[0]["id"], "content": '{"code":"RIVER-247"}',
        }])
        answer = reply(messages, tools=[lookup], tool_choice="none", chat_template_kwargs=settings)
        completed = "RIVER-247" in (answer.get("content") or "")
    cache_args = {"prompt": "The following numbers are in ascending order: 1, 2, 3, 4.",
                  "n_predict": 1, "temperature": 0, "cache_prompt": True}
    query(port, "/completion", cache_args)
    cache_stats = query(port, "/completion", cache_args)["timings"]
    return {"reasoning_answer": bool(re.search(r"\b(?:11|eleven)\b", reasoning.get("content") or "", re.I)),
            "reasoning_exposed": bool(reasoning.get("reasoning_content")),
            "tools_roundtrip": completed,
            "cached_tokens": cache_stats.get("cache_n", 0)}


def run(config, *, gate, smoke, chat_eval, code_eval):
    _, shards = model_paths()
    model = shards[0][0]
    profile, idle, idle_gpu = preflight()
    port = config["port"]
    try:
        query(port, "/health", timeout=1)
    except urllib.error.HTTPError:
        raise RuntimeError(f"Port {port} is already serving HTTP") from None
    except OSError:
        pass
    else:
        raise RuntimeError(f"Port {port} is already serving HTTP")
    flags = [
        str(Path(config["server"]).expanduser()), "--host", "127.0.0.1", "--port", str(port),
        "--model", str(model), "--ctx-size", str(config["context"]), "--parallel",
        str(config["parallel"]), *config["args"],
    ]
    result = {"config": config, "timestamp": datetime.now().astimezone().isoformat(), "gpu_idle_pct": idle}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    RESULTS.mkdir(exist_ok=True)
    log_path = RESULTS / f"{stamp}-{config['id']}.log"
    result["server_log"] = log_path.name
    start = time.monotonic()
    environment = os.environ.copy()
    environment.pop("QWEN4_MTP_HEAD_ROWS", None)
    environment.pop("QWEN4_MTP_FIRST_DRAFT_CONTINUE_P", None)
    environment.pop("LLAMA_MOE_DECODE", None)
    environment.pop("GGML_METAL_TENSOR_DISABLE", None)
    if "mtp_head_rows" in config:
        environment["QWEN4_MTP_HEAD_ROWS"] = str(config["mtp_head_rows"])
    if "mtp_first_draft_continue_p" in config:
        environment["QWEN4_MTP_FIRST_DRAFT_CONTINUE_P"] = str(config["mtp_first_draft_continue_p"])
    if config.get("fused_moe"):
        environment["LLAMA_MOE_DECODE"] = "1"
    if config.get("metal_tensor_disabled"):
        environment["GGML_METAL_TENSOR_DISABLE"] = "1"
    with log_path.open("w") as log:
        server = subprocess.Popen(flags, cwd=ROOT, env=environment, stdout=log, stderr=log)
        guard = MemoryGuard(server, config["memory_cap_gib"] * GIB, idle_gpu)
        guard.thread.start()
        try:
            wait_ready(port, server)
            result["startup_s"] = time.monotonic() - start
            print(f"Server ready after {result['startup_s']:.2f} s", flush=True)
            prompts = QUESTIONS[:1] if smoke else QUESTIONS
            result["decode"] = []
            for i, question in enumerate(prompts):
                prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think></think>"
                sample = completion(port, prompt, 16 if smoke else 64, ignore_eos=True)
                result["decode"].append(sample)
                print(f"Decode {i + 1}/{len(prompts)}: {sample['timings']['predicted_per_second']:.2f} tok/s", flush=True)
            result["decode_median_tps"] = statistics.median(s["timings"]["predicted_per_second"] for s in result["decode"])
            result["ttft_median_ms"] = statistics.median(s["ttft_ms"] for s in result["decode"])
            if any((s["unique_sixgrams_fraction"] or 1) < 0.5 for s in result["decode"]):
                raise RuntimeError("Repeated output detected in decode samples")
            if not smoke:
                result["prefill"] = {}
                for length in (512, 2048):
                    result["prefill"][str(length)] = prefill(port, length)
            if config["parallel"] > 1:
                with ThreadPoolExecutor(max_workers=config["parallel"]) as pool:
                    start = time.monotonic()
                    futures = [pool.submit(completion, port, q, 64, ignore_eos=True)
                               for q in QUESTIONS[:config["parallel"]]]
                    samples = [future.result() for future in futures]
                result["concurrent_aggregate_tps"] = sum(s["timings"]["predicted_n"] for s in samples) / (time.monotonic() - start)
            if gate:
                per_slot = config["context"] // config["parallel"]
                result["needles"] = [needle(port, size) for size in (per_slot // 2, per_slot - 64)]
                if not all(s["found"] for s in result["needles"]):
                    raise RuntimeError("Long-context retrieval gate failed")
                if config["parallel"] > 1:
                    with ThreadPoolExecutor(max_workers=config["parallel"]) as pool:
                        result["concurrent_needles"] = []
                        for round_index in range(2):
                            futures = [pool.submit(needle, port, per_slot - 64,
                                       f"CATALOG-{47291 + round_index * config['parallel'] + i}")
                                       for i in range(config["parallel"])]
                            result["concurrent_needles"].extend(f.result() for f in futures)
                    if not all(s["found"] for s in result["concurrent_needles"]):
                        raise RuntimeError("Concurrent long-context retrieval gate failed")
                result["api_gates"] = qualify_chat(port)
                if not all(result["api_gates"].values()):
                    raise RuntimeError("Reasoning, tool round-trip or prompt caching gate failed")
            if chat_eval:
                from chat_workload import evaluate
                model_id = query(port, "/v1/models")["data"][0]["id"]

                def client(route, body, timeout):
                    return request(port, route, body, timeout)

                result["openai_chat"] = evaluate(client, model_id, config["parallel"])
            if code_eval:
                result["code_workload"] = code_workload(port)
            result["valid"] = True
        except (OSError, TimeoutError, ValueError, RuntimeError, KeyError) as error:
            detail = error.read().decode(errors="replace") if isinstance(error, urllib.error.HTTPError) else str(error)
            result.update(valid=False, error=detail)
        finally:
            guard.stop.set()
            guard.thread.join()
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    result.update(valid=False, error=f"Server {server.pid} did not drain after SIGINT")
            if guard.error:
                result.update(valid=False, error=guard.error)
            result["peak_rss_plus_gpu_delta_gib"] = round(guard.peak / GIB, 2)
            try:
                if power_profile() != profile:
                    raise RuntimeError("Power profile changed during the run")
            except RuntimeError as error:
                result.update(valid=False, error=str(error))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--gate", action="store_true", help="Run long-context retrieval")
    parser.add_argument("--smoke", action="store_true", help="Run a short bring-up check")
    parser.add_argument("--chat", action="store_true", help="Also run the shared OpenAI chat workload")
    parser.add_argument("--code-corpus", action="store_true", help="Run the installed oMLX code corpus at 1024 and 4096 tokens")
    args = parser.parse_args()
    with (ROOT / ".git/qwen4-gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for path in args.configs:
                result = run(json.loads(path.read_text()), gate=args.gate, smoke=args.smoke, chat_eval=args.chat, code_eval=args.code_corpus)
                with (ROOT / "ledger.jsonl").open("a") as ledger:
                    ledger.write(json.dumps(result) + "\n")
                print(json.dumps({k: v for k, v in result.items() if k not in ("decode", "prefill", "needles")}), flush=True)
                if not result["valid"]:
                    return 1
        except (OSError, ValueError, RuntimeError) as error:
            print(error, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
