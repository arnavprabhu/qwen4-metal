#!/usr/bin/env python3
"""Streaming benchmark for the loopback Qwen4 server.

Reports TTFT (first non-empty content delta) and decode tokens/s after TTFT.
Token counts are counted from SSE content deltas, which is the same unit the
server streams; for exact token counts read usage in a non-stream request.
"""
import argparse
import json
import sys
import time
import urllib.request


def run(base, prompt, max_tokens, temperature=0.0):
    body = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "enable_thinking": False,
        "stream": True,
    }).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    deltas = 0
    chars = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                txt = d.get("content") or d.get("reasoning_content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    deltas += 1
                    chars += len(txt)
    total = time.perf_counter() - t0
    decode_s = max(1e-9, total - (ttft or 0))
    return {
        "prompt_chars": len(prompt),
        "max_tokens": max_tokens,
        "ttft_s": round(ttft or 0, 3),
        "total_s": round(total, 3),
        "stream_deltas": deltas,
        "chars": chars,
        "decode_deltas_per_s": round(deltas / decode_s, 2) if deltas > 1 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18090")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    for i in range(args.repeat):
        r = run(args.base, args.prompt, args.max_tokens)
        r["run"] = i
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
