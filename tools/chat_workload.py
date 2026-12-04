"""Common streaming chat workload used for both GGUF and oMLX."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import statistics
import time

from benchmark import QUESTIONS


def chat(request, model_id, prompt, max_tokens=64):
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 47,
        "max_tokens": max_tokens,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    parts = []
    first = last = usage = None
    start = time.monotonic()
    with request("/v1/chat/completions", body, 300) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice["delta"]
                text = delta.get("content") or delta.get("reasoning_content") or ""
                if text:
                    last = time.monotonic()
                    first = last if first is None else first
                    parts.append(text)
    if first is None or usage is None or usage["completion_tokens"] < 2 or last <= first:
        raise RuntimeError("Missing content, decoded token usage, or a measurable generation span")
    output = "".join(parts)
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "ttft_ms": (first - start) * 1000,
        "wall_ms": (time.monotonic() - start) * 1000,
        "decode_tps": (usage["completion_tokens"] - 1) / (last - first),
        "digest": hashlib.sha256(output.encode()).hexdigest(),
        "preview": output[:100],
    }


def evaluate(request, model_id, parallel=1):
    prompts = [q + " Write at least 120 words." for q in QUESTIONS]
    single = []
    for prompt in prompts:
        sample = chat(request, model_id, prompt)
        single.append(sample)
        print(f"Chat {len(single)}/{len(prompts)}: {sample['decode_tps']:.2f} tok/s", flush=True)
    result = {
        "samples": single,
        "median_decode_tps": statistics.median(s["decode_tps"] for s in single),
        "median_ttft_ms": statistics.median(s["ttft_ms"] for s in single),
    }
    if parallel > 1:
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [pool.submit(chat, request, model_id, q) for q in prompts[:parallel]]
            streams = [future.result() for future in futures]
        result["concurrent_tokens_per_second"] = sum(s["completion_tokens"] for s in streams) / (time.monotonic() - start)
    return result
