# Qwen4 Metal

![Qwen4 Metal benchmarks on an Apple M5 Pro](docs/media/qwen4-metal.svg)

[![GitHub release](https://img.shields.io/github/v/release/arnavprabhu/qwen4-metal?label=release&color=0f766e)](https://github.com/arnavprabhu/qwen4-metal/releases/latest)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon-334155)](#requirements)
[![Results](https://img.shields.io/badge/benchmarks-raw%20runs-334155)](ledger.jsonl)

Run **Qwen4-35B-A3B locally on Apple Silicon**. This project pairs Unsloth's GGUF with RadixArk's DFlash2 draft on Splash Metal, and includes a standalone inference runtime, custom Metal kernels, and reproducible comparisons with llama.cpp and oMLX.

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Serving guide](docs/serving.md) · [Kernel source](kernel/src/moe_decode.metal)

## Quick start

### Requirements

- An Apple Silicon Mac. The published speed profile was qualified on an M5 Pro with 64 GiB of unified memory and macOS 27.2.1.
- [Splash CLI 1.7.6](https://github.com/incoai/splash/releases/tag/1.7.6), Python 3.11+, and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli). The pinned profile uses the Apple Silicon Homebrew path. See the [serving guide](docs/serving.md) for other backends.
- About 33 GB of disk space for the IQ4_XS weights and draft. Sign in with `hf auth login` if the draft repository requires authentication.

### Download and serve

Install the CLI with `brew install incoai/tap/splash`. The reference configuration expects version 1.7.6. Confirm with `splash --version`.

```sh
git clone https://github.com/arnavprabhu/qwen4-metal.git
cd qwen4-metal

hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --local-dir ~/.omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --include 'UD-IQ4_XS/*.gguf' --local-dir .build/dflash-target-iq4

python3 tools/serve.py --config best-dflash2.json
```

The OpenAI-compatible API listens on `http://127.0.0.1:18125/v1`. Send a request from another terminal.

```sh
curl -sS http://127.0.0.1:18125/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
    "messages": [{"role": "user", "content": "Explain why the Moon has phases."}],
    "reasoning_effort": "none",
    "max_tokens": 128
  }'
```

Choose the [four-request profile](configs/splash-dflash2-iq4-xs-resident-c4.json) for concurrency, [streamed PLE](configs/splash-dflash2-iq4-xs.json) for lower memory use, or [the original UD-Q4_K_XL](configs/splash-dflash2-xl-resident-ple.json) if you already have the oMLX download. Pass the chosen file to `--config`. IQ4_XS uses lower-precision weights and can change generated text.

## Benchmark results

| Serving profile | Short chat | Decode after 4K of code |
|:--|--:|--:|
| oMLX 0.8.5 · oQ4e · MTP | 83.4 tok/s | 32.8 tok/s |
| Custom llama.cpp · UD-Q4_K_XL · MTP | 73.1 tok/s | 68.1 tok/s |
| Splash · UD-Q4_K_XL · DFlash2 | 116.7 tok/s | 98.1 tok/s |
| **Splash · UD-IQ4_XS · DFlash2 · resident PLE** | **127.5 tok/s** | **104.4 tok/s** |

The table reports 64-token generations. Short-chat runs use six prompts. The GGUF DFlash2 rows report medians across repeated speed runs, and the 4K column measures decode after prompt processing. The backends use the checkpoint and draft listed in each row.

- **Sustained decode.** The resident IQ4_XS profile ran at 110.2 tok/s across 6,144 generated tokens. The benchmark memory guard observed 43.85 GiB.
- **Concurrency.** Four simultaneous chats reached 215.7 tok/s aggregate. All eight near-8K retrieval requests passed across two rounds.
- **Qualification.** The selected profile passed 4K and near-8K retrieval, reasoning, a tool call round trip, and prompt-cache reuse. The launch profiles serve text and set an 8,192-token request limit.

```sh
python3 tools/benchmark.py best-dflash2.json --gate --chat --code-corpus --long-decode
```

The 4K code comparison uses the corpus bundled with `/Applications/oMLX.app`. See the [full run ledger](ledger.jsonl), [oMLX baseline](results/omlx-oq4e-085-mtp.json), and [experiment notes](PLAN.md) for settings, controls, and rejected candidates.

## Project map

| Area | What you can run |
|:--|:--|
| [Serving and benchmarks](docs/serving.md) | Pinned DFlash2 and MTP profiles, GGUF and MLX comparisons, and qualification commands |
| [Standalone engine](engine/README.md) | GGUF loading, tokenization, Qwen4 graph execution, and an OpenAI-compatible API |
| [Metal kernels](kernel/README.md) | Fused routed-expert decode, scalar reference tests, and llama.cpp integration |
| [Neural Engine probe](optimizations/ane/README.md) | Core ML placement, timing, and precision for a real shared expert |
| [Performance model](THEORY.md) | Measured bandwidth, compute ceilings, and decode traffic estimates |

The published speed profile uses Splash Metal. The standalone runtime and patched backends have their own [results](engine/docs/RESULTS.md) and [experiment log](PLAN.md).

## Contribute

Reproductions on other Apple Silicon chips and measurements of kernel changes are welcome. Include the model revision, quantization, context length, and adjacent controls when reporting throughput. [Contribution guide](CONTRIBUTING.md)

Model weights are downloaded separately. Model, draft, runtime, and upstream patch attribution are in [third-party notices](THIRD_PARTY_NOTICES.md).
