# Serving and reproducing the benchmarks

This project serves Unsloth Qwen4-35B-A3B on the M5 Pro. The pins in [configs/model.json](../configs/model.json) identify the original UD-Q4_K_XL text-weight shards already downloaded by oMLX.

Run the commands from the repository root.

## DFlash2 on Metal

The DFlash2 profiles use Splash 1.7.6 with the pinned RadixArk draft and an 8,192-token request limit. The single-request speed profile uses Unsloth's UD-IQ4_XS with the PLE embedding table resident in memory.

```sh
python3 tools/serve.py --config best-dflash2.json
```

Use `http://127.0.0.1:18125/v1` and model ID `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`. Send `reasoning_effort: "none"` for a direct answer. The launcher serves text and tool calls. The verifier adapts its row count online, so details of greedy output can vary at near ties. The `verify-all` profile keeps the verification width fixed.

Use [the four-request profile](../configs/splash-dflash2-iq4-xs-resident-c4.json) for concurrent throughput or [the streamed-PLE profile](../configs/splash-dflash2-iq4-xs.json) to reduce memory use. The original UD-Q4_K_XL is available with [resident PLE](../configs/splash-dflash2-xl-resident-ple.json) or [streamed PLE](../configs/splash-dflash2-xl.json). UD-IQ4_XS is a separate, lower-precision checkpoint and can produce different text.

The resident IQ4 run median was 127.5 tok/s for short chat and 104.4 tok/s after 4K of code across three speed runs. Its continuous qualification reached 110.2 tok/s over 6,144 generated tokens. The four-request profile reached 215.7 tok/s aggregate over short chats and passed eight 8,128-token concurrent retrieval requests. See [the run ledger](../ledger.jsonl) and [experiment history](../PLAN.md).

```sh
python3 tools/benchmark.py best-dflash2.json --gate --chat --code-corpus --long-decode
```

If you need to fetch the pinned draft and the faster IQ4 target:

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --local-dir ~/.omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --include 'UD-IQ4_XS/*.gguf' --local-dir .build/dflash-target-iq4
```

The optional oQ4e comparison uses the same MLX weight files as oMLX. Splash also needs the publisher's compatibility tokenizer. Prepare a local symlink directory with:

```sh
hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --include 'tokenizer-compat/*' --local-dir .build/omlx-compat-tokenizer
python3 tools/prepare_splash_mlx.py
python3 tools/serve.py --config configs/splash-dflash2-mlx-oq4e.json
```

The separate llama.cpp experiment converts the RadixArk draft to GGUF and captures the next block's attention mixer, the representation the draft was trained on. Build and run it with:

```sh
./tools/build_decode_backend.sh --dflash2
uv run --no-project --with .build/llama-dflash/gguf-py python tools/convert_dflash2.py
python3 tools/serve.py --config configs/llama-dflash2-xl-next-mix.json
```

A custom [Splash build](../tools/build_splash_dflash.sh) also supports a smaller draft-only vocabulary with full-vocabulary fallback. The narrowed draft was slower in the measured A/B/A comparison. The paired configs use the prefixes `splash-dflash2-iq4-xs-custom-control` and `splash-dflash2-iq4-xs-custom-vocab`.

The Splash-compatible Q4 projection experiment keeps the fused down/inject projections in Q8_0. It gave the fastest 1K code continuation among the first-pass runs. The separately re-quantized model can change the target output.

```sh
./tools/fetch_reference.sh
python3 tools/build_decode_quant.py --output-head --splash
python3 tools/serve.py --config configs/splash-dflash2-q4-head-compatible.json
```

## Custom llama.cpp MTP backend

```sh
./tools/build_decode_backend.sh
python3 tools/serve.py
```

The launcher binds `127.0.0.1:18124`. Use the base URL `http://127.0.0.1:18124/v1` and model ID `Qwen4-35B-A3B-UD-Q4_K_XL`. The 8,192-token configuration is intended for one simultaneous request. The backend uses a cache-only draft graph for short MTP catch-up batches and a GPU argmax that returns the proposed token ID.

For the original backend or two simultaneous 8,192-token requests, download the pinned binary with `./tools/fetch_reference.sh`. Launch either `configs/mtp-2.json` or `configs/llama-mtp-2-concurrent.json` with `python3 tools/serve.py --config`.

Run the controlled throughput and 8K API checks with:

```sh
python3 tools/benchmark.py best-config.json --gate --chat --code-corpus
```

## Lower-precision GPU decode

The Q4-dense variant re-quantizes selected Q8_0 projections in a separate GGUF. The Q4-dense-head variant also re-quantizes the vocabulary projection shared by the target and draft. The generated model manifest records each changed tensor and the file SHA-256. Both variants can change generated text.

```sh
./tools/fetch_reference.sh
python3 tools/build_decode_quant.py --output-head
python3 tools/serve.py --config configs/qwen4-metal-mtp-1-q4-dense-head.json
```

One draft proposal gave the highest short-chat throughput. Use `configs/qwen4-metal-mtp-2-q4-dense-head.json` for decode after the 4K code prompt. Both settings passed the 8K retrieval and API checks.

## Standalone runtime and Metal kernels

```sh
./engine/scripts/build.sh
./engine/scripts/serve.sh
```

This server owns GGUF loading, Qwen4 tokenization, the inference graph, the hybrid sequence state and the OpenAI-compatible API. The launcher uses eight worker threads. The CPU path groups the eight routed experts into two parallel jobs per layer when compatible ggml dot kernels are present. The experimental Metal plug-in also implements Q8_0, Q4_K, Q5_K and Q6_K projections. Its build command is `make -C optimizations/native-metal` and it can be selected with `--metal-lib "$PWD/optimizations/native-metal/build/libqwen4-kernels.dylib"`. The benchmarks and correctness results are in [engine/docs/RESULTS.md](../engine/docs/RESULTS.md).

The [fused expert kernels](../kernel/README.md) can also run in the pinned upstream backend. Use `./tools/build_moe_backend.sh` and `python3 tools/serve.py --config configs/llama-moe-fused.json` to select the experimental fused graph. [Kernel validation](../kernel/RESULTS.md) covers fixtures from the actual GGUF and the same-build control comparison.

## Results and reproducibility

- [Run ledger](../ledger.jsonl) records individual GGUF samples, timings, and output digests.
- [Native oMLX 0.8.5 results](../results/omlx-oq4e-085-mtp.json) include native throughput and the common streaming chat workload. They use the original oQ4e weights and tokenizer with the app’s embedded MTP enabled during the test.
- [Experiment history](../PLAN.md) and [hardware ceilings](../THEORY.md) record settings, limitations and measured bandwidth.
- [Neural Engine probe](../optimizations/ane/README.md) measures one shared expert with the CPU, GPU, and ANE options in Core ML.
