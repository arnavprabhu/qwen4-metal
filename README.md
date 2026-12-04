# Qwen4 GGUF serving on M5 Pro

This project targets the Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL` checkpoint already downloaded by oMLX. The pins in [configs/model.json](configs/model.json) identify both text-weight shards. The two serving paths share that checkpoint.

## Fast GGUF serving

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

This server owns GGUF loading, Qwen4 tokenization, the inference graph, the hybrid sequence state and the OpenAI-compatible API. The launcher uses eight worker threads. The CPU path groups the eight routed experts into two parallel jobs per layer when compatible ggml dot kernels are present. The experimental Metal plug-in also implements Q8_0, Q4_K, Q5_K and Q6_K projections. Its build command is `make -C optimizations/native-metal` and it can be selected with `--metal-lib "$PWD/optimizations/native-metal/build/libqwen4-kernels.dylib"`. The benchmarks and correctness results are in [engine/docs/RESULTS.md](engine/docs/RESULTS.md).

The [fused expert kernels](kernel/README.md) can also run in the pinned upstream backend. Use `./tools/build_moe_backend.sh` and `python3 tools/serve.py --config configs/llama-moe-fused.json` to select the experimental fused graph. [Kernel validation](kernel/RESULTS.md) covers fixtures from the actual GGUF and the same-build control comparison.

## Results and reproducibility

- [Run ledger](ledger.jsonl) records individual GGUF samples, timings, and output digests.
- [Native oMLX 0.8.5 results](results/omlx-oq4e-085-mtp.json) include native throughput and the common streaming chat workload. They use the original oQ4e weights and tokenizer with the app’s embedded MTP enabled during the test.
- [Experiment history](PLAN.md) and [hardware ceilings](THEORY.md) record settings, limitations and measured bandwidth.
- [Neural Engine probe](optimizations/ane/README.md) measures one shared expert with the CPU, GPU, and ANE options in Core ML.
