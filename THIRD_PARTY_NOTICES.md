# Third-party notices

- **Qwen4-35B-A3B** originates with Qwen. The GGUF benchmarks use Unsloth's quantized releases. Model files are retrieved separately and follow the license published with each model. [Qwen model](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- **DFlash2** uses the separate RadixArk draft release. [RadixArk draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Splash** supplies the backend for the fastest profile. Its source and the context in the optional local optimization patch are covered by Splash's Apache 2.0 license. [Splash 1.7.6](https://github.com/incoai/splash/releases/tag/1.7.6) · [Apache 2.0 text](licenses/Splash-Apache-2.0.txt)
- **ggml and llama.cpp** provide the quantization formats and interfaces used by the standalone engine and the upstream integration patches. The ggml authors' MIT notice is included here. [Engine notices](engine/NOTICE.md) · [MIT text](licenses/llama.cpp-MIT.txt)
- **oMLX and MLX** provide a benchmark reference. The oQ4e weights and publisher tokenizer are separate downloads. [oMLX](https://github.com/jundot/omlx) · [oQ4e model](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)

This repository is an independent performance project. The upstream licenses above apply to their respective projects and files.
