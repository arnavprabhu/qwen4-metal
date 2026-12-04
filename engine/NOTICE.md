# Notices

The quantized block layouts and scalar dequantization formulas in
`src/quant.cpp` follow the public GGUF/ggml format. ggml and llama.cpp are MIT
licensed:

```
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023-2026 The llama.cpp authors
```

The optional fast CPU path (`src/ggml_cpu_plugin.cpp`) calls exported ggml CPU
quantized-dot symbols from the installed Homebrew `ggml` CPU backend via
`dlopen`. No ggml source is vendored here.

The optional Metal path (`src/metal_plugin.cpp`) loads a separately built dylib
that implements `include/qwen4/kernel_api.h`.

The model weights are Apache-2.0, published by Qwen/Unsloth; they are not
included in this repository.
