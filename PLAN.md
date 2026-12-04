# Qwen4 inference on Apple M5 Pro

The target is local GGUF serving speed with the existing Unsloth UD-Q4_K_XL weights. Measure single-stream decode, concurrent aggregate decode, prompt processing, time to first token, and startup. Start with an 8,192-token single-stream context and 50 GiB measurement cap, chosen for the first qualification run on this 64 GiB Mac. Preserve the checkpoint and f16 KV by default.

| Local time | Experiment | Result |
| --- | --- | --- |
| 2026-12-03 21:01 CST | Host inventory | Mac17,9, macOS 27.2.1 (26B131), M5 Pro with 18 CPU and 20 GPU cores, 64 GiB unified memory, AC power mode 2. oMLX is running on loopback port 8000. |
| 2026-12-03 21:03 CST | Checkpoint inventory | Both UD-Q4_K_XL shard files present. The Hub pins 36,239,364,384 text-weight bytes at revision a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3. Installed llama.cpp build 12774 at 171527522 contains the qwen4exp and qwen4exp MTP graphs. |
| 2026-12-03 21:06 CST | Metal ceiling probe | Nine-sample medians after warmup: 274.85 GB/s blit traffic, 31.12 TFLOPS at FP16 4096³, 29.64 TFLOPS at 8192³. GPU idle samples were [36, 0, 0, 0, 0, 0, 0, 0, 0]. |
| 2026-12-03 21:08 CST | Homebrew reference bring-up | Build 171527522 rejected the checkpoint tokenizer with `unknown pre-tokenizer type: 'qwen4'`. The released checkpoint requires the Qwen4 registration merged in ggml-org/llama.cpp#33626. Switched the reference to commit 59b716523f1ba73be12a9f0f51eb4c072b7fa523, which descends from that merge. |
| 2026-12-03 21:08 CST | Comparative target | Added oMLX 0.8.5rc2 with mlx-community/Qwen4-35B-A3B-oQ4e-mtp at 1818a053e7a73515b84be7661dd628c4db7e375f. The model started downloading at 21:07 CST. |
| 2026-12-03 21:13–21:16 CST | Released GGUF reference and MTP controls | Reference decode medians 54.94, 55.37, and 57.15 tok/s. MTP-1 reached 61.19 and MTP-2 reached 65.65 tok/s. Short chat and prefill had larger variance, and the MTP runs regressed some prefill measurements. Retain MTP-2 as a decode option pending qualification. |
| 2026-12-03 21:16 CST | Native oMLX oQ4e bring-up | Checkpoint download complete. The app rejected the official model type `qwen4_moe` and its custom tokenizer. Prepared a separate loader-alias entry with symlinks to the weights and the publisher's built-in-tokenizer export. |
| 2026-12-03 21:18–21:19 CST | Custom MTP output shortlist | Full head 67.30, shortlist 68.54, full head 68.30 tok/s on the same local build. All six raw outputs and six chat outputs matched the first control. The margin was inside noise and 2,048-token prefill declined from 1,175 to 1,153 tok/s. Keep the patch as an experiment without enabling it by default. |
