# Qwen4 inference on Apple M5 Pro

The target is local GGUF serving speed with the existing Unsloth UD-Q4_K_XL weights. Measure single-stream decode, concurrent aggregate decode, prompt processing, time to first token, and startup. Start with an 8,192-token single-stream context and 50 GiB measurement cap, chosen for the first qualification run on this 64 GiB Mac. Preserve the checkpoint and f16 KV by default.

| Local time | Experiment | Result |
| --- | --- | --- |
| 2026-12-03 21:01 CST | Host inventory | Mac17,9, macOS 27.2.1 (26B131), M5 Pro with 18 CPU and 20 GPU cores, 64 GiB unified memory, AC power mode 2. oMLX is running on loopback port 8000. |
| 2026-12-03 21:03 CST | Checkpoint inventory | Both UD-Q4_K_XL shard files present. The Hub pins 36,239,364,384 text-weight bytes at revision a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3. Installed llama.cpp build 12774 at 171527522 contains the qwen4exp and qwen4exp MTP graphs. |
