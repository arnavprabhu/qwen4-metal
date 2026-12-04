# Hardware ceilings

Apple lists 307 GB/s peak unified-memory bandwidth for M5 Pro. The model card lists 40 decoder blocks, with 30 Gated DeltaNet layers and 10 sparse attention layers. The MoE router selects 8 of 256 routed experts per token in addition to the shared expert. The Engram table is random-access and the MTP block is optional. Compute the decode traffic from tensor metadata and charge only the rows that are actually looked up. Sparse attention still needs to scan the block index at growing context lengths.

The measured copy and GEMM bandwidth and exact tensor accounting are recorded below when available.

[Apple technical specifications](https://support.apple.com/en-us/126318) · [Pinned Unsloth model card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3)
