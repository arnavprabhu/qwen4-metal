"""Apply pinned backend options consistently for benchmarks and serving."""

import os


_OPTIONS = {
    "mtp_head_rows": "QWEN4_MTP_HEAD_ROWS",
    "mtp_first_draft_continue_p": "QWEN4_MTP_FIRST_DRAFT_CONTINUE_P",
    "fused_moe": "LLAMA_MOE_DECODE",
    "metal_tensor_disabled": "GGML_METAL_TENSOR_DISABLE",
    "metal_decode_nsg": "QWEN4_METAL_DECODE_NSG",
    "metal_k_ext": "QWEN4_METAL_K_EXT",
    "mtp_cache_only": "QWEN4_MTP_CACHE_ONLY",
    "qsa_full_pool_mask": "QWEN4_QSA_FULL_POOL_MASK",
    "mtp_draft_argmax": "QWEN4_MTP_DRAFT_ARGMAX",
    "dflash_next_mix": "QWEN4_DFLASH_NEXT_MIX",
    "dflash_narrow_draft": "QWEN4_DFLASH_NARROW_DRAFT",
}


def backend_environment(config):
    environment = os.environ.copy()
    for key, variable in _OPTIONS.items():
        environment.pop(variable, None)
        value = config.get(key)
        if value:
            environment[variable] = "1" if value is True else str(value)
    return environment
