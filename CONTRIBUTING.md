# Contributing to Qwen4 Metal

## Report a result

Use the [benchmark report](https://github.com/arnavprabhu/qwen4-metal/issues/new?template=benchmark.yml) for measured results. Include the Mac chip, GPU core count, unified memory, macOS version, backend revision, model revision, quantization, prompt length, and concurrency. Share the launch configuration and the relevant sanitized ledger rows.

Run a control before and after a candidate. Use the same prompts and generation length in each run. Report decode and prefill separately and include time to first token, peak observed memory, and context checks when available. The [serving guide](docs/serving.md) has the benchmark commands.

## Submit a change

Keep the change focused and explain which path it affects. For a Metal or quantization change, include a scalar or existing-backend parity check and note any change in precision. Use a draft pull request when results are still in progress.

Keep model weights, downloaded fixtures, credentials, and private prompts out of commits and public logs.
