# Changelog

## 0.2.0 — 20 December 2026

- Tested at 500,000 tokens of context, with the new `bench/long_context.py`.
- `scripts/run.sh` caps how much of each step one long new prompt may use (`LONG_PREFILL`, default 1024), so it no
  longer blocks the other sessions. Recreate the container to get it.
- README: client context limit and timeouts.

## 0.1.0 — 19 December 2026

- First release: pinned vLLM overlay, image, launch script, benchmarks and measured results for
  Muse Glimmer 1.5 30B NVFP4 on one DGX Spark.
