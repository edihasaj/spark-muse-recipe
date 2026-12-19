# Muse Glimmer 1.5 on one DGX Spark

A tested recipe for running Meta's [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
as a coding worker on a single NVIDIA DGX Spark: the official NVFP4 weights, the DFlash-2 drafter, and vLLM
with two open pull requests that matter on Spark's GPU.

**In our agent test it solved 30 of 32 real repository tasks at medium effort: 16 of 16 with four sessions at once,
and 14 of 16 with eight. The median task took 4.6 and 5.8 minutes.** The model it replaced, Qwen3.8 Flash-Next,
solved 14 of 16 at a median of 19 minutes on the same Spark with four sessions, its limit.

| Same Spark, same tasks | Qwen3.8 Flash-Next FP4 | Muse Glimmer 1.5 NVFP4 |
| --- | ---: | ---: |
| Agent tasks solved, 4 at a time | 14 of 16 | **16 of 16** |
| Median time per agent task | 19.0 min | **4.6 min** |
| Agent tasks solved, 8 at a time | not possible (4 slots) | **14 of 16, median 5.8 min** |
| Agent turn at about 90k context, 1 session | **53 tok/s** | 29–38 tok/s |
| Agent turn at about 90k context, 4 sessions | 17–18 tok/s each | **26–28 tok/s each** |
| Agent turn at about 90k context, 8 sessions | not possible (4 slots) | **19 tok/s each** |
| KV cache | about 1.1M tokens | **4.76M tokens** |

Qwen is still faster for a single session, and it reads very long new prompts faster. See
[the full results](docs/results.md), including how the tasks were chosen and what the test does not show.

## Run it

You need one DGX Spark, Docker, and about 50 GB of free disk space. Stop any other model first: the server
reserves 80% of the Spark's memory.

```sh
git clone https://github.com/edihasaj/spark-muse-recipe.git && cd spark-muse-recipe
./scripts/make_overlay.sh                          # patched vLLM Python files, checked by hash
./scripts/download.sh                              # 19.3 GB of pinned weights
docker build -t spark-muse:20261219 image

mkdir -p ~/.config/muse && (umask 077; openssl rand -hex 32 > ~/.config/muse/api_key)
KEY_FILE=~/.config/muse/api_key ./scripts/run.sh   # creates the container
docker start muse-glimmer                          # the first start compiles kernels: allow 5 minutes
```

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/.config/muse/api_key)" -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5","reasoning_effort":"medium","messages":[{"role":"user","content":"What is 17 + 25?"}]}'
```

The server listens on `127.0.0.1:8000`. Set `BIND` and `PORT` to publish it elsewhere, and keep it on a
private network.

## What the recipe sets

| Setting | Value | Reason |
| --- | --- | --- |
| Attention | FlashAttention with the split-KV kernel from [vLLM #75863](https://github.com/vllm-project/vllm/pull/75863) | 32% faster per session than the Triton setup at 4 agent sessions |
| KV cache | BF16 (unquantized) | The kernel needs it, and 4.76M tokens is already plenty |
| Drafter | DFlash-2, 7 draft tokens | The pull request's recommended depth |
| Sessions | 8, up to 524,288 tokens each | All eight fit in the KV cache at full length, so none is evicted |
| Reasoning effort | `medium` unless the client asks | Solved as many tasks as `high` or more in our test, with half the output |
| Video input | off | Profiling it added minutes to every start |

The image also patches the chat template. Meta's version returns an error for `reasoning_effort` values
`none` and `minimal`, which some coding clients send, and it thinks at `xhigh` when a client sends nothing.

`./scripts/run.sh triton` starts the alternative: Triton attention, an FP8 KV cache with twice the capacity, and
adaptive verification, based on [tonyd2wild's recipe](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark).

## Measure it yourself

```sh
cd bench
python3 agent_turns.py --model muse-glimmer-1.5 --key-file ~/.config/muse/api_key \
  --corpus /path/to/a/large/python/repo --output /tmp/turns.json --sessions 1 4 8 --temperature 1.0
python3 trial_bench.py coding --model muse-glimmer-1.5 --key-file ~/.config/muse/api_key \
  --output /tmp/coding.json --sessions 4 8 --effort medium --temperature 1.0
```

`agent_turns.py` imitates a coding agent: every session resends a long cached context plus new tool output.
`trial_bench.py coding` runs generated code only in a container without network access.

## Status

This was tested on 19 December 2026, one day after the model's release. Both vLLM pull requests were still
open, so the recipe pins exact commits and checks every patched file. Once they are merged, a stock vLLM
nightly should be enough.

## Credits

- Meta: the [model, the NVFP4 weights and the drafter](https://huggingface.co/collections/meta-models/muse-glimmer-15).
- [vLLM](https://github.com/vllm-project/vllm), with [#75696](https://github.com/vllm-project/vllm/pull/75696) by
  ruanslv and [#75863](https://github.com/vllm-project/vllm/pull/75863) by kkkamur07.
- [tonyd2wild](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark): the kernel and compilation
  settings, the Triton setup and the adaptive verification change.

This repository contributes the combination, the chat template patch, the benchmarks and the measurements. It
contains no weights. See [third-party notices](THIRD_PARTY_NOTICES.md).
