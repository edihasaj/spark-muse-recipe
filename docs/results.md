# Results

Measured on 19 December 2026 on one DGX Spark (GB10, 121.6 GiB unified memory) with nothing else running.

- **Muse:** this recipe, temperature 1.0, as Meta recommends.
- **Qwen:** `nvidia/Qwen3.8-Flash-Next-FP4-Local` with its tuned coding setup: four slots, a 262,144-token context,
  MTP with four draft tokens, `medium` effort and temperature 0.6. Four slots is its practical limit on one Spark,
  because its KV cache holds about four full contexts.

## Agent tasks

Eight tasks were replayed from past commits of a private Python repository, twice each. The agent got the
repository as it was before the commit and a written task, and worked through the opencode CLI in its own
container. The tests that the original commit added then graded the result. The agent never saw those tests.

| Model, effort, sessions at once | Solved | Median | Slowest | Hit the 25 min limit | Failed tool calls | Existing tests broken |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash-Next, medium, 4 | 14 of 16 | 19.0 min | 25.0 min | 4 | 4 of 518 | 0 |
| Muse Glimmer 1.5, high, 4 | 14 of 16 | 6.9 min | 20.6 min | 0 | 3 of 666 | 0 |
| **Muse Glimmer 1.5, medium, 4** | **16 of 16** | **4.6 min** | 7.7 min | 0 | 0 of 460 | 0 |
| **Muse Glimmer 1.5, medium, 8** | 14 of 16 | **5.8 min** | 11.3 min | 0 | 0 of 448 | 0 |

Both misses at eight sessions, and both at high effort, are the same task, which Qwen also failed once. With 16 runs
per row, a difference of two solved tasks is within chance. The time difference is not: Muse was faster on every task.

Two of the four Qwen runs that hit the time limit had already solved the task. Three graded tests checked
behaviour that the written task never mentioned. They were removed for both models before any Muse result was
seen, which raised Qwen's score from 11 to 14. The Qwen runs were graded from trees rebuilt out of their event logs after
a grading bug; the two runs that had been graded normally gave the same result.

## Agent turns at about 90k tokens of context

Each session resends its whole context plus about 8,000 characters of new tool output and writes up to 500
tokens. Both models got the same text. Two values are two repeats.

| Sessions | Qwen, per session | Muse, per session | Qwen, first token | Muse, first token |
| --- | ---: | ---: | ---: | ---: |
| 1 | 53, 53 tok/s | 38, 29 tok/s | 3.1, 4.1 s | 1.6, 1.7 s |
| 4 | 18, 17 tok/s | 26, 28 tok/s | 7.7, 8.1 s | 5.4, 5.9 s |
| 8 | not possible | 19, 19 tok/s | not possible | 10.7, 10.7 s |

Reading about 90k new tokens per session ran at 2,040 tok/s on Qwen and 1,970 tok/s on Muse. Muse slows down on
longer prompts; see the next section. Qwen took 117 s at 244k in an earlier test of the same setup.

## Long context, up to 500k tokens

Run on 20 December with `bench/long_context.py`. The context is the source code of Python's standard library, with
40 short notes hidden at even depths. All notes look alike (`queue "heron-512" retries after 48310 ms`), so a right
answer needs the right note. Eight more notes only point to another note far away. The 500k column covers two
different documents.

| | About 250k tokens | About 500k tokens |
| --- | ---: | ---: |
| Find one note | 20 of 20 | 79 of 80 |
| Follow a note to another note | 4 of 4 | 16 of 16 |
| Say that a note does not exist | 3 of 3 | 6 of 6 |
| List every note with its value | 20 of 20 | 75 of 80 |
| Tool call with a value from a note | 1 of 1 | 2 of 2 |
| First token, new prompt | 186 s | 563 s |
| First token, next agent turn | 2.6–3.0 s | 4.4–4.9 s |
| Writing speed, next agent turn | 27–33 tok/s | 26–28 tok/s |
| Share of the KV cache, one session | 5.6% | 9.8% |

opencode 2.5.1 and Codex each sent a prompt of more than 275,000 tokens through this setup and got the right answer.
Both also waited 11 minutes for a first token from a test server, Codex with `stream_idle_timeout_ms = 1800000`.

### One long read beside other work

Three small sessions write answers and a new short request arrives every 10 seconds, while the server reads one
new 250k prompt. `--long-prefill-token-threshold 1024` is what `scripts/run.sh` now sets. vLLM applies it only while
other requests are present.

| | No cap | Cap of 1,024 |
| --- | ---: | ---: |
| New request, median wait | 86 s | **3.4 s** |
| New request, longest wait | 184 s | **5.4 s** |
| Small sessions during the read | 2 tok/s | **3–8 tok/s** |
| First token of the 250k prompt | 194 s | 206 s |

The cap does not change the agent turns above: 26–29 tok/s at four sessions and 19–20 at eight. It has one cost. When
eight new 86k contexts arrive at once, the median first token moves from 183 s to 351 s, because the server works on
all of them in turn. The last one finishes at the same time, after about 350 s.

## Short coding tasks

Eight small functions with hidden tests, run in a container without network access.

| | Qwen, medium | Muse, medium | Muse, high |
| --- | ---: | ---: | ---: |
| Correct | 24 of 24 | 56 of 56 | 24 of 24 |
| Correct per minute, 4 at once | 4.3 | 4.8 | 2.1 |
| Correct per minute, 8 at once | 3.8 | 11.7 | 2.1 |
| Correct per minute, 16 at once | not run | 14.4 | not run |
| Mean output tokens | 1,451 | 1,215 | 3,058 |

## Choosing the attention backend

Agent turns at about 40k tokens of context, four sessions:

| | Qwen | Muse, `triton` | Muse, `fa2` (default) |
| --- | ---: | ---: | ---: |
| Per session | 20 tok/s | 25 tok/s | **33 tok/s** |
| Time per turn | 33 s | 25 s | **19 s** |
| Reading new context | 2,080 tok/s | 1,920 tok/s | **2,300 tok/s** |
| KV cache | 1.1M tokens | **9.5M tokens** | 4.76M tokens |

## What this does not show

- The agent tasks come from one Python repository, with 16 runs per setting. Other languages and larger
  changes may behave differently.
- Speculative decoding depends on the text. Code drafts well; free prose is slower.
- Finding notes is easier than reasoning over 500k tokens of code. Only the first was measured.
- Nothing here was run for days. Treat long-term stability as untested.
