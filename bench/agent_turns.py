#!/usr/bin/env python3
"""Agent-turn benchmark for one isolated vLLM worker: cold context, then cached turns.

An agent worker resends its whole conversation every turn. Each session gets its own
slice of a public source tree as context (same characters for every model, so the work is
the same whatever the tokenizer). Phase 0 sends every context cold, all at once. Then, for
each load in --sessions, that many sessions send one more turn (old context + new tool
output) at the same time and write up to --max-tokens.

  agent_turns.py --model M --key-file K --output /abs.json --corpus DIR \
      --context-chars 400000 --sessions 1 4 8 --effort medium

Stores timings, counters and hashes only; never the key, prompts or generated text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import uuid

from trial_bench import Monitor, concurrent, gated, pct, stream_chat, strip

SYSTEM = ('You are a senior engineer working inside a coding agent. Read the repository files and tool output, '
          'then answer precisely with code. Follow the existing conventions and handle errors explicitly.')
ASKS = (
    'Write a complete pytest module covering the public functions in the last file shown, with edge cases.',
    'Refactor the longest function in the last file shown into smaller functions and print the full new code.',
    'Add type hints, docstrings and input validation to every function in the last file shown; print the full new file.',
    'Write a new module that wraps the main class in the last file shown with retries, logging and a small CLI.',
)


def corpus(root: Path) -> str:
    files = sorted(p for p in root.rglob('*.py') if p.is_file())
    if not files:
        raise SystemExit(f'no .py files in {root}')
    return ''.join(f'\n### FILE {p.relative_to(root)}\n{p.read_text(errors="replace")}' for p in files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', default='http://127.0.0.1:8000')
    parser.add_argument('--model', required=True)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--context-chars', type=int, default=400_000)
    parser.add_argument('--tool-chars', type=int, default=8_000)
    parser.add_argument('--sessions', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--max-tokens', type=int, default=500)
    parser.add_argument('--effort', default='medium')
    parser.add_argument('--temperature', type=float, default=0.6)
    args = parser.parse_args()
    key = args.key_file.read_text().strip()
    text = corpus(args.corpus)
    total = max(args.sessions)
    turns = len(args.sessions) * args.repeats
    need = total * (args.context_chars + turns * args.tool_chars)
    if len(text) < need:
        raise SystemExit(f'corpus has {len(text)} characters, need {need}')
    nonce = uuid.uuid4().hex[:8]
    extra_at = total * args.context_chars
    chats = [[{'role': 'system', 'content': f'[{nonce}-{i}] {SYSTEM}'},
              {'role': 'user', 'content': 'Repository files:\n' + text[i * args.context_chars:(i + 1) * args.context_chars]
               + '\n\nReply with the single word READY.'}] for i in range(total)]
    sent = [0] * total

    def send(i: int, max_tokens: int) -> dict:
        payload = {'model': args.model, 'stream': True, 'max_tokens': max_tokens, 'temperature': args.temperature, 'seed': i,
                   'reasoning_effort': args.effort, 'stream_options': {'include_usage': True}, 'messages': chats[i]}
        row = stream_chat(args.base, key, payload, timeout=3600)
        row['session'] = i
        row['answer_chars'] = len(row['text'])
        return strip(row)

    def add_turn(i: int) -> None:
        start = extra_at + (i * turns + sent[i]) * args.tool_chars
        chats[i] += [{'role': 'assistant', 'content': 'READY'},
                     {'role': 'user', 'content': 'Tool output:\n' + text[start:start + args.tool_chars] + '\n\n' + ASKS[(i + sent[i]) % len(ASKS)]}]
        sent[i] += 1

    reports: list[dict] = []

    def record(phase: str, n: int, rows: list[dict], wall: float, mon: Monitor) -> None:
        ok = [r for r in rows if not r['error'] and r['usage']]
        out = sum(r['usage']['completion_tokens'] for r in ok)
        rep = {'phase': phase, 'sessions': n, 'ok': len(ok), 'wall_s': wall,
               'prompt_tokens_mean': statistics.mean([r['usage']['prompt_tokens'] for r in ok]) if ok else None,
               'cached_share': sum(r.get('cached_tokens', 0) for r in ok) / max(1, sum(r['usage']['prompt_tokens'] for r in ok)),
               'ttft_median_s': pct([r['ttft'] for r in ok], .5), 'ttft_max_s': pct([r['ttft'] for r in ok], 1),
               'decode_tps_median': pct([r['decode_tps'] for r in ok], .5), 'decode_tps_min': min((r['decode_tps'] for r in ok if r['decode_tps']), default=None),
               'output_tokens': out, 'aggregate_tps': out / wall, 'turn_median_s': pct([r['end'] for r in ok], .5),
               'prefill_tps': sum(r['usage']['prompt_tokens'] - r.get('cached_tokens', 0) for r in ok) / max((r['ttft'] or 0 for r in ok), default=1) if ok else None,
               'errors': [r['error'] for r in rows if r['error']], **mon.summary(), 'rows': rows}
        reports.append(rep)
        print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in rep.items() if k != 'rows'}), flush=True)
        args.output.write_text(json.dumps({'schema': 1, 'mode': 'agent-turn', 'model': args.model, 'effort': args.effort,
                                           'context_chars': args.context_chars, 'tool_chars': args.tool_chars, 'reports': reports}, indent=1) + '\n')

    gated(args.base, key)
    with Monitor(args.base, key) as mon:
        # Same effort as the turns: templates render it into the system prompt, so a change drops the cache.
        rows, wall = concurrent(total, lambda i: send(i, 8))
    record('cold', total, rows, wall, mon)
    for n in args.sessions:
        for _ in range(args.repeats):
            gated(args.base, key)
            for i in range(n):
                add_turn(i)
            with Monitor(args.base, key) as mon:
                rows, wall = concurrent(n, lambda i: send(i, args.max_tokens))
            record('turn', n, rows, wall, mon)


if __name__ == '__main__':
    main()
