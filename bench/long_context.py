#!/usr/bin/env python3
"""Long-context benchmark for one isolated vLLM worker: cold read, recall, tool call, agent turns, neighbours.

Fills the context with Python source and hides short notes in it at even depths. All notes look alike, so a
right answer needs the right note, not just any note. Two documents are used:

  A  read cold at full length with nothing else running, then questioned.
  B  read cold at half length and questioned, then extended to full length while small sessions run beside it
     and a new short request arrives every 10 seconds (both are also timed alone first), then questioned again.

  long_context.py --model M --key-file K --output /abs.json --corpus /usr/lib/python3.12 --tokens 500000

Allow about 35 minutes for 500,000 tokens on a DGX Spark. --only neighbours skips the questions and reads half
the length cold beside the small sessions, in about 5 minutes. Stores timings, counters and scores only; never the
key, prompts or generated text.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import threading
import time
import urllib.request
import uuid

from agent_turns import ASKS, SYSTEM, corpus
from trial_bench import DECODE_TASKS, Monitor, concurrent, gated, stream_chat, strip

TOOLS = [{'type': 'function', 'function': {
    'name': 'set_retry', 'description': 'Set the retry time of one queue. Call it only when asked to set a retry time.',
    'parameters': {'type': 'object', 'required': ['queue', 'milliseconds'],
                   'properties': {'queue': {'type': 'string'}, 'milliseconds': {'type': 'integer'}}}}}]
READY = '\n\nThat is the code so far. Reply with the single word READY.'


def post(base: str, key: str, path: str, payload: dict, timeout: float = 3600) -> dict:
    request = urllib.request.Request(base + path, json.dumps(payload).encode(),
                                     {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def cut(base: str, key: str, model: str, text: str, tokens: int) -> str:
    """The longest prefix of text, to within 0.2%, that the server counts as at most `tokens` tokens."""
    size = min(len(text), tokens * 4)
    for _ in range(8):
        count = post(base, key, '/tokenize', {'model': model, 'prompt': text[:size], 'add_special_tokens': False})['count']
        if count <= tokens and (count >= tokens * 0.998 or size == len(text)):
            return text[:size]
        size = min(len(text), int(size * tokens / count * 0.9995))
    raise SystemExit(f'could not cut the corpus to {tokens} tokens; is it large enough?')


def plant(text: str, seed: int, notes: int, linked: int) -> tuple[list[str], dict, dict]:
    """Insert the notes at even depths. Returns the two halves, {queue: (ms, half)} and {linked queue: (ms, half)}."""
    rnd = random.Random(seed)
    ids = rnd.sample(range(100, 1000), notes + linked)
    plain = {f'heron-{i}': rnd.randint(1000, 99999) for i in ids[:notes]}
    names = list(plain)
    spots = [((k + 0.5) / notes, f'# OPS NOTE: queue "{q}" retries after {ms} ms.', q, ms, plain) for k, (q, ms) in enumerate(plain.items())]
    links: dict = {}
    for k, i in enumerate(ids[notes:]):
        # the link sits 23% of the document away from the note it points at, inside the same half
        target = names[(k * notes // linked + 1) % notes]
        at = (names.index(target) + 0.5) / notes
        depth = at + 0.23 if (at % 0.5) < 0.25 else at - 0.23
        spots.append((depth, f'# OPS NOTE: queue "wren-{i}" copies the retry time of queue "{target}".', f'wren-{i}', plain[target], links))
    out, last, answers = [[], []], 0, ({}, {})
    for depth, line, queue, ms, kind in sorted(spots, key=lambda s: s[0]):
        at = text.index('\n', int(len(text) * depth)) + 1
        half = int(depth >= 0.5)
        if half and not out[1]:
            middle = text.index('\n', len(text) // 2) + 1
            out[0].append(text[last:middle])
            last = middle
        out[half].append(text[last:at] + line + '\n')
        last = at
        answers[kind is links][queue] = (ms, half)
    out[1].append(text[last:])
    return [''.join(part) for part in out], answers[0], answers[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:8000')
    parser.add_argument('--model', required=True)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=500_000)
    parser.add_argument('--notes', type=int, default=40)
    parser.add_argument('--linked', type=int, default=8)
    parser.add_argument('--neighbours', type=int, default=3)
    parser.add_argument('--effort', default='medium')
    parser.add_argument('--questions-at-once', type=int, default=4)
    parser.add_argument('--only', choices=('neighbours',))
    args = parser.parse_args()
    key = args.key_file.read_text().strip()
    gated(args.base, key)
    source = corpus(args.corpus)
    reports: list[dict] = []
    common = {'model': args.model, 'temperature': 0, 'reasoning_effort': args.effort, 'tools': TOOLS}

    def keep(row: dict) -> None:
        reports.append(row)
        print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items() if k != 'misses'}), flush=True)
        args.output.write_text(json.dumps({
            'schema': 1, 'model': args.model, 'effort': args.effort, 'tokens': args.tokens, 'corpus_chars': len(source),
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'reports': reports}, indent=1) + '\n')

    def read(phase: str, messages: list[dict], part: str) -> None:
        """Send one more part of the document and time the first token; the session then continues from it."""
        messages.append({'role': 'user', 'content': part + READY})
        with Monitor(args.base, key) as mon:
            row = strip(stream_chat(args.base, key, {**common, 'stream': True, 'stream_options': {'include_usage': True},
                                                     'max_tokens': 400, 'messages': messages}, timeout=7200))
        usage = row['usage'] or {}
        keep({'phase': phase, 'error': row['error'], 'prompt_tokens': usage.get('prompt_tokens'), 'cached_tokens': row.get('cached_tokens'),
              'ttft_s': row['ttft'], 'read_tps': row.get('prefill_tps'), **mon.summary()})
        if row['error']:
            raise SystemExit('the read failed: ' + row['error'])
        messages.append({'role': 'assistant', 'content': 'READY'})

    def ask(messages: list[dict], question: str, max_tokens: int = 6000) -> dict:
        start = time.monotonic()
        reply = post(args.base, key, '/v1/chat/completions', {**common, 'max_tokens': max_tokens, 'messages': messages + [{'role': 'user', 'content': question}]})
        message = reply['choices'][0]['message']
        calls = [c['function'] for c in message.get('tool_calls') or []]
        return {'text': message.get('content') or '', 'calls': calls, 'seconds': time.monotonic() - start}

    def question_all(phase: str, messages: list[dict], plain: dict, links: dict, halves: int) -> None:
        near = {q: v for q, v in plain.items() if v[1] < halves}
        far = {q: v for q, v in links.items() if v[1] < halves}
        absent = [f'heron-{i}' for i in range(100, 1000) if f'heron-{i}' not in plain][::300]
        only = ' Answer from the OPS NOTE comments in the code above. Reply with the number only, or NOT FOUND if no note gives it.'
        jobs = [('single', q, str(ms)) for q, (ms, _) in near.items()] + [('linked', q, str(ms)) for q, (ms, _) in far.items()]
        jobs += [('absent', q, None) for q in absent]

        def one(job):
            kind, queue, want = job
            got = ask(messages, f'After how many milliseconds does queue "{queue}" retry?' + only)
            numbers = re.findall(r'\d{4,5}', got['text'].replace(',', ''))
            good = (numbers == [want]) if want else (not numbers and 'NOT FOUND' in got['text'].upper())
            return kind, queue, good and not got['calls'], got['seconds']
        with ThreadPoolExecutor(args.questions_at_once) as pool:
            rows = list(pool.map(one, jobs))
        listing = ask(messages, 'List every queue named "heron-..." that has an OPS NOTE, one per line as "queue: milliseconds", in the order the notes appear.', 12000)
        pairs = re.findall(r'(heron-\d{3})\W+(\d{4,5})', listing['text'].replace(',', ''))
        queue, (ms, _) = list(near.items())[len(near) // 3]
        call = ask(messages, f'Look up the retry time of queue "{queue}" in the OPS NOTE comments, then set the retry time of queue "lark-1" to the same value with the tool.')
        want = {'queue': 'lark-1', 'milliseconds': ms}
        score = {kind: f'{sum(r[2] for r in rows if r[0] == kind)}/{sum(r[0] == kind for r in rows)}' for kind in ('single', 'linked', 'absent')}
        order = list(near)
        keep({'phase': phase, **score, 'listed': f'{sum(near.get(q, (None,))[0] == int(v) for q, v in dict(pairs).items())}/{len(near)}',
              'listed_in_order': [q for q, _ in pairs] == order, 'tool_call': len(call['calls']) == 1 and call['calls'][0]['name'] == 'set_retry' and json.loads(call['calls'][0]['arguments']) == want,
              'seconds_per_question': sum(r[3] for r in rows) / len(rows),
              'misses': [{'kind': r[0], 'depth': round(order.index(r[1]) / len(order), 2) if r[1] in near else None} for r in rows if not r[2]]})

    def turn(phase: str, messages: list[dict]) -> None:
        """A normal agent step: 8,000 characters of new tool output, then up to 500 tokens of work."""
        rows = []
        for k in range(3):
            at = (k * 131 + 7) * 8000 % (len(source) - 8000)
            step = messages + [{'role': 'user', 'content': f'Tool output {uuid.uuid4().hex}:\n{source[at:at + 8000]}\n\n{ASKS[k]}'}]
            rows.append(strip(stream_chat(args.base, key, {**common, 'stream': True, 'stream_options': {'include_usage': True},
                                                           'max_tokens': 500, 'messages': step})))
        keep({'phase': phase, 'errors': [r['error'] for r in rows if r['error']], 'prompt_tokens': (rows[0]['usage'] or {}).get('prompt_tokens'),
              'ttft_s': [round(r['ttft'], 2) for r in rows if r['ttft']], 'decode_tps': [round(r['decode_tps'], 1) for r in rows if r['decode_tps']]})

    def small(i: int, stop: threading.Event | None) -> list[dict]:
        """One small session: repeats 400-token answers until told to stop (once when stop is None)."""
        rows = []
        while True:
            rows.append(strip(stream_chat(args.base, key, {
                'model': args.model, 'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': 400, 'temperature': 0.6,
                'reasoning_effort': args.effort, 'messages': [{'role': 'user', 'content': f'Session {uuid.uuid4().hex}. {DECODE_TASKS[i % 4]}'}]})))
            if stop is None or stop.is_set():
                return rows

    def arrival() -> dict:
        return strip(stream_chat(args.base, key, {
            'model': args.model, 'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': 20, 'temperature': 0,
            'reasoning_effort': args.effort, 'messages': [{'role': 'user', 'content': f'Request {uuid.uuid4().hex}. What is 17 + 25?'}]}))

    def neighbours(phase: str, per_session: list[list[dict]], arrivals: list[dict]) -> None:
        rows = [r for session in per_session for r in session]
        waits = sorted(round(r['ttft'], 1) for r in arrivals if r['ttft'])
        keep({'phase': phase, 'sessions': len(per_session), 'answers': len(rows), 'errors': [r['error'] for r in rows + arrivals if r['error']],
              'decode_tps': sorted(round(r['decode_tps'], 1) for r in rows if r['decode_tps']), 'new_requests': len(arrivals),
              'new_request_wait_s': {'median': waits[len(waits) // 2], 'max': waits[-1]} if waits else None})

    def read_beside(phase: str, messages: list[dict], part: str) -> None:
        """Time small sessions and a new request alone, then again while one large part is being read."""
        neighbours('small sessions alone', concurrent(args.neighbours, lambda i: small(i, None))[0], [arrival()])
        stop = threading.Event()
        with ThreadPoolExecutor(args.neighbours + 1) as pool, ThreadPoolExecutor(200) as arriving:
            running = [pool.submit(small, i, stop) for i in range(args.neighbours)]
            time.sleep(3)
            reading = pool.submit(read, phase, messages, part)
            waits = []
            while not reading.done():
                time.sleep(10)
                if not reading.done():
                    waits.append(arriving.submit(arrival))
            stop.set()
            neighbours('small sessions during that read', [r.result() for r in running], [w.result() for w in waits])
            reading.result()

    def document(skip: float) -> tuple[list[str], dict, dict]:
        seed = random.SystemRandom().randint(1, 2**31)
        text = cut(args.base, key, args.model, source[int(len(source) * skip):], args.tokens - 40 * (args.notes + args.linked))
        return plant(text, seed, args.notes, args.linked)

    def session() -> list[dict]:
        return [{'role': 'system', 'content': f'Session {uuid.uuid4().hex}. {SYSTEM}'}]

    if args.only:
        parts, _, _ = document(0.7)
        read_beside(f'cold read, half length, with {args.neighbours} small sessions beside it', session(), parts[0])
        return

    parts, plain, links = document(0.0)
    chat = session()
    read('A: cold read, full length', chat, ''.join(parts))
    turn('A: agent turns at full length', chat)
    question_all('A: recall at full length', chat, plain, links, 2)

    parts, plain, links = document(0.45)
    chat = session()
    read('B: cold read, half length', chat, parts[0])
    turn('B: agent turns at half length', chat)
    question_all('B: recall at half length', chat, plain, links, 1)

    read_beside(f'B: second half, with {args.neighbours} small sessions beside it', chat, parts[1])
    question_all('B: recall at full length', chat, plain, links, 2)


if __name__ == '__main__':
    main()
