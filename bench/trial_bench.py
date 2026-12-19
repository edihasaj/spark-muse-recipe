#!/usr/bin/env python3
"""Model trial benchmark for one isolated vLLM worker: decode, coding and long-context.

Runs on the Spark that hosts the worker. Stores timings, counters, hashes and test
outcomes only; never the key, prompts or generated text. Generated code runs only
after the timing window, in a networkless, read-only, resource-limited container.

  trial_bench.py decode  --model M --key-file K --output /abs.json --sessions 1 4 8 16
  trial_bench.py coding  --model M --key-file K --output /abs.json --sessions 1 8 16 --rounds 1
  trial_bench.py longctx --model M --key-file K --output /abs.json --lengths 32000 131072 --concurrency 1
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid
from urllib.parse import urlsplit

from coding_tasks import RUNNER, TASKS, prompt as coding_prompt

SANDBOX_IMAGE = 'python:3.12-slim'
DECODE_TASKS = (
    'Explain, step by step, how a B-tree insertion with node splitting works, with a worked example.',
    'Write a detailed design for a rate-limited job queue with retries, dead letters and observability.',
    'Describe how TCP congestion control evolved from Tahoe to BBR, comparing the algorithms.',
    'Write a long Python tutorial on asyncio covering tasks, cancellation, timeouts and structured concurrency.',
)


def available_gib() -> float:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 2**20
    raise ValueError('no MemAvailable')


def metrics(base: str, key: str) -> dict:
    request = urllib.request.Request(base + '/metrics', headers={'Authorization': 'Bearer ' + key})
    with urllib.request.urlopen(request, timeout=5) as reply:
        text = reply.read().decode()
    out = {}
    for label, name in (('running', 'num_requests_running'), ('waiting', 'num_requests_waiting'), ('kv', 'kv_cache_usage_perc'),
                        ('preemptions', 'num_preemptions_total'), ('prompt', 'prompt_tokens_total'), ('output', 'generation_tokens_total')):
        values = [float(l.rsplit(' ', 1)[1]) for l in text.splitlines() if re.match(r'^vllm:' + name + r'(\{|\s)', l)]
        if values:
            out[label] = sum(values)
    return out


class Monitor:
    """Samples worker gauges and host RAM while a batch runs."""

    def __init__(self, base: str, key: str):
        self.base, self.key = base, key
        self.samples: list[dict] = []
        self.errors: list[str] = []
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.halt.is_set():
            try:
                row = metrics(self.base, self.key)
                row['available_gib'] = available_gib()
                self.samples.append(row)
            except Exception as exc:  # noqa: BLE001 - recorded, never hidden
                self.errors.append(type(exc).__name__)
            self.halt.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.halt.set()
        self.thread.join(timeout=6)

    def summary(self) -> dict:
        s = self.samples
        return {'peak_running': max((r.get('running', 0) for r in s), default=0),
                'peak_waiting': max((r.get('waiting', 0) for r in s), default=0),
                'peak_kv': max((r.get('kv', 0) for r in s), default=0),
                'min_available_gib': min((r['available_gib'] for r in s), default=None),
                'monitor_errors': len(self.errors)}


def stream_chat(base: str, key: str, payload: dict, timeout: float = 3600) -> dict:
    """Streams one chat completion; returns timings, usage and the answer text (kept in memory only)."""
    parts = urlsplit(base)
    row: dict = {'status': None, 'error': None, 'ttft': None, 'first_content': None, 'end': None, 'usage': None, 'finish': None}
    content: list[str] = []
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    start = time.monotonic()
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload).encode(),
                     {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        reply = conn.getresponse()
        row['status'] = reply.status
        if reply.status != 200:
            reply.read()
            raise ValueError(f'HTTP {reply.status}')
        for raw in reply:
            line = raw.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            item = json.loads(line[6:])
            if item.get('usage'):
                row['usage'] = item['usage']
            for choice in item.get('choices', []):
                delta = choice.get('delta', {})
                text = delta.get('content') or ''
                thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                if (text or thought or delta.get('tool_calls')) and row['ttft'] is None:
                    row['ttft'] = time.monotonic() - start
                if text and row['first_content'] is None:
                    row['first_content'] = time.monotonic() - start
                content.append(text)
                if choice.get('finish_reason'):
                    row['finish'] = choice['finish_reason']
    except Exception as exc:  # noqa: BLE001
        row['error'] = type(exc).__name__ + ':' + str(exc)[:120]
    finally:
        row['end'] = time.monotonic() - start
        conn.close()
    row['text'] = ''.join(content)
    usage = row['usage'] or {}
    out_tokens = usage.get('completion_tokens') or 0
    if row['ttft'] is not None and out_tokens > 1 and row['end'] > row['ttft']:
        row['decode_tps'] = (out_tokens - 1) / (row['end'] - row['ttft'])
    else:
        row['decode_tps'] = None
    if row['ttft'] and usage.get('prompt_tokens'):
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
        row['cached_tokens'] = cached
        row['prefill_tps'] = (usage['prompt_tokens'] - cached) / row['ttft']
    return row


def gated(base: str, key: str) -> None:
    m = metrics(base, key)
    if m.get('running') or m.get('waiting'):
        raise SystemExit('Worker not idle; refusing to measure')


def concurrent(n: int, fn) -> tuple[list, float]:
    barrier = threading.Barrier(n)

    def job(i):
        barrier.wait(timeout=60)
        return fn(i)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=n) as pool:
        rows = list(pool.map(job, range(n)))
    return rows, time.monotonic() - start


def pct(values: list[float], q: float):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, math.ceil(len(values) * q) - 1)]


def strip(row: dict) -> dict:
    text = row.pop('text', '')
    row['answer_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    return row


# ---------------------------------------------------------------- decode
def run_decode(args, key: str) -> list[dict]:
    reports = []
    for n in args.sessions:
        gated(args.base, key)
        nonce = uuid.uuid4().hex[:8]

        def one(i):
            payload = {'model': args.model, 'stream': True, 'max_tokens': args.max_tokens, 'temperature': 0.6, 'seed': i,
                       'stream_options': {'include_usage': True},
                       'chat_template_kwargs': {'enable_thinking': False},
                       'messages': [{'role': 'user', 'content': f'[{nonce}-{i}] ' + DECODE_TASKS[i % len(DECODE_TASKS)]}]}
            return strip(stream_chat(args.base, key, payload))
        with Monitor(args.base, key) as mon:
            rows, wall = concurrent(n, one)
        ok = [r for r in rows if not r['error'] and r['usage']]
        total = sum(r['usage']['completion_tokens'] for r in ok)
        rep = {'sessions': n, 'ok': len(ok), 'wall_s': wall, 'aggregate_tps': total / wall,
               'per_stream_decode_tps_median': statistics.median([r['decode_tps'] for r in ok if r['decode_tps']]) if ok else None,
               'per_stream_decode_tps_min': min((r['decode_tps'] for r in ok if r['decode_tps']), default=None),
               'ttft_median_s': statistics.median([r['ttft'] for r in ok]) if ok else None,
               'errors': [r['error'] for r in rows if r['error']], **mon.summary(), 'rows': rows}
        reports.append(rep)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rep.items() if k != 'rows'}), flush=True)
        save(args, reports)
    return reports


# ---------------------------------------------------------------- coding
def validate(name: str, code: str) -> dict:
    owned = 'muse-trial-check-' + uuid.uuid4().hex
    cmd = ['docker', 'run', '--rm', '-i', '--name', owned, '--network', 'none', '--read-only', '--cpus', '1', '--memory', '256m',
           '--pids-limit', '64', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--entrypoint', 'python3',
           SANDBOX_IMAGE, '-I', '-S', '-c', RUNNER]
    try:
        reply = subprocess.run(cmd, input=json.dumps({'name': name, 'code': code}), text=True, capture_output=True, timeout=30)
        lines = [l for l in reply.stdout.splitlines() if l.startswith('WORKHORSE_RESULT:')]
        if len(lines) != 1:
            return {'passed': False, 'sandbox_error': True, 'rc': reply.returncode}
        return json.loads(lines[0].split(':', 1)[1])
    except subprocess.TimeoutExpired:
        return {'passed': False, 'timeout': True}
    finally:
        subprocess.run(['docker', 'rm', '-f', owned], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)


def run_coding(args, key: str) -> list[dict]:
    reports = []
    for rnd in range(args.rounds):
        for n in args.sessions:
            gated(args.base, key)
            offset = rnd * 3 + n

            def one(i):
                name, text = coding_prompt(i + offset)
                payload = {'model': args.model, 'stream': True, 'max_tokens': args.max_tokens, 'temperature': args.temperature,
                           'seed': 1000 * rnd + i, 'reasoning_effort': args.effort, 'stream_options': {'include_usage': True},
                           'messages': [{'role': 'user', 'content': text}]}
                row = stream_chat(args.base, key, payload)
                row['fixture'] = name
                return row
            with Monitor(args.base, key) as mon:
                rows, wall = concurrent(n, one)
            for row in rows:  # executed only after the timing window
                row['check'] = validate(row['fixture'], row['text']) if row['finish'] == 'stop' and not row['error'] else {'passed': False, 'not_finished': row['finish']}
                strip(row)
            ok = [r for r in rows if r['check'].get('passed')]
            out_tokens = sum((r['usage'] or {}).get('completion_tokens', 0) for r in rows)
            rep = {'round': rnd, 'sessions': n, 'passed': len(ok), 'wall_s': wall, 'validated_per_min': len(ok) * 60 / wall,
                   'output_tps': out_tokens / wall, 'latency_p50_s': pct([r['end'] for r in rows], .5),
                   'latency_p95_s': pct([r['end'] for r in rows], .95),
                   'per_stream_decode_tps_median': statistics.median([r['decode_tps'] for r in rows if r['decode_tps']] or [0]),
                   'by_fixture': {name: [r['check'].get('passed', False) for r in rows if r['fixture'] == name] for name, _ in TASKS},
                   'not_finished': sum(1 for r in rows if r['finish'] != 'stop'), **mon.summary(), 'rows': rows}
            reports.append(rep)
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rep.items() if k not in ('rows', 'by_fixture')}), flush=True)
            save(args, reports)
    return reports


# ---------------------------------------------------------------- long context
FILLER = ('alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo '
          'sierra tango uniform victor whiskey xray yankee zulu').split()


def haystack(target_tokens: int, seed: int, words_per_token: float) -> tuple[str, dict]:
    rnd = random.Random(seed)
    n_words = int(target_tokens * words_per_token)
    sentences, needles = [], {}
    names = ['cobalt', 'saffron', 'juniper']
    depths = {0.1: names[0], 0.5: names[1], 0.9: names[2]}
    marks = {int(n_words * d): name for d, name in depths.items()}
    count = 0
    while count < n_words:
        length = rnd.randint(8, 18)
        sentences.append(' '.join(rnd.choice(FILLER) for _ in range(length)) + '.')
        for mark, name in list(marks.items()):
            if count <= mark < count + length:
                code = str(rnd.randint(100000, 999999))
                needles[name] = code
                sentences.append(f'Remember this: the vault code for project {name} is {code}.')
                marks.pop(mark)
        count += length
    return ' '.join(sentences), needles


def calibrate(args, key: str) -> float:
    sample = ' '.join(FILLER * 40)
    body = json.dumps({'model': args.model, 'prompt': sample}).encode()
    req = urllib.request.Request(args.base + '/tokenize', body, {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as reply:
        tokens = json.load(reply)['count']
    return len(sample.split()) / tokens


def run_longctx(args, key: str) -> list[dict]:
    ratio = calibrate(args, key) * 0.93  # leave room for sentence punctuation and needles
    reports = []
    for length in args.lengths:
        for n in args.concurrency:
            gated(args.base, key)
            base_seed = random.SystemRandom().randint(1, 2**31)

            def one(i):
                text, needles = haystack(length, base_seed + i, ratio)
                question = ('\n\nThree vault codes appear in the text above, for projects cobalt, saffron and juniper. '
                            'Reply with exactly three lines in the form "project: code" and nothing else.')
                payload = {'model': args.model, 'stream': True, 'max_tokens': args.max_tokens, 'temperature': 0,
                           'reasoning_effort': 'low', 'stream_options': {'include_usage': True},
                           'messages': [{'role': 'user', 'content': f'Session {base_seed + i}.\n' + text + question}]}
                row = stream_chat(args.base, key, payload, timeout=7200)
                found = {name: code in row['text'] for name, code in needles.items()}
                row['needles_found'] = sum(found.values())
                row['needles_total'] = len(needles)
                return strip(row)
            with Monitor(args.base, key) as mon:
                rows, wall = concurrent(n, one)
            ok = [r for r in rows if not r['error'] and r['usage']]
            rep = {'target_tokens': length, 'concurrency': n, 'ok': len(ok), 'wall_s': wall,
                   'prompt_tokens': [r['usage']['prompt_tokens'] for r in ok],
                   'ttft_s': [round(r['ttft'], 1) for r in ok if r['ttft']],
                   'prefill_tps_each': [round(r['prefill_tps']) for r in ok if r.get('prefill_tps')],
                   'aggregate_prefill_tps': sum(r['usage']['prompt_tokens'] for r in ok) / max(r['ttft'] or 0 for r in ok) if ok else None,
                   'decode_tps_median': statistics.median([r['decode_tps'] for r in ok if r['decode_tps']] or [0]),
                   'needles': f"{sum(r['needles_found'] for r in rows)}/{sum(r['needles_total'] for r in rows)}",
                   'errors': [r['error'] for r in rows if r['error']], **mon.summary(), 'rows': rows}
            reports.append(rep)
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rep.items() if k != 'rows'}), flush=True)
            save(args, reports)
    return reports


def save(args, reports: list[dict]) -> None:
    args.output.write_text(json.dumps({'schema': 1, 'mode': args.mode, 'model': args.model, 'base': args.base,
                                       'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                       'fixtures_sha256': hashlib.sha256(Path(__file__).with_name('coding_tasks.py').read_bytes()).hexdigest(),
                                       'reports': reports}, indent=1) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('decode', 'coding', 'longctx'))
    parser.add_argument('--base', default='http://127.0.0.1:8000')
    parser.add_argument('--model', required=True)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sessions', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--effort', default='medium')
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--lengths', type=int, nargs='+', default=[32000])
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1])
    args = parser.parse_args()
    parts = urlsplit(args.base)
    if parts.scheme != 'http' or not args.output.is_absolute():
        parser.error('use an http:// worker URL and an absolute output path')
    if any(not 1 <= n <= 64 for n in args.sessions + args.concurrency):
        parser.error('session limits are 1..64')
    args.max_tokens = args.max_tokens or {'decode': 1024, 'coding': 8192, 'longctx': 2048}[args.mode]
    key = args.key_file.read_text().strip()
    {'decode': run_decode, 'coding': run_coding, 'longctx': run_longctx}[args.mode](args, key)


if __name__ == '__main__':
    main()
