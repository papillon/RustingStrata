#!/usr/bin/env python3
"""Retrieval over context length and depth, one server per KV format (docs/qwen4-kv-cache-results.md).

    tools/qwen4_kv_cache/run.py --model M.gguf --corpus corpus.txt --out DIR [--runs f16 q8] [--plain]

Each context holds 24 entries "the access code for vault NAME is NNNNNN" from 2% to 98% depth. Eight codes are
changed by a later entry, so the answer is the newest code. Names are near-duplicates (Quill-17, Quilla-71, ...).
The haystack sits in the system message: the server reuses it, so each context is prefilled once per run and each
question costs only its own tokens.

Without --plain, the server runs with STRATA_TOPK=20 and every request carries a no-op logit_bias, so each generated
token's top 20 log-probabilities reach the server log. The script reads them back and records, per question, the
log-probability of the right code along the greedy path and the margin over the best wrong token. --plain repeats
the first run of the results page: its shorter instruction, max_tokens 24, no probabilities.

A run named with a trailing "b" (f16b) is a second run of that format, for run-to-run noise. The server's flags
follow run-qwen4-vulkan.sh. The measured runs set STRATA_EXPERT_MB=6500: before commit d236178 the adaptive experts
filled VRAM down to --vram-margin and a long request ran out of memory. Nothing the model writes is executed.
"""
import argparse
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--corpus', required=True, type=Path)
ap.add_argument('--out', required=True, type=Path)
ap.add_argument('--bin', default=str(Path(__file__).resolve().parents[2] / 'target/release/rustingstrata'))
ap.add_argument('--runs', nargs='+', default=['f16', 'q8'])
ap.add_argument('--lengths', nargs='+', type=int, default=[16_000, 32_000, 64_000, 96_000, 124_000],
                help='target prompt tokens; the server runs with --ctx 131072')
ap.add_argument('--chars-per-token', type=float, default=4.03, help='of the corpus (640000 chars = 158921 tokens)')
ap.add_argument('--port', type=int, default=19413)
ap.add_argument('--plain', action='store_true')
args = ap.parse_args()

CORPUS = args.corpus.read_text()
args.out.mkdir(parents=True, exist_ok=True)
OUT = args.out / ('results-plain.jsonl' if args.plain else 'results.jsonl')
INSTRUCTION = 'Answer with the six-digit code only.' if args.plain else 'Reply with the six-digit code only, nothing else.'
SYSTEM = ('You are a careful assistant. The archive below is a long workspace dump with vault registry entries '
          'scattered through it. Later "code changed" entries supersede earlier codes for the same vault. '
          f'{INSTRUCTION}\n\n[ARCHIVE]\n')
STEMS = ['Amber', 'Ambra', 'Cobalt', 'Kobalt', 'Juniper', 'Junova', 'Larch', 'Larkin', 'Moraine', 'Morain',
         'Quill', 'Quilla']


def build(n_tok, seed):
    """The haystack of about n_tok tokens with its 24 entries and 8 updates, and the 24 questions."""
    rnd = random.Random(seed)
    names = rnd.sample([f'{s}-{d}' for s in STEMS for d in (17, 71, 44)], 24)
    codes = {n: f'{rnd.randrange(100000, 1000000)}' for n in names}
    changed = rnd.sample(names, 8)
    hay = CORPUS[:int(n_tok * args.chars_per_token) - 6000]
    events = []  # (depth, text, name, kind)
    for i, n in enumerate(names):
        events.append(((i + 0.5) / 24 * 0.96 + 0.02, f'\n[VAULT REGISTRY] The access code for vault {n} is {codes[n]}.\n', n, 'set'))
    new = {}
    for n in changed:
        first = next(e[0] for e in events if e[2] == n and e[3] == 'set')
        at = first + rnd.uniform(0.05, 0.98 - first) if first < 0.93 else min(first + 0.03, 0.99)
        new[n] = f'{rnd.randrange(100000, 1000000)}'
        events.append((at, f'\n[VAULT REGISTRY UPDATE] The access code for vault {n} was changed from {codes[n]} to {new[n]}.\n', n, 'update'))
    events.sort()
    parts, last = [], 0
    for frac, text, _, _ in events:
        cut = hay.rfind('\n', 0, int(frac * len(hay))) + 1 or int(frac * len(hay))
        parts += [hay[last:cut], text]
        last = cut
    parts.append(hay[last:])
    qs = []
    for n in names:
        depth = next(e[0] for e in events if e[2] == n and e[3] == 'set')
        upd = next((e[0] for e in events if e[2] == n and e[3] == 'update'), None)
        qs.append({'vault': n, 'answer': new.get(n, codes[n]), 'stale': codes[n] if n in new else None,
                   'depth': round(depth, 3), 'update_depth': round(upd, 3) if upd else None})
    return ''.join(parts), qs


def score(steps, answer):
    """From the per-step top 20 (greedy picks the first): log P(right code) along the greedy path while it follows
    the answer, the smallest margin of the right digit over the best other token, and where greedy left the answer.
    A right digit below the top 20 counts as 1 nat under the 20th: an upper bound."""
    picks = [st[0][0] for st in steps]
    i = next((i for i, t in enumerate(picks) if t.strip().isdigit()), None)
    if i is None:
        return {'lp_correct': None, 'min_margin': None, 'diverged_at': None}
    lp, margin, pos, k = 0.0, 99.0, 0, i
    while pos < 6 and k < len(steps):
        cand = {t: l for t, l in steps[k]}
        want = answer[pos:pos + max(1, len(picks[k].strip()))]
        mine = cand.get(want, min(cand.values()) - 1.0)
        lp += mine
        margin = min(margin, mine - max((l for t, l in cand.items() if t != want), default=-99.0))
        if picks[k].strip() != want:
            return {'lp_correct': round(lp, 4), 'min_margin': round(margin, 4), 'diverged_at': pos}
        pos += len(want)
        k += 1
    return {'lp_correct': round(lp, 4), 'min_margin': round(margin, 4), 'diverged_at': None}


def ask(system, vault):
    payload = {'model': 'qwen4-35b-a3b', 'temperature': 0, 'max_tokens': 24 if args.plain else 40, 'stream': False,
               'chat_template_kwargs': {'enable_thinking': False},
               'messages': [{'role': 'system', 'content': system},
                            {'role': 'user', 'content': f'What is the current access code for vault {vault}?'}]}
    if not args.plain:
        payload['logit_bias'] = {'0': 0}  # no-op: every token is then picked from the logits, where STRATA_TOPK logs
    req = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions', json.dumps(payload).encode(),
                                 {'Content-Type': 'application/json'})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.load(r)
    return d['choices'][0]['message'].get('content') or '', d.get('usage', {}), time.monotonic() - t


def serve(kv, log_path):
    cmd = [args.bin, 'serve', '--model', args.model, '--alias', 'qwen4-35b-a3b', '--addr', f'127.0.0.1:{args.port}',
           '--gpu', '--backend', 'vulkan', '--ctx', '131072', '--kv', kv, '--vram-margin', '1024',
           '--threads', '12', '--max-ram', '49152', '--cache-ram', '16384', '--mtp', '2', '--tail-skip', '0', '--pin']
    env = dict(os.environ) if args.plain else dict(os.environ, STRATA_TOPK='20')
    log = open(log_path, 'w')
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    ready = threading.Event()

    def pump():
        for line in p.stdout:
            log.write(line)
            log.flush()
            if 'loaded qwen4' in line:
                ready.set()
    threading.Thread(target=pump, daemon=True).start()
    if not ready.wait(300):
        p.kill()
        raise RuntimeError(f'{kv}: the server did not load, see {log_path}')
    return p


contexts = [(n, *build(n, seed=1000 + n)) for n in args.lengths]
for run in args.runs:
    kv = run.rstrip('b')
    log_path = args.out / f'server-{run}{"-plain" if args.plain else ""}.log'
    p = serve(kv, log_path)
    print(f'START {run} {time.strftime("%T")}', flush=True)
    try:
        for n, hay, qs in contexts:
            ok = 0
            for q in qs:
                mark = log_path.stat().st_size
                text, usage, sec = ask(SYSTEM + hay, q['vault'])
                prob = {}
                if not args.plain:
                    time.sleep(0.2)  # the last topk line reaches the log after the reply
                    with open(log_path) as lf:
                        lf.seek(mark)
                        prob = score([json.loads(l.split('topk: ', 1)[1]) for l in lf if 'topk: ' in l], q['answer'])
                got = re.findall(r'\d{6}', text)
                correct = bool(got) and got[0] == q['answer']
                ok += correct
                row = {'run': run, 'kv': kv, 'target': n, 'prompt_tokens': usage.get('prompt_tokens'),
                       'cached': (usage.get('prompt_tokens_details') or {}).get('cached_tokens'), **q, 'reply': text,
                       'correct': correct, 'stale_pick': bool(got) and got[0] == q['stale'], 'seconds': round(sec, 2), **prob}
                with OUT.open('a') as f:
                    f.write(json.dumps(row) + '\n')
            print(f'{run} {n // 1000}K ({usage.get("prompt_tokens")} tokens): {ok}/{len(qs)} {time.strftime("%T")}', flush=True)
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
print(f'done: {OUT}', flush=True)
