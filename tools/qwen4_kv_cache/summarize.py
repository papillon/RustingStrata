#!/usr/bin/env python3
"""The tables of docs/qwen4-kv-cache-results.md from run.py's results.

    tools/qwen4_kv_cache/summarize.py results.jsonl
"""
import json
import math
import statistics
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
runs = list(dict.fromkeys(r['run'] for r in rows))
probs = any(r.get('min_margin') is not None for r in rows)
print('| Context | Run | Correct |' + (' Median P | Median margin | Close (<1 nat) |' if probs else ''))
print('|---:|---|---:|' + ('---:|---:|---:|' if probs else ''))
for t in sorted({r['target'] for r in rows}):
    for run in runs:
        rs = [r for r in rows if r['run'] == run and r['target'] == t]
        if not rs:
            continue
        line = f'| {t // 1000}K | {run} | {sum(r["correct"] for r in rs)}/{len(rs)} |'
        lp = [r['lp_correct'] for r in rs if r.get('lp_correct') is not None]
        mg = [r['min_margin'] for r in rs if r.get('min_margin') is not None]
        if probs and lp:
            line += f' {math.exp(statistics.median(lp)):.0%} | {statistics.median(mg):.1f} | {sum(m < 1 for m in mg)} |'
        print(line)
if len(runs) > 1:
    by = {run: {(r['target'], r['vault']): r['correct'] for r in rows if r['run'] == run} for run in runs}
    for other in runs[1:]:
        keys = by[runs[0]].keys() & by[other].keys()
        print(f'\n{runs[0]} and {other} differ on {sum(by[runs[0]][k] != by[other][k] for k in keys)} of {len(keys)} questions')
