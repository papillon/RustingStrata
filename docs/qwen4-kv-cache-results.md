# Qwen4-35B-A3B: KV cache f16 against q8 over long context on an RX 9070 XT

Run on 2026-12-12 on the contributor's machine (below), not on the reference machine. llama.cpp was not run.

Question: from which context length does a q8 KV cache answer worse than f16, and what does each cost in speed?

## Summary

- Up to 64K tokens q8 and f16 are equal in retrieval accuracy and in the model's confidence.
- From about 96K, q8 is measurably less confident. The margin of the right answer over the best wrong one drops
  by 30–40%. In the retrieval test with logged probabilities, q8 still answered as many questions right as f16.
  In the first test run, which did not log probabilities, q8 answered 17/24 at 96K against 21/24 for f16.
- q8 decodes 7–12% faster than f16 at 16K–120K. Prefill speed is within ±4%. The gain comes from VRAM: the smaller
  KV cache leaves room for about 660 more experts on the GPU.
- Choice: q8 up to about 64K; f16 for long sessions near 100K and beyond, where exact recall matters.

## Setup

| | |
|---|---|
| GPU | AMD Radeon RX 9070 XT, 16 GB, Vulkan on RADV (Mesa 26.3.2) |
| CPU, RAM | Ryzen 9 5950X, 62 GiB |
| OS | CachyOS, Linux 7.3.8, KDE desktop running on the same GPU |
| Model | `Qwen4-35B-A3B-UD-Q4_K_XL` (two GGUF shards) |
| Build | `71c8bf1` with local changes: `codegen-units = 32`, the debug switch `STRATA_TOPK` (probability run) and, for the queue table, branch `vk-compute-queue` |

Server flags as `run-qwen4-vulkan.sh`, except sampling (temperature 0, thinking off):

```
rustingstrata serve --gpu --backend vulkan --ctx 131072 --kv f16|q8 --vram-margin 1024 \
  --threads 12 --max-ram 49152 --cache-ram 16384 --mtp 2 --tail-skip 0 --pin
```

Experts are adaptive (no `--fixed-experts`). `STRATA_EXPERT_MB=6500` was set for every quality run. Without it, the
adaptive experts fill VRAM down to `--vram-margin`. The first request (15.8K tokens) then failed with
`out of memory: 2 MiB requested with 1024 MiB of VRAM free would cut into the 1024 MiB --vram-margin`. With
`--vram-margin 2048` it failed the same way at 2049 MiB free. Commit `d236178` fixed it: the expert plan left no
room for one slot's saved DeltaNet state (60 MB) and sized the int8 input of `hc_read` at 4096 instead of 8192
columns. Since then 16K and 99K-token prompts run without `STRATA_EXPERT_MB`, with 3526 experts on the GPU. The speed tables did not set
`STRATA_EXPERT_MB`, as `bench` did not hit it.

## Retrieval test

The haystack is English Linux documentation from `/usr/share/doc` (cryptsetup, man-db, pcre2, PAM, libjpeg and others),
interleaved in 12,000-character excerpts. Each context holds 24 entries `[VAULT REGISTRY] The access code for vault
NAME is NNNNNN.`, evenly spread from 2% to 98% depth. Eight of the 24 codes are changed by a later
`[VAULT REGISTRY UPDATE]` entry. Names are near-duplicates (Moraine/Morain, Quill/Quilla, Amber/Ambra, Larch/Larkin,
Juniper/Junova, Cobalt/Kobalt, each with -17, -71 or -44). The question asks for the current code of one vault. The right
answer is the newest code.

The haystack sits in the system message and the question in the user message. The server reuses the system state, so
each context is prefilled once per KV format. Every question after the first answers from about 100% cached tokens.

The probability run logs the 20 most likely tokens at each step (`STRATA_TOPK=20`, with a no-op `logit_bias` so that
every token passes the logged path). Per question it records:

- P: the probability of the whole six-digit code along the greedy path;
- margin: the smallest log-probability lead of the right digit over the best other token, over the code's digits.
  3 nats is about 20:1; 1 nat about 2.7:1;
- close: questions with a margin under 1 nat, where a small disturbance can flip the answer.

### Results (probability run, 24 questions per cell)

| Context | Correct f16 / q8 | Median P f16 / q8 | Median margin f16 / q8 | Close f16 / q8 |
|---:|---:|---:|---:|---:|
| 16K | 21 / 21 | 98% / 98% | 4.3 / 4.4 | 5 / 4 |
| 32K | 24 / 23 | 94% / 97% | 3.2 / 4.6 | 2 / 1 |
| 64K | 22 / 22 | 94% / 92% | 3.0 / 2.9 | 5 / 5 |
| 96K | 21 / 22 | 96% / 88% | 3.7 / 2.2 | 3 / 6 |
| 124K | 23 / 23 | 98% / 92% | 4.0 / 2.8 | 3 / 3 |

f16 does not lose confidence with length: its errors are confusions of near-duplicate names at every depth. q8
matches f16 to 64K. At 96K and 124K, q8's margins shrink while the count of right answers stays the same.

### First run (no probabilities, f16 twice)

Same test with a shorter system instruction and `max_tokens` 24. f16b is a second f16 run that measures run-to-run
noise from adaptive experts.

| Context | f16 | q8 | f16b |
|---:|---:|---:|---:|
| 16K | 22 | 21 | 22 |
| 32K | 24 | 24 | 24 |
| 64K | 22 | 20 | 22 |
| 96K | 21 | 17 | 21 |
| 124K | 23 | 23 | 21 |
| Total | 112/120 | 105/120 | 110/120 |

f16 and f16b differ on 4 of 120 questions, all at 124K. f16 and q8 differ on 13. Two failures (one f16 at 96K, one
q8 at 124K) are cut-off answers: the model wrote prose and reached `max_tokens` before the code.

## Speed

`rustingstrata bench --pp 16384,65536,122880 --tg 256 --reps 1` on the documentation text above, flags as the server,
`STRATA_VK_PRIORITY=low`, graphics queue. Single repetitions.

| Context | Prefill f16 | Prefill q8 | Decode f16 | Decode q8 |
|---:|---:|---:|---:|---:|
| 16K | 1627 | 1697 | 113.1 | 124.1 |
| 64K | 1216 | 1205 | 103.5 | 110.5 |
| 120K | 880 | 848 | 106.3 | 118.7 |

| KV | KV for 131072 tokens | Experts on the GPU | Expert hit rate |
|---|---:|---:|---:|
| f16 | 2560 MB | 3567 | 87.1% |
| q8 | 1360 MB | 4223 | 91.2% |

Prefill figures are for a cold prompt. In an agent loop only the new tokens of a turn are prefilled while the cache
holds. A Qwen4 state can resume only where it was saved (end of the previous request, end of the system prompt). A
client that rewrites an earlier message prefills again from the system prompt.

### Graphics queue against compute queue (branch `vk-compute-queue`)

q8, same flags, no `STRATA_VK_PRIORITY`, GPU power and VRAM sampled each second while the GPU was over 50% busy.

| Queue family | Prefill 16K | Prefill 64K | Decode 16K | Decode 64K | Power | VRAM peak |
|---|---:|---:|---:|---:|---:|---:|
| 0, graphics (`STRATA_VK_GFX_QUEUE=1`) | 1691 | 1204 | 119.4 | 112.9 | 210 W | 15259 MB |
| 1, compute only | 1695 | 1202 | 123.2 | 118.2 | 212 W | 15247 MB |

Perplexity (4096 tokens, `--fixed-experts`, `STRATA_EXPERT_MB=6500`) is 4.5922 on both, identical. The desktop
stuttered less on the compute queue, as the contributor observed it. No frame timings were measured.

## Determinism and noise

`perplexity` with `--kld-base` compared logits token by token at 4096 context (2047 scored tokens):

| Comparison | Mean KLD | p99 | Top-1 agreement |
|---|---:|---:|---:|
| f16 against f16, `--fixed-experts`, same expert budget | 0 | 0 | 100% |
| f16 against f16, adaptive experts | 0.0130 | 0.172 | 95.4% |
| f16 against f16, 51 experts moved between CPU and GPU | 0.0167 | 0.171 | 95.4% |
| q8 against f16, same expert budget | 0.0156 | 0.176 | 95.3% |

Any change to where experts run moves the logits as much as q8 does at short context. Expert routing amplifies small
numeric differences. Short-context KLD therefore cannot separate q8 from this noise. The retrieval test above does.

## Not covered

- q4 KV over long context. A separate run up to 16K measured 143 tok/s decode, but quality was tested only with
  seven questions at 100K. All seven answers were right in substance. The grader failed one, because the model wrote
  the amount 47,500 as the number 47500.
- Agentic multi-turn sessions with real tools; thinking on.
- Contexts above 124K.
- More than 24 questions per cell. Differences of one or two answers are within noise.

## Reproduce

Scripts and raw results are in `tools/qwen4_kv_cache/`: `results.jsonl` (probability run) and `results-plain.jsonl`
(first run, with f16b).

```
tools/qwen4_kv_cache/corpus.py /tmp/corpus.txt
STRATA_EXPERT_MB=6500 tools/qwen4_kv_cache/run.py --model MODEL.gguf --corpus /tmp/corpus.txt --out /tmp/kv --runs f16 q8
tools/qwen4_kv_cache/summarize.py /tmp/kv/results.jsonl
```

`--plain --runs f16 q8 f16b` repeats the first run. The probability run needs the `STRATA_TOPK` switch in
`src/main.rs`. The corpus is built from the machine's `/usr/share/doc`, so another machine tests another haystack.
