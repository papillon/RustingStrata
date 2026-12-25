# Read only the keys that sparse attention selected

**Helped.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Qwen4 picks the keys each token reads. The Vulkan code still walked every key up to the current position and masked the rest afterwards, so every token of context made the prompt slower.

## Measured

| Prompt | Before (tok/s) | After (tok/s) |
|---:|---:|---:|
| 16K | 1867 | 1997 |
| 64K | 1463 | 1925 |
| 120K | 1218 | 1841 |
| 245K | 562 | 1629 |

`serve` on version 1.8.6, KV cache in RAM, f16.

## Result

Long prompts stay fast. The output is not bit-identical, the difference in perplexity is below 0.2%. In RustingStrata since 1.8.9, off by default: `STRATA_VK_QSA_GATHER=8192` turns it on.
