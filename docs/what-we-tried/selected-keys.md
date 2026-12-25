# Read only the keys that sparse attention selected

**Helped.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Qwen4 picks the keys each token reads. The Vulkan code still walked every key up to the current position and masked the rest afterwards, so prefill got slower with every token of context.

## Measured

| Prompt | Before (tok/s) | After (tok/s) |
|---:|---:|---:|
| 16K | 1867 | 1997 |
| 64K | 1463 | 1925 |
| 120K | 1218 | 1841 |
| 245K | 562 | 1629 |

245K: `serve` on version 1.8.6, KV cache in RAM. The other rows are from an earlier build. On a later version 245K went from 976 to 1734 tok/s.

## Result

Prefill stays fast. The output is not bit-identical: perplexity differs by less than 0.2%, and the top token is the same in about 96% of the positions. RustingStrata's HIP backend already did this, we brought it to Vulkan. In RustingStrata since 1.8.9, off by default: `STRATA_VK_QSA_GATHER=8192` turns it on.
