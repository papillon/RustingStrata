# Lend the VRAM of the experts to prefill

**Helped.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Prefill needs large working buffers, decode needs as many experts in VRAM as possible. On 16 GB there is no room for both.

## Measured

16K prompt, when we added it:

| | Prefill |
|---|---:|
| without lending | 1891 tok/s |
| with lending | 2302 and 2465 tok/s |

Today prefill borrows about 5 GB of a 9 GB expert cache. The experts are back 0.25 to 0.4 seconds after the prompt.

## Result

Prefill uses the borrowed room to copy the experts of the next two layers while the GPU computes the current one, so it does not wait for PCIe. This needs all experts in [RAM the GPU can read](ram-limit.md). The idea comes from [Basalt](https://github.com/jesdga95/basalt).
