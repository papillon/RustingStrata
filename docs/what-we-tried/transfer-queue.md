# Copy on the transfer queue while the GPU computes

**Helped.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

With the KV cache in RAM, the GPU copies a layer's keys and values before it can compute that layer. At 242K tokens that took 178 ms per 4096 tokens, and nothing else ran meanwhile.

## Measured

A 185 ms copy next to a computation: the computation took 117 ms instead of 114. Prefill got 10% faster at 245K tokens and 11% at 508K (`bench`).

NemoChonk gains far more, because most of its experts are copied for every chunk: 2190 to 3874 tok/s at 8K tokens, 2095 to 3776 at 64K.

## Result

The transfer queue is separate hardware, so the copy is almost free. RADV only offers it with `RADV_EXPERIMENTAL=transfer_queue`.
