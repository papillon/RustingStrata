# Copy on the transfer queue while the card computes

**Helped.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

With the KV cache in RAM, the card copies a layer's keys and values before it can compute that layer. At 242K tokens that took 178 ms per 4096 tokens, and nothing else ran meanwhile.

## Measured

A 185 ms copy next to a computation: the computation took 117 ms instead of 114. Prompts got 10% faster at 245K tokens and 11% at 508K (`bench`).

## Result

The transfer queue is separate hardware, so the copy is almost free. RADV only offers it with `RADV_EXPERIMENTAL=transfer_queue`.
