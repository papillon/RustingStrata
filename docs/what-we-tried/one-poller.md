# Let only one shader invocation wait for the CPU

**Helped.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

The GPU waits until the CPU has finished its experts. Many shader invocations asked for the answer again and again, and slowed down both sides.

## Measured

Decode: 102 tok/s before, 143 after.

## Result

One invocation asks, the others wait for it. This matters once the [requests are in RAM](work-requests-in-ram.md).
