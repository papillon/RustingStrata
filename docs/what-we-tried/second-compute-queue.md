# Copy on a second compute queue

**Did not help.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

We wanted the copies to run next to the computation without an experimental driver switch.

## Measured

The copy left the main path (178 to 4 ms), but the next stage took longer (126 to 255 ms). Prefill overall: 2040 tok/s with it, 2038 without.

## Result

RADV runs a copy on a compute queue as a compute program. It waits for the same units as everything else. Only the [transfer queue](transfer-queue.md) runs beside them.
