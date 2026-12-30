# More CPU threads

**Did not help.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

The CPU computes the experts that are not in VRAM, so more threads looked like an easy win.

## Measured

From 6 to 12 threads decode stays at 125 to 126 tok/s. In another test 16 threads reached 115 tok/s, 12 threads 120. The RAM delivers about 51 GB/s, and two threads are enough to reach that.

## Result

RAM bandwidth is the limit, not computing power. Expect a different result with DDR5.
