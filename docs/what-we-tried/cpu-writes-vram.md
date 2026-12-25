# Have the CPU write experts straight into VRAM

**Did not help.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

With Resizable BAR the CPU can write to all of the VRAM, which would skip the transfer buffer.

## Measured

22 GB/s, whatever the thread count or copy method. The existing path already reached 17 to 20 GB/s, and the GPU's own copies reach 28 GB/s. That is the most we measured over PCIe 4.0 x16.

## Result

At most 5% to gain for a larger rewrite. We measured the copy and did not build it.
