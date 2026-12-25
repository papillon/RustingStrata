# Put the CPU's work requests in RAM, not in VRAM

**Helped.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

The card tells the CPU which experts to compute. Those requests were stored in VRAM, and the CPU had to read them over PCIe.

## Measured

The CPU reads mapped VRAM at 0.65 GB/s. Using more threads made it slower. With the requests in RAM, answers got 1 to 2.5% faster.

## Result

A small gain, but a useful rule: the CPU should never read from VRAM.
