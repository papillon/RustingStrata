# Prefetch expert weights on the CPU

**Did not help.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Basalt gained 5% this way on a machine with fast LPDDR5X memory. We tried the same on DDR4.

## Measured

| Prefetch distance | Time per layer |
|---:|---:|
| none | 356 to 358 µs |
| 1 KB | 351 to 357 µs |
| 2 KB | 359 to 361 µs |
| 8 KB | 383 to 385 µs |

## Result

The CPU already reads at about 50 GB/s, which is all this RAM can do.
