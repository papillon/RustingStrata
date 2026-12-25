# Compress the experts without loss

**Did not help.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Smaller experts would mean less to copy and more room in VRAM.

## Measured

In a sample of the MXFP4 weights, 3.89 of every 4 bits carry information. The best possible result is 92% of the size; `zlib -9` reaches 97%.

## Result

The format is already dense. Decompressing would cost more than the 8% saves.
