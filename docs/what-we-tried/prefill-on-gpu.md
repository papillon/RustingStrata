# Keep a prompt on the GPU between the steps

**Helped.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

After almost every step of a layer, intermediate results went back to the CPU and then to the GPU again.

## Measured

Prefill of 8192 tokens: 330 and 334 tok/s before, 706 and 701 after.

## Result

The results stay in VRAM from the first layer to the last. This is also what makes larger chunks, copying in parallel and [lending VRAM](vram-lending.md) worthwhile.
