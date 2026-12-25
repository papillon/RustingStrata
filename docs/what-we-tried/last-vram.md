# Give the experts the last 2 GB of VRAM

**Small gain.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

About 2 GB of VRAM stayed free while answering.

## Measured

| Experts in VRAM | Answer speed |
|---:|---:|
| 2.2 GB | 84 tok/s |
| 4.1 GB | 100 tok/s |
| 7.4 GB | 107 tok/s |
| 9.4 GB | 108 to 110 tok/s |

16K prompt, one drafted token per step.

## Result

The first gigabytes hold the experts used most. After that the card itself becomes the limit, because the CPU finishes its share in time.
