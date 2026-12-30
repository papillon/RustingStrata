# Give the experts the last 2 GB of VRAM

**Helped a little.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

About 2 GB of VRAM stayed free during decode.

## Measured

| Experts in VRAM | Decode |
|---:|---:|
| 2.2 GB | 84 tok/s |
| 4.1 GB | 100 tok/s |
| 7.4 GB | 107 tok/s |
| 9.4 GB | 108 to 110 tok/s |

16K prompt, one drafted token per step, MXFP8 file. With a 32K prompt the difference disappears in the noise.

## Result

The first gigabytes hold the experts used most. After that the GPU itself is probably the limit, because the CPU finishes its share in time.
