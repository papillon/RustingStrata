# Keep the experts in memory the Vulkan driver allocated

**Helped.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Every expert the GPU needed went through RAM three times: the CPU read it, wrote it to a transfer buffer, and the GPU read it from there.

## Measured

| Prompt | Prefill | Decode |
|---:|---:|---:|
| 4K | +6% | +4% |
| 245K | +16 to 17% | +4 to 7% |

`bench` with `--arena` and the transfer queue.

## Result

The experts are loaded once into RAM that the driver manages. The GPU copies from there directly, and the CPU computes from the same copy.
