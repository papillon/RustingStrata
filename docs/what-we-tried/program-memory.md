# Let the GPU use RAM the program allocated itself

**Did not help.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Vulkan can use existing program memory (`VK_EXT_external_memory_host`). That would have avoided a second copy of the experts.

## Measured

| | Before (tok/s) | After (tok/s) |
|---|---:|---:|
| Prefill, 4K prompt | 2132 | 109 |
| Decode | 142 | 41 |

## Result

The kernel checks this memory page by page for every job, and RADV attaches it to every job. With 8 GB, one submission took 3.6 ms longer. Memory [allocated by the driver](driver-memory.md) does not have this problem.
