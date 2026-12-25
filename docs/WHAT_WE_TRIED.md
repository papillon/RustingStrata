# Large MoE models on a 16 GB Radeon: what helped and what didn't

Most experts of these models do not fit in VRAM. They stay in RAM, and the card copies them over or the CPU computes them. That is where most of the time goes.

Measured in December 2026 with RustingStrata on Vulkan (Linux, RADV): RX 9070 XT 16 GB, Ryzen 9 5950X, 64 GB DDR4. Qwen4 35B-A3B unless noted. Other machines will differ, mainly with faster RAM.

## What helped

| Idea | Result |
|---|---|
| [Read only the keys that sparse attention selected](what-we-tried/selected-keys.md) | Long prompts stay fast: about 3x at 245K tokens. |
| [Copy on the card's transfer queue while it computes](what-we-tried/transfer-queue.md) | 10% faster long prompts. Needs `RADV_EXPERIMENTAL=transfer_queue`. |
| [Keep the experts in memory the Vulkan driver allocated](what-we-tried/driver-memory.md) | The card fetches them without help from the CPU: 16% faster long prompts. |
| [Let the card use more than half of the RAM](what-we-tried/ram-limit.md) (NemoChonk) | Linux allows only half by default, too little for 47 GB of experts. One kernel setting fixes it. |
| [Put the CPU's work requests in RAM, not in VRAM](what-we-tried/work-requests-in-ram.md) | The CPU reads VRAM at under 1 GB/s, so even small reads hurt. |

## What didn't

| Idea | Result |
|---|---|
| [Copy on a second compute queue](what-we-tried/second-compute-queue.md) | No gain. The copies wait in line behind the computation. |
| [Let the card use RAM the program allocated itself](what-we-tried/program-memory.md) | Prompts about 20x slower. The kernel checks that memory again for every job. |
| [Let the card read the model file directly](what-we-tried/model-file.md) | Refused by the Linux graphics stack. |
| [Have the CPU write experts straight into VRAM](what-we-tried/cpu-writes-vram.md) | 22 GB/s. The card's own copies reach 28. |
| [More CPU threads (16 instead of 12)](what-we-tried/more-threads.md) | Slightly slower. A few threads already use all the RAM bandwidth. |
| [Guess the next missing experts from the last token](what-we-tried/guess-experts.md) | Right only 5 to 17% of the time. |
| [Prefetch expert weights on the CPU (NemoChonk)](what-we-tried/cpu-prefetch.md) | No gain with DDR4. RAM is the limit. |
| [Compress the experts without loss (NemoChonk)](what-we-tried/compress-experts.md) | Saves 8% at best. |
| [Give the experts the last 2 GB of VRAM (NemoChonk)](what-we-tried/last-vram.md) | About 2% faster answers. The first gigabytes matter far more. |

## KV cache: f16 or q8?

Up to 64K tokens we saw no difference in recall. From about 96K, q8 gets less certain. It answers 7 to 12% faster because it leaves more VRAM for experts. [Details](qwen4-kv-cache-results.md)
