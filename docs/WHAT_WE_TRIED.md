# Large MoE models on a 16 GB Radeon: what helped and what didn't

Most experts of these models do not fit in VRAM. They stay in RAM, and the GPU copies them over or the CPU computes them. That is where most of the time goes.

Measured in December 2026 with RustingStrata on Vulkan (Linux, RADV): RX 9070 XT 16 GB, Ryzen 9 5950X, 64 GB DDR4. Qwen4 35B-A3B unless noted. Other machines will differ, mainly with faster RAM.

The selected keys for Qwen4 are in RustingStrata's `main`, and since 1.9.0 the faster prefill for NemoChonk too: the transfer queue, experts in memory the driver allocated, prompts that stay on the GPU, and the lent VRAM. The rest of what helped is only in this fork so far.

## What helped

| Idea | Result |
|---|---|
| [Read only the keys that sparse attention selected](what-we-tried/selected-keys.md) | Prefill stays fast with long prompts: 1.8x to 2.9x at 245K tokens, depending on the version. Off by default. |
| [Copy on the GPU's transfer queue while it computes](what-we-tried/transfer-queue.md) | NemoChonk: about 1.8x faster prefill. Qwen4 with the KV cache in RAM: 10%. Needs `RADV_EXPERIMENTAL=transfer_queue`. |
| [Keep the experts in memory the Vulkan driver allocated](what-we-tried/driver-memory.md) | The GPU fetches them without help from the CPU: 16% faster prefill at 245K tokens. |
| [Let the GPU use more than half of the RAM](what-we-tried/ram-limit.md) (NemoChonk) | Linux allows only half by default, too little for 47 GB of experts. One kernel setting fixes it. |
| [Keep a prompt on the GPU between the steps](what-we-tried/prefill-on-gpu.md) (NemoChonk) | About 2x faster prefill at 8K tokens. |
| [Lend the VRAM of the experts to prefill](what-we-tried/vram-lending.md) (NemoChonk) | About 25% faster prefill. Decode has its experts back in under half a second. |
| [Let the GPU pick the experts during decode](what-we-tried/gpu-picks-experts.md) (NemoChonk) | One round trip per token instead of 29. |
| [Skip the zeros inside an expert](what-we-tried/skip-zeros.md) (NemoChonk) | 9% faster decode, bit-identical. |
| [Draft one token with MTP](what-we-tried/mtp.md) (NemoChonk) | 28% faster decode. |
| [Give the experts the last 2 GB of VRAM](what-we-tried/last-vram.md) (NemoChonk) | At most 2% faster decode. The first gigabytes matter far more. |
| [Put the CPU's work requests in RAM, not in VRAM](what-we-tried/work-requests-in-ram.md) | The CPU reads VRAM at under 1 GB/s, so even small reads hurt. |
| [Let only one shader invocation wait for the CPU](what-we-tried/one-poller.md) | 102 to 143 tok/s decode. |

## What didn't

| Idea | Result |
|---|---|
| [Copy on a second compute queue](what-we-tried/second-compute-queue.md) | No gain. The copies wait in line behind the computation. |
| [Let the GPU use RAM the program allocated itself](what-we-tried/program-memory.md) | Prefill about 20x slower. The kernel checks that memory again for every job. |
| [Let the GPU read the model file directly](what-we-tried/model-file.md) | Refused by the Linux graphics stack. |
| [Have the CPU write experts straight into VRAM](what-we-tried/cpu-writes-vram.md) | 22 GB/s. The GPU's own copies reach 28 GB/s, the most we measured over PCIe 4.0 x16. |
| [More CPU threads](what-we-tried/more-threads.md) | 6 to 12 threads are equally fast, 16 are slower. RAM bandwidth is the limit. |
| [Guess the next missing experts from the last token](what-we-tried/guess-experts.md) | Right only 5 to 17% of the time. |
| [Prefetch expert weights on the CPU (NemoChonk)](what-we-tried/cpu-prefetch.md) | No gain with DDR4. RAM is the limit. |
| [Compress the experts without loss (NemoChonk)](what-we-tried/compress-experts.md) | Saves 8% at best. |

## KV cache: f16 or q8? (Qwen4)

NemoChonk always uses f16, `--kv` changes nothing there. For Qwen4:

Up to 64K tokens we saw no difference in recall. From about 96K, q8 gets less certain. With the cache in VRAM, q8 makes decode 7 to 12% faster, because the smaller cache leaves more VRAM for experts. [Details](qwen4-kv-cache-results.md)
