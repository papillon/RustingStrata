# NemoChonk Nano 95B on a 16 GB Radeon, with Vulkan

This is the working branch `later` of a fork of [RustingStrata](https://github.com/RustingStudio/RustingStrata). It makes NemoChonk Nano fast on one 16 GB card with long prompts. Everything here is meant for upstream and goes there as pull requests. This branch is for trying it before that, and for building on it.

On an RX 9070 XT 16 GB, Ryzen 9 5950X, 64 GB DDR4, Linux with RADV, using the file below:

| | |
|---|---|
| Reading an 8K prompt | 3500 tok/s |
| Reading a 64K prompt | 3600 tok/s |
| Answering after a 64K prompt, with MTP | 88 tok/s |

## Run it

You need 64 GB of RAM, Linux and a recent Mesa. RDNA4 is what this is tested on.

1. Download from [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF): the folder `UD-Q4_K_XL` and the file `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`.
2. Let the card use more of your RAM. By default Linux gives an AMD card at most half of it, and the 47 GB of experts do not fit in 32. Add `ttm.pages_limit=14680064` (56 GB) to the kernel command line and reboot. It also runs without this, but slower: a third of the experts then take a detour through the CPU. This is a limit, it does not reserve anything. [More about it](docs/what-we-tried/ram-limit.md)
3. Build and start:

```bash
git clone -b later https://github.com/papillon/RustingStrata.git && cd RustingStrata
cargo build --release

STRATA_NEMO_FAST=1 STRATA_NEMO_DEVROUTE=1 RADV_EXPERIMENTAL=transfer_queue \
target/release/rustingstrata serve --gpu --backend vulkan --arena --ctx 262144 --vram-margin 1024 \
  --model UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp-model mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

Fast mode rounds differently from the default path, so answers can differ slightly.

## What is in it

- NemoChonk: [#521](https://github.com/RustingStudio/RustingStrata/pull/521), [#531](https://github.com/RustingStudio/RustingStrata/pull/531) and [#594](https://github.com/RustingStudio/RustingStrata/pull/594), and on top of them experts chosen on the card, MTP drafts and short prompts that start faster
- Prompts of other quantized models on RDNA3 and RDNA4: the int8 kernel runs up to twice as fast
- Qwen4: faster long prompts and answers

The commits are in order and each explains one step. [What we tried](docs/WHAT_WE_TRIED.md) lists what helped and what didn't.

Many ideas come from [Basalt](https://github.com/jesdga95/basalt), which does this very well on NVIDIA cards.

## Working on the same thing?

Please say so before you build it again. [Issue #498](https://github.com/RustingStudio/RustingStrata/issues/498) upstream is a good place.
