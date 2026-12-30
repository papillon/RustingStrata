# NemoChonk Nano 95B on a 16 GB Radeon, with Vulkan

This is the working branch `later` of a fork of [RustingStrata](https://github.com/RustingStudio/RustingStrata). It makes NemoChonk Nano fast on one 16 GB card with long prompts. Everything here is meant for upstream and goes there as pull requests. This branch is for trying it before that, and for building on it.

On an RX 9070 XT 16 GB, Ryzen 9 5950X, 64 GB DDR4, Linux with RADV, using the file below:

| | |
|---|---|
| Prefill, 64K prompt | 3600 tok/s |
| Decode after that, with MTP | 88 tok/s |

## Run it

You need Linux, 64 GB of RAM with about 53 GB free, Mesa 26.1 or newer and Rust 1.95 or newer. This is tested on RDNA4 only. Other cards should run it without some of the speedups.

1. Build:

```bash
git clone -b later https://github.com/papillon/RustingStrata.git && cd RustingStrata
cargo build --release
```

2. Download the model and its MTP file into the same folder, from [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (57 GB):

```bash
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --local-dir . \
  UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf \
  mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

3. Let the GPU use more of your RAM. By default Linux gives an AMD GPU at most half of it, and the 47 GB of experts do not fit in 32. Add `ttm.pages_limit=14680064` (56 GB) to the kernel command line and reboot. This is a limit, it does not reserve anything. It also runs without this, but expect it to be slower. [More about it](docs/what-we-tried/ram-limit.md)

4. Start:

```bash
STRATA_NEMO_FAST=1 RADV_EXPERIMENTAL=transfer_queue \
target/release/rustingstrata serve --gpu --backend vulkan --arena --ctx 262144 --vram-margin 1024 \
  --model UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp-model mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

The line `arena: 47328 of 47328 MB` at start says that all experts fit.

Fast mode rounds differently from the default path, so answers can differ slightly.

## What is in it

Most of what this branch began with is in RustingStrata's `main` now and is no longer listed: NemoChonk's prompts and decode on the card, MTP drafts, short prompts and images ([#521](https://github.com/RustingStudio/RustingStrata/pull/521), [#531](https://github.com/RustingStudio/RustingStrata/pull/531), [#594](https://github.com/RustingStudio/RustingStrata/pull/594), [#698](https://github.com/RustingStudio/RustingStrata/pull/698), [#699](https://github.com/RustingStudio/RustingStrata/pull/699), [#702](https://github.com/RustingStudio/RustingStrata/pull/702), [#704](https://github.com/RustingStudio/RustingStrata/pull/704) and [#718](https://github.com/RustingStudio/RustingStrata/pull/718)), LoRA adapters at run time for Qwen models ([#697](https://github.com/RustingStudio/RustingStrata/pull/697)), prompts of quantized models on RDNA4 ([#681](https://github.com/RustingStudio/RustingStrata/pull/681)) and Qwen4's experts in RAM ([#692](https://github.com/RustingStudio/RustingStrata/pull/692)). On top of `main` there are:

- Open pull requests: LoRA adapters for NemoChonk ([#713](https://github.com/RustingStudio/RustingStrata/pull/713)), and NemoChonk's decode with up to three MTP drafts a token and an expert cache that fills the card ([#721](https://github.com/RustingStudio/RustingStrata/pull/721))
- NemoChonk: a faster prefill that multiplies in 8-bit integers on RDNA4, the CPU experts on the cores of one L3 cache, and a converter for MXFP8 files
- Qwen4: the draft head picks its keys as the main layers do, faster sparse attention, a KV cache in RAM copied beside the work, and expert swaps beside the next token
- `serve` parks a NemoChonk conversation when another request replaces it
- A model stuck in a thinking loop gets help: the repeated tokens are banned for a moment

The commits are in order and each explains one step. [What we tried](docs/WHAT_WE_TRIED.md) lists what helped and what didn't.

Many ideas come from [Basalt](https://github.com/jesdga95/basalt), which does this very well on NVIDIA cards.

## Working on the same thing?

Please say so before you build it again. [Issue #498](https://github.com/RustingStudio/RustingStrata/issues/498) upstream is a good place.
