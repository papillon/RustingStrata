# RustingStrata: Vulkan work for Qwen4 and NemoChonk on a 16 GB Radeon

This is a fork of [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata). Installation, models
and usage are described there. This page covers only what the fork adds.

The work here makes Qwen4 and NemoChonk Nano faster on Vulkan (RADV) with long prompts on one 16 GB card. It goes
upstream as pull requests. The branch `next` is upstream `main` as it would be with the pull requests below merged.

## Where it stands

tok/s on an RX 9070 XT 16 GB (RADV, Mesa 26.3.2; NemoChonk `main` and `next` with 26.3.3), Ryzen 9 5950X, 64 GB RAM, Linux.

**Qwen4 35B-A3B (`Qwen4-35B-A3B-UD-Q4_K_XL`), `serve`, 256K context window**

| prefill at prompt depth | 30K | 60K | 120K | 244K | decode |
|---|---:|---:|---:|---:|---:|
| `main` (`a0c25954`) | 1704 | 1303 | 1077 | 922 | 101–118 |
| `next` (on `a0c25954`) | 2159 | 2198 | 2126 | 2001 | 106–116 |
| later | 2562 | 2703 | 2752 | 2757 | 126–142 |

These numbers were measured on upstream `a0c25954`. Since then #495, #575, #586 and #593 have been merged. #495 is the change
behind most of `next`'s Qwen4 prefill in this table, so upstream `main` has it now too (`STRATA_VK_QSA_GATHER`).

**NemoChonk Nano 95B-A7B, `bench`, fast mode**

| | file | prefill 8K | prefill 64K | decode after 64K |
|---|---|---:|---:|---:|
| `main` (`317800c0`) | `NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf` | 194 | 85 | 9.7 |
| `next` without `--mtp` (measured on #531) | `NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf` | 3874 | 3776 | 15.6 |
| `next` with `--mtp 1` | `NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf` | 2110 | 2170 | 26.9 |
| later | `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MXFP8.gguf` | 3701 | 3578 | 73–78 |

`next` ran with `--arena` and `RADV_EXPERIMENTAL=transfer_queue`. With `--mtp 1` the MTP head also reads every prompt token,
and that part does not run on the card's prompt path yet: prompts take about 1.7 times as long, answers come faster.

`main` and `next` are the branches of this repository. "later" is work that runs locally and is not published yet; it
follows as pull requests, and each one moves from "later" into `next`.

## What `next` contains

Upstream `main` plus the pull requests below. #531 builds on #521. #531, #560 and #594 change the same NemoChonk code, so
`next` carries them merged by hand.

| Pull request | What it does |
|---|---|
| [#521](https://github.com/RustingStudio/RustingStrata/pull/521) | NemoChonk: a prompt chunk's experts in one call, staged weights streamed |
| [#531](https://github.com/RustingStudio/RustingStrata/pull/531) | NemoChonk prefill on Vulkan: prompts in chunks of 8192 tokens, the prompt path on the card, experts copied while the card computes, checkpoints of a conversation in `serve` |
| [#429](https://github.com/RustingStudio/RustingStrata/pull/429) by AfroPK | Vulkan: parallel histogram and scan in the sparse-attention selection |
| [#560](https://github.com/RustingStudio/RustingStrata/pull/560) by hun | NemoChonk: one drafted token a step with the MTP head |
| [#594](https://github.com/RustingStudio/RustingStrata/pull/594) | NemoChonk decode on Vulkan: the CPU experts run while the card runs the mixer; past 2048 tokens of context it needs #560 |
| not a pull request yet | `tools/convert_nemochonk_mxfp8.py`, the converter for the MXFP8 file below, and the loader checks for it |

## What comes later

- NemoChonk decode: the card picks the experts itself and hands the missing ones to the CPU
- NemoChonk MTP: draft and check on the card, on top of #560
- Qwen4: faster decode and faster scoring for the sparse attention
- Qwen4: with `--arena`, the experts in host memory the card copies from directly, as #531 does for NemoChonk

## Build and run `next`

```bash
git clone -b next https://github.com/papillon/RustingStrata.git && cd RustingStrata
cargo build --release
```

**Qwen4**

```bash
STRATA_VK_QSA_GATHER=8192 STRATA_KV_HOST=all RADV_EXPERIMENTAL=transfer_queue \
target/release/rustingstrata serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --gpu --backend vulkan --ctx 262144 --kv f16 \
  --arena --chunk dynamic --mtp 2 --spec-type ngram-mod
```

| Setting | Why |
|---|---|
| `STRATA_VK_QSA_GATHER=8192` | #495 is opt-in: from prompt position 8192 on the attention reads only the selected cells. Without it the attention reads the whole context. |
| `STRATA_KV_HOST=all` | The KV cache in host memory; the VRAM it frees holds experts. |
| `RADV_EXPERIMENTAL=transfer_queue` | Host KV copies and expert uploads run on the card's copy engine beside the compute. |
| `--arena` | The expert file in host memory, so experts that are not on the card come from RAM, not from the drive. |
| `--chunk dynamic` | The prefill buffer grows with the prompt, up to 16384 tokens. |
| `--mtp 2`, `--spec-type ngram-mod` | Draft tokens from the MTP head and from repeated context. |

**NemoChonk**

```bash
STRATA_NEMO_FAST=1 RADV_EXPERIMENTAL=transfer_queue \
target/release/rustingstrata serve --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-MXFP8.gguf \
  --gpu --backend vulkan --ctx 262144 --vram-margin 1024 --arena --mtp 1
```

| Setting | Why |
|---|---|
| `STRATA_NEMO_FAST=1` | The fast mode that #521 and #531 extend. It can change token choices. |
| `RADV_EXPERIMENTAL=transfer_queue` | Experts are copied to the card while it computes (Mesa 24.0 to 26.0: `RADV_PERFTEST=transfer_queue`). |
| `--arena` | The experts in host memory the card copies from, and a prompt may borrow the VRAM of the expert cache. Needs 48 GB of RAM. |
| `--vram-margin 1024` | Keeps 1 GB of the card free for the desktop. |
| `--mtp 1` | #560: the MTP head in the model file drafts one token a step. Faster answers, slower prompts (table above); leave it out for long prompts with short answers. |

## The NemoChonk files

Why convert instead of downloading a quantized GGUF: accuracy. The first step gives exactly what Mistral released,
with the routed experts in MXFP4, the model's own precision, and nothing quantized again. The second step is a choice
on top of that: it trades a small, measured loss for VRAM.

**1. From Mistral's release to a GGUF (MXFP4 experts, the rest BF16, 59.9 GB)**

Download [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(`params.json`, `tekken.json` and the four `consolidated-*.safetensors`) into a folder and convert it with
[llama.cpp's converter](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py) from a current
checkout (it needs the Python package `mistral_common`):

```bash
python convert_hf_to_gguf.py /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --mistral-format --outtype bf16 \
  --outfile NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf
```

The converter writes the routed experts as MXFP4, the model's own precision, and everything else as BF16. The MTP
head is in the same file (tensors `blk.40.*`). This file runs on upstream `main` as it is.

**2. The MXFP8 file used above (56.0 GB)**

```bash
python3 tools/convert_nemochonk_mxfp8.py IN.gguf OUT.gguf --dry-run             # prints the plan, writes nothing
python3 tools/convert_nemochonk_mxfp8.py IN.gguf OUT.gguf --allow-own-scales    # about 2 minutes
python3 tools/convert_nemochonk_mxfp8.py IN.gguf OUT.gguf --verify              # checks OUT against IN and the plan
```

- 273 of the 1075 tensors become MXFP8 (8 bits a value with one scale per 32 values); the routed experts stay MXFP4,
  bit for bit. Which tensors, and how they are rounded, follows the converter of
  [Basalt](https://github.com/jesdga95/basalt) (MIT; the notice is in the script).
- The conversion is lossy: 112 of the matrices lie on the FP8 grid and are stored exactly, 161 do not and get a scale
  of their own (`--allow-own-scales`). A report with every tensor is written next to the output.
- The file stores RustingStrata's own tensor type 141. llama.cpp cannot read it. It runs on the CPU and on Vulkan,
  not on CUDA or HIP.
- On a 16 GB card the smaller matrices leave room for about 1600 more experts.

Against the BF16 file (Vulkan, prose, four chunks of 512 tokens, 1020 positions scored, same number of experts in VRAM):

| | BF16 file | MXFP8 file |
|---|---:|---:|
| perplexity | 5.181 | 5.179 |
| mean KL divergence | – | 0.0047 |
| same top token | – | 97.4 % |
