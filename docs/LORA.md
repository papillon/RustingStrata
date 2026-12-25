# LoRA adapters

`--lora` applies a GGUF LoRA adapter when the model loads. The base GGUF is not changed. The main use is abliteration:
an adapter that removes the refusal direction.

Contributed by [@jazir555](https://github.com/jazir555) in
[#15](https://github.com/RustingStudio/RustingStrata/pull/15).

## Usage

```bash
rustingstrata generate --model MODEL.gguf --lora ADAPTER.gguf --prompt "..." -n 50
rustingstrata serve --model MODEL.gguf --lora ADAPTER.gguf:0.8 --ctx 32768
```

| Flag | Default | Meaning |
|---|---|---|
| `--lora PATH[:SCALE]` | scale 1.0 | The adapter and its strength. Repeatable; adapters add up. |

- It works on the CPU and the GPU (CUDA and Vulkan), in `generate`, `chat`, `serve`, `bench`, `perplexity` and `score`.
  `calibrate` accepts the flag and ignores it.
- Windows paths with a drive letter (`C:\adapters\a.gguf`) work with and without a scale.
- Only the Qwen-family models take adapters: `qwen3`, `qwen3moe`, `qwen3next`, `qwen35`, `qwen35moe`, `qwen4exp`.
  `gemma4`, `glm5-next`, `deepseek41`, `hy_v4_flash`, `kolibri1`, `gigachat4`, `inkling2_loop`, `inkling2` and `raon1`
  do not apply `--lora`: the run warns and goes on without it. To use an adapter with them, merge it into the model
  first with llama.cpp's `llama-export-lora`.

## NemoChonk

`nemochonk` adds the adapter at run time, y = W x + m B (A x), and leaves the weights as they are. The prompt, the reply and the
check of MTP drafts take it; the MTP block drafts without it unless the adapter names that block. It runs in fast mode on
Vulkan, with the experts in the arena:

```bash
STRATA_NEMO_FAST=1 STRATA_NEMO_DEVROUTE=1 STRATA_NEMO_MTP=1 rustingstrata serve --model NEMOCHONK.gguf \
  --gpu --backend vulkan --arena --lora ADAPTER.gguf:1.0
```

- Every dense matrix can be a target. Without that mode, or with a target that is a routed expert or no matrix of the model,
  the load stops with an error; no target is left out.
- Several adapters add up. Strength 0 gives the replies of the model without an adapter.
- The factors stay in VRAM as F32, with the rank rounded up to 64, and the expert cache gets that much less.
- `tools/convert_nemochonk_lora.py ADAPTER_DIR MODEL.gguf OUT.gguf` converts a PEFT adapter, with the checkpoint's names or
  those of transformers, rsLoRA included.

## Adapter format

The format of llama.cpp's `convert_lora_to_gguf.py`: `NAME.lora_a` and `NAME.lora_b` for each target tensor `NAME`,
and an optional `adapter.lora.alpha`. The adapter must be made for the same base model.

```
W' = W + m * B * A      m = scale * alpha / rank, or scale when the adapter has no alpha
```

These lines on stderr mean a target is left out:

```
lora: target NAME not found, skipping
lora: target NAME is RxC, adapter is RxC; skipping
lora: target NAME has N experts, expected 1; skipping
```

The last line is for per-expert tensors other than `blk.N.ffn_down_exps.weight`, which are not supported. One expert
slice for that tensor is applied to every expert.

## Cost and limits

- With `--fast-cpu` an adapter costs almost nothing: 8.7 tok/s against 8.5 without it (Ternary Bonsai 2B, rank-1
  adapter on 48 tensors, i5-8365U).
- On CUDA the per-expert `ffn_down_exps` part runs on the GPU, so prefill and decode keep their normal paths. On
  Vulkan, and on files with rotated experts, an adapter makes prefill run token by token and decode slower. MTP
  drafts still work.
- Without `--fast-cpu`, targets such as `attn_output`, `ssm_out`, `ple_value` and `ffn_down_shexp` are held as F32 in
  host RAM and count toward `--max-ram`. The load prints the tensor count and the MB, and stops with an error when
  they do not fit. An adapter for every projection of a dense 27B model takes about 100 GB.
- Output is not compared against llama.cpp with the same adapter.
