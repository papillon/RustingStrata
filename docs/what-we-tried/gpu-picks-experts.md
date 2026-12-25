# Let the GPU pick the experts during decode

**Helped.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

The CPU used to pick the experts for every layer. For each layer the GPU had to stop, send its result and wait for the answer.

## Measured

Round trips between GPU and CPU per token: 29 before, 1 now. In the first version a token took 39 instead of 43 ms, once the expert cache had warmed up.

## Result

The GPU picks the experts itself and computes those in VRAM. The CPU computes the missing ones in parallel. In our fork, `STRATA_NEMO_DEVROUTE=1` turns it on. The schedule for copying new experts comes from [Basalt](https://github.com/jesdga95/basalt).
