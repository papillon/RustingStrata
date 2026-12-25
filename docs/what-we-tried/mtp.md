# Draft one token with MTP

**Helped.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

Every token needs a full pass through the model. The model brings a small extra block (MTP) that guesses the next token.

## Measured

Decode after a 16K prompt, expert cache warmed up: 62.5 tok/s without, 80 with MTP (MXFP8 file).

## Result

The model checks two tokens in one pass. In our 64K test 85 to 91% of the guesses were right. Drafting and checking both run on the GPU.
