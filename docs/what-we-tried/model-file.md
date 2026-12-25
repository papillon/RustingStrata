# Let the card read the model file directly

**Did not help.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

If the card could read the mapped file, the experts would not need a copy in RAM at all.

## Measured

The import fails with `EPERM`, so there is no speed to report.

## Result

libdrm always asks the kernel for anonymous memory only (`AMDGPU_GEM_USERPTR_ANONONLY`), and a file is not anonymous. A libdrm change for this (merge request 367) was still open in December 2026.
