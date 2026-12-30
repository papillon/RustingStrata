# Let the GPU use more than half of the RAM

**Helped.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

On Linux, an AMD GPU may use at most half of the system RAM by default. With 64 GB of RAM that is about 31 GB. The experts of NemoChonk take 47 GB, so they do not fit, although the RAM itself has room for them.

It still runs with the default limit, but without some of the speedups:

- About two thirds of the experts fit. The GPU copies those directly.
- The CPU has to read the rest from the model file and copy them first.
- Prefill can borrow the VRAM of the expert cache only when all experts fit. If some are missing, it cannot borrow at all.
- Decode also cannot [skip the zeros](skip-zeros.md).

## What to do

Add this to the kernel command line (for example in GRUB) and reboot:

```
ttm.pages_limit=14680064
```

The number counts pages of 4 KB: 56 x 1024 x 1024 / 4 = 14680064, so 56 GB. It is a limit, not a reservation. The RAM stays free until a program uses it. Leave a few GB for the system.

To check it, this prints the limit in bytes:

```bash
cat /sys/class/drm/card*/device/mem_info_gtt_total
```

## Result

All 47 GB of experts fit, and the GPU copies them straight from RAM at 28 GB/s, the most we measured over PCIe 4.0 x16. We did not measure the current version with the default limit.
