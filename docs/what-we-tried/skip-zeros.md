# Skip the zeros inside an expert

**Helped.** Model: NemoChonk Nano 95B. [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

An expert multiplies by two matrices. Between them, 85 to 91% of the values become zero, but the second matrix was still read completely.

## Measured

Decode after a 64K prompt: 80.4 tok/s before, 88.1 after (MXFP8 file).

## Result

The second matrix is now stored by column, and GPU and CPU read only the columns they need. The output is bit-identical. The idea comes from [Basalt](https://github.com/jesdga95/basalt).
