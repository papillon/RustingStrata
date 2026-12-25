# Guess the next missing experts from the last token

**Did not help.** Model: Qwen4 35B-A3B (`UD-Q4_K_XL`). [Back to the overview](../WHAT_WE_TRIED.md)

## Problem

If we knew which experts would be missing next, the GPU could fetch them early.

## Measured

Only 5 to 17% of the missing experts had also been missing in the same layer for the previous token.

## Result

Too few hits to pay for the copies. Guessing from the previous layer instead is still untested.
