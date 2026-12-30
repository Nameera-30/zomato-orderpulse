# Week 1 Report: Data Engineering

## Data quality issues found and fixed
- (string "NaN " values, "conditions Sunny" prefix, "(min) 24" target, bad coordinates, midnight roll-over)

## Memory
- before: __ MB -> after: __ MB (__% smaller)

## Time split
- train __ -> __ | val __ -> __ | test __ -> __ (no date overlap)

## 5 EDA insights
1.
2.
3.
4.
5.

## Leakage check
- Rolling windows use closed="left" (covers [t-window, t)); tests/test_rolling.py fails if a future row leaks in.
- Excluded on purpose: actual_delivery_min, picked_up_at.