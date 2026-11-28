# Vendored CDF v2 core

Source: [tg12/cdf](https://github.com/tg12/cdf), by tg12 (MIT).
Pinned commit: [b6293c711a63ffd824f6453be9af8a3a6200c835](https://github.com/tg12/cdf/commit/b6293c711a63ffd824f6453be9af8a3a6200c835).
Original file: [cdf_v2.py](https://github.com/tg12/cdf/blob/b6293c711a63ffd824f6453be9af8a3a6200c835/cdf_v2.py).

- Original file SHA-256: `20e1fd68a22a1a782117f4e078e3defe1203dde6554f3913df566761ed270e02`.
- Original LICENSE SHA-256: `1f085f8bf2d900c6132ef58b986aefba2f981d5c3d4e45c8a1fd54d900d4a606`.
- LICENSE is copied byte for byte to [LICENSE](./LICENSE).
- All top-level UPPERCASE assignments and these complete classes are copied:
- `ConsolidationFeatures`: upstream lines 370–421.
- `OptimizationParams`: upstream lines 424–454.
- `FeatureEngineer`: upstream lines 462–685.
- `ConsolidationDetector`: upstream lines 693–1522.

The selected constants, class bodies, comments, and docstrings are unchanged.
The generated module only replaces the import list and omits unrelated
optimization, calibration, CSV loading, evaluation, and Plotly/dashboard code.
No dependency on Optuna, sklearn, or backtest_loader remains in this subset.

The public adapter is [adapter.py](../../core/adapter.py), and its measured
execution is [scoring.py](../../core/scoring.py). Original scoring formulas
and class bodies remain unchanged. All eight weights are fixed to 1/8.
The default `raw` input mode resets feature history at each contract boundary.
The explicit `continuous` wrapper keeps the same scorer on one consistently
adjusted price history while real contract identifiers reset anchors, phases
and confirmation proofs. See [continuous.py](../../core/continuous.py).
Decision i scores bars i-L through i-1 and publishes at the supplied close of
bar i. The adapter requires max(40, L) preceding bars in the current price-history
segment; continuous mode does not restart this warmup at an ordinary roll.
A score is a heuristic, not a probability.

Pure helper values are memoized only within one immutable feature frame;
duplicate close clocks disable memoization. The consolidation detector’s state policy is
our additional layer, rather than a claim made by the original author.

To reproduce the same vendored module, obtain the pinned source and its LICENSE
and run:

```bash
python -m consolidation_detector._vendor.cdf.reproduce pinned/cdf_v2.py --output reproduced
```

Both input hashes are checked before writing. The extractor parses Python's
AST without importing or executing upstream code. Only the generated module
and license are written; the final policy and its documentation are separate.
