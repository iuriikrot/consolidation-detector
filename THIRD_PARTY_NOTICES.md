# Third-party notices

## tg12/cdf

The original eight-component CDF score and feature-engineering code are from **tg12**, [tg12/cdf](https://github.com/tg12/cdf), under the MIT License.

- Pinned commit: [`b6293c711a63ffd824f6453be9af8a3a6200c835`](https://github.com/tg12/cdf/commit/b6293c711a63ffd824f6453be9af8a3a6200c835).
- Original source: [`cdf_v2.py`](https://github.com/tg12/cdf/blob/b6293c711a63ffd824f6453be9af8a3a6200c835/cdf_v2.py).
- Original source SHA-256: `20e1fd68a22a1a782117f4e078e3defe1203dde6554f3913df566761ed270e02`.
- Original MIT license SHA-256: `1f085f8bf2d900c6132ef58b986aefba2f981d5c3d4e45c8a1fd54d900d4a606`.
- Copyright notice: `Copyright (c) 2026 tg12`.

The runtime subset retains the upstream constants and complete class bodies of `ConsolidationFeatures`, `OptimizationParams`, `FeatureEngineer` and `ConsolidationDetector`, including comments and docstrings. Its imports are reduced; unrelated optimization, calibration, data loading and dashboard workflows are omitted. Refer to the vendored source and its adjacent license for the retained notice.

The fixed equal component weights, closed-prefix input adapter, bounded pure calculation caches, five-window score ledger, raw candidate lifecycle, current-range geometry, sequential confirmation, direction vetoes, phase clocks and final display are project integration choices. They are not presented as inventions of the upstream author, nor as a newly trained model.


Version 12.1 adds the project's deterministic full-block assembler over the retained v12 states. It fixes the initial confirmed-witness OHLC range, ends a block on the first candle whose high/low leaves that range, and applies the existing repeated-motion gate to the completed block. This integration is not part of the original tg12 formula and does not modify the vendored class bodies.
