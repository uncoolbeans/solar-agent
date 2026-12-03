# Independent-noise modeled-demand robustness diagnostic

This is a separately versioned **development-only synthetic data** sensitivity, not real household telemetry or an independent summer test. The existing processed series, seven-day frozen replay, original demand model and all prior financial artifacts remain unchanged. [Fixed design](DEMAND_NOISE_ROBUSTNESS_SPEC.md).

## Source change and verification

The alternative target keeps the original deterministic daily morning/evening and ERA5-temperature cooling formula, 0.15 kW floor, five-minute UTC/Sydney timestamps, and Gaussian 0.10 kW noise scale. A UTC timestamp-keyed SHA-256 seed produces one reproducible pseudorandom Gaussian draw per interval; the generator state/seed is never a model input. Unlike the frozen pipeline, the draw does not restart at each month. `manifest.json` records the original processed-source checksums and new array checksum. Matching January residual correlations were:

| Years | Frozen repeated noise corr. | Independent-noise corr. |
| --- | ---: | ---: |
| 2023 / 2024 | 1.0000 | 0.0089 |
| 2023 / 2025 | 1.0000 | 0.0091 |
| 2024 / 2025 | 1.0000 | -0.0141 |

The alternate array contains 306720 intervals, with residual standard deviation 0.1001 kW. This removes the diagnosed *cross-year repetition*; it cannot make the fixed load-shape formula realistic.

## Matched forecasting benchmark on the alternative path

The same eligible origins, 22 feature definitions, rotating-hour training sample, four baselines, 250-tree XGBoost architecture and training-only selection rule were used. The calendar median was refit on alternative 2023–2024 training rows, and the model was saved separately. No generator state, future realised demand or weather was supplied to predictors. Scores for each path compare methods **within that path**; direct old-versus-new score changes reflect a changed target distribution.

| Path | Period | Latest MAE | Previous day MAE | Previous week MAE | Calendar MAE | XGBoost MAE | XGBoost RMSE | XGBoost bias |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen repeated noise | tune | 0.4998 | 0.1864 | 0.2342 | 0.1681 | 0.1364 | 0.2524 | -0.0270 |
| Frozen repeated noise | evaluate | 0.4890 | 0.2003 | 0.2138 | 0.1565 | 0.1373 | 0.2672 | -0.0344 |
| Independent noise | tune | 0.4994 | 0.1865 | 0.2325 | 0.1688 | 0.1376 | 0.2529 | -0.0270 |
| Independent noise | evaluate | 0.4884 | 0.2007 | 0.2126 | 0.1578 | 0.1389 | 0.2677 | -0.0331 |

The independent-noise model's selected boosting iteration was 249, fit runtime 28.68 s, size 0.98 MiB; its tuning-selected method was **demand_xgb_v1**. Full 144-horizon and conditional metrics, training curve and source fingerprints are in [`data/models/demand_forecast_independent_noise_v1`](models/demand_forecast_independent_noise_v1/results.json).

## Matched financial robustness on alternative demand

The two prespecified 48-hour windows are 20 February (negative-price tuning) and 8 August (low-solar reused development). Every listed policy and the certified MILP was **recomputed** against the same alternative realised demand path, including settlement, wear and terminal adjustment. Frozen price/solar response sources do not use modeled household load; the demand model and completed histories use the alternative path. The original-path gains are shown only as within-path differences, never as matched dollar-level comparisons across different loads.

| Demand path | Window | Threshold adjusted AUD | Original MPC adjusted AUD | Combined adjusted AUD | Certified MILP adjusted AUD | Combined − original AUD | MILP − combined AUD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen repeated noise | 2025-02-20 | -0.568 | -0.692 | -0.670 | 0.158 | 0.023 | 0.828 |
| Independent noise | 2025-02-20 | -0.562 | -0.582 | -0.692 | 0.136 | -0.110 | 0.827 |
| Frozen repeated noise | 2025-08-08 | -3.948 | -3.992 | -3.809 | -3.369 | 0.183 | 0.439 |
| Independent noise | 2025-08-08 | -3.949 | -4.006 | -3.822 | -3.390 | 0.184 | 0.432 |

The alternative financial checkpoint also saves self-consumption, cash/net/adjusted reward, imports including charging-caused imports, exports, curtailment, wear, throughput, SOC, solver status/bound/gap and replay discrepancy. The small two-window check diagnoses sensitivity to one synthetic noise defect. It cannot establish field demand behaviour, actual battery economics, or a robust controller change. The original persistence controller remains provisional.

See [forecast MAE comparison](../plots/combined_mpc_v1/noise_forecast_comparison.png) and [matched path control gains](../plots/combined_mpc_v1/noise_financial_comparison.png). No held-out summer or hardware was used.
