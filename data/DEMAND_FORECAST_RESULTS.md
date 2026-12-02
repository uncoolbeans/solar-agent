# Initial modeled-household-demand 144-point forecast benchmark

This is an **offline simulator-proxy benchmark**, not home telemetry or a bill forecast. The provisional trading controller is unchanged and does not consume these demand forecasts. [Fixed design](ECONOMIC_DEMAND_EXPERIMENT_SPEC.md).

## Source and availability audit

The processed five-minute `realised_modeled_household_load_kw` is generated as `max(0.15, 0.60 + morning_bump + 1.05×evening_bump + cooling_bump + Gaussian_noise)` in kW. The morning bump is centered at 07:30 local (1 kW, width 1.15 h); evening at 19:00 (1.05 kW, width 1.8 h). Cooling is `max(0, ERA5_temperature_c − 24) × 0.25 × bump(hour, 16, 4)`. Hourly ERA5 reanalysis temperature is repeated within each hour. There is no explicit weekday or weekend effect and no real household occupancy or appliances. Seasonal variation enters through historical reanalysis temperature; the fixed clock pattern is the same throughout the year. This is modeled **power**, not measured home load. Multiply a five-minute kW value by 1/12 h for kWh.

The historical pipeline restarts `Random(42)` for each local month and draws independent Gaussian noise with standard deviation 0.10 kW per five-minute interval. The resulting stochastic sequence **repeats exactly at matching January monthly positions in 2023, 2024 and 2025** (residual maximum difference below 5e-16 kW after subtracting the deterministic formula). This is a significant artifact: even though no seed, RNG state, future temperature or future load is passed as a predictor, a model might indirectly learn repeated temporal detail. The scores cannot establish generalisation to genuinely independent home noise. The source series and frozen replay were not modified.

Loaded January 2023–November 2025 only: 306,720 contiguous UTC interval-start rows, with Australia/Sydney local calendar features and explicit DST folds. Targets are exact interval starts t+0 through t+715 minutes; the latest available demand interval ends at t. Previous-day/week baselines match Sydney wall-clock time, using exact UTC-day/week fallback when local DST times are invalid/ambiguous; every source is checked strictly earlier than t. Training contains 208,357 eligible origins, tuning 49,838 and reused July–November evaluation 43,909. A 7-day-plus-1-hour warm-up and 12-hour target boundary remove other origins, and January 13–19 2025 development-week origins/targets are excluded. Earlier partition history may supply context but no training target crosses a partition.

## Methods and training

The four baselines use latest completed demand, target-clock previous local day, target-clock previous local week, and a **training-only** median for each local weekday/five-minute slot. The XGBoost model shares one function across horizons: `predicted load = f(completed-load lags, trailing statistics, target-aligned completed day/week values, training profile, known calendar, horizon minutes)`. It has 22 predictors and a free scalar output clipped to [0,20] kW at inference. The target is modeled demand kW. No future realised temperature is used; including it would leak reanalysis. No generator seed or deterministic load formula is used as a feature.

ERA5 is a retrospective reconstruction whose publication/revision timing is not established for five-minute decisions. Even historical ERA5 temperature was omitted as an input rather than treating its reconstructed value as a live reading. A later experiment could add timestamped home or issued-weather observations after validating their availability.

Training used one rotating five-minute phase per local day (17,363 origins × 144 = 2,500,272 rows), tuning early stopping used 4,153 origins × 144 = 598,032 rows. The float32 feature matrices were estimated before construction at 209.8 MiB train and 50.2 MiB tuning, plus labels and XGBoost overhead. Direct MAE objective, histogram trees, 250-tree budget, depth 5, learning rate 0.05, 0.8 row/column subsampling, child weight 10, alpha 0.1, lambda 1, seed 42, 8 threads, and 20-round tuning-MAE patience were fixed before fit. The selected iteration was 249 (the final budget iteration, so early stopping did not trigger). Training fit took 23.29 s; saved model size 0.99 MiB. XGBoost and NumPy/Matplotlib are existing pinned project dependencies; no interpreter change.

The provisional method was selected on the **all-origin January–June mean of 144 equal-horizon MAEs** only: **demand_xgb_v1**. July–November is previously reused development evaluation, not independent test. All five methods are scored on identical origins/targets and genuine modeled-load values. No summer holdout was read.

## Matched forecast scores

| Period | Method | MAE kW | RMSE kW | Bias kW | Daily energy MAE kWh | Morning peak MAE kW | Evening peak MAE kW |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tune | Latest completed | 0.4998 | 0.6779 | -0.0013 | 9.032 | 1.167 | 1.299 |
| tune | Previous local day | 0.1864 | 0.3402 | 0.0004 | 2.182 | 0.056 | 0.226 |
| tune | Previous local week | 0.2342 | 0.4432 | 0.0153 | 3.363 | 0.060 | 0.352 |
| tune | Training calendar median | 0.1681 | 0.3694 | -0.0799 | 2.585 | 0.132 | 0.302 |
| tune | Horizon-conditioned XGBoost | 0.1364 | 0.2524 | -0.0270 | 1.676 | 0.144 | 0.275 |
| evaluate | Latest completed | 0.4890 | 0.6583 | -0.0012 | 8.951 | 1.166 | 1.313 |
| evaluate | Previous local day | 0.2003 | 0.3854 | -0.0016 | 2.437 | 0.053 | 0.293 |
| evaluate | Previous local week | 0.2138 | 0.4101 | -0.0194 | 2.749 | 0.061 | 0.321 |
| evaluate | Training calendar median | 0.1565 | 0.3402 | -0.0613 | 2.253 | 0.128 | 0.285 |
| evaluate | Horizon-conditioned XGBoost | 0.1373 | 0.2672 | -0.0344 | 1.661 | 0.151 | 0.302 |

Daily energy and peak metrics use two consecutive 12-hour forecasts issued at local 00:00 and 12:00 on complete 24-hour Sydney days (173 tuning, 152 reused evaluation); DST-length days are excluded. Morning peak means maximum demand during 06:00–09:55, evening during 17:00–21:55. Mean prediction bias is predicted minus actual. The full **per-horizon MAE, RMSE and bias for all five methods** is in [`per_horizon_metrics.csv`](models/demand_forecast_v1/per_horizon_metrics.csv). Selected checkpoints:

| Period | Horizon | Latest MAE | Previous day MAE | Calendar MAE | XGB MAE | XGB RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tune | +0 min | 0.1151 | 0.1859 | 0.1674 | 0.1036 | 0.1452 |
| tune | +60 min | 0.2388 | 0.1860 | 0.1675 | 0.1075 | 0.1585 |
| tune | +360 min | 0.6421 | 0.1866 | 0.1682 | 0.1445 | 0.2723 |
| tune | +715 min | 0.3956 | 0.1866 | 0.1682 | 0.1498 | 0.2912 |
| evaluate | +0 min | 0.1149 | 0.1995 | 0.1558 | 0.1018 | 0.1495 |
| evaluate | +60 min | 0.2386 | 0.1997 | 0.1559 | 0.1076 | 0.1648 |
| evaluate | +360 min | 0.6359 | 0.2004 | 0.1567 | 0.1459 | 0.2916 |
| evaluate | +715 min | 0.3644 | 0.2006 | 0.1567 | 0.1509 | 0.3060 |

Low/high load use **training-only** p10=0.544 kW and p90=1.636 kW. Conditional MAEs below are matched target-pair scores; overlapping predictions from nearby origins are intentionally included, so confidence intervals must respect time dependence.

| Period | Method | Low-load MAE | High-load MAE | Weekday MAE | Weekend MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| tune | latest_persistence | 0.550 | 0.906 | 0.494 | 0.514 |
| tune | previous_local_day | 0.175 | 0.414 | 0.193 | 0.170 |
| tune | previous_local_week | 0.189 | 0.646 | 0.229 | 0.246 |
| tune | training_calendar_profile | 0.144 | 0.734 | 0.160 | 0.189 |
| tune | demand_xgb_v1 | 0.149 | 0.425 | 0.136 | 0.138 |
| evaluate | latest_persistence | 0.529 | 0.907 | 0.490 | 0.486 |
| evaluate | previous_local_day | 0.175 | 0.537 | 0.205 | 0.188 |
| evaluate | previous_local_week | 0.175 | 0.678 | 0.215 | 0.212 |
| evaluate | training_calendar_profile | 0.146 | 0.721 | 0.158 | 0.153 |
| evaluate | demand_xgb_v1 | 0.146 | 0.499 | 0.139 | 0.132 |

## Interpretation and reproducibility

The XGBoost model improves mean interval and daily-energy MAE over the calendar profile on both periods. This supports learning some recurring load shape and temperature-season proxies from past load/calendar. If the stated 0.10 kW Gaussian noise were genuinely independent of every available predictor, even its exact conditional mean would have expected noise-only MAE `0.10 × sqrt(2/pi) ≈ 0.080 kW`. The repeated monthly sequence weakens that irreducible-error argument here. These results do **not** prove a real-home gain: the target is generated from a fixed Gaussian-bump formula. The model remains biased low (reused evaluation −0.034 kW), and its reused morning/evening peak MAEs (0.151/0.302 kW) are worse than previous-day morning (0.053 kW) and calendar-profile evening (0.285 kW). High-load errors remain much larger than low-load errors. A lower pointwise MAE may therefore miss the demand hours of greatest import-avoidance value.

Batched XGBoost prediction alone took 0.052 ms per prepared 144-point origin on reused evaluation; Python feature assembly is excluded. 0 of 6322896 XGBoost outputs required [0,20] clipping. Model JSON, feature ordering, source checksums, training profile, learning curve, exact configuration and metrics are saved in [`data/models/demand_forecast_v1`](models/demand_forecast_v1/design.json). Results can vary slightly across XGBoost/platform versions and threading; saved-model inference and feature parity are tested. The interface rejects future/stale/missing input and falls back to the training-only calendar profile. Nothing is integrated with MPC.

See [learning curves](../plots/economic_demand_v1/demand_learning.png), [MAE by horizon](../plots/economic_demand_v1/demand_horizon_mae.png) and [sample 1](../plots/economic_demand_v1/demand_trajectory_1.png), [sample 2](../plots/economic_demand_v1/demand_trajectory_2.png), [sample 3](../plots/economic_demand_v1/demand_trajectory_3.png). Future reviewed work may compare decision-focused learning or economically weighted load objectives, but any such experiment needs leakage-safe demand/weather inputs and matched financial evaluation. No price/solar model or MPC parameter was changed.
