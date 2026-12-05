# Advanced price features: separate six-column extension

The [fixed design](ADVANCED_PRICE_FORECAST_SPEC.md) retains the original 41 columns in exactly their previous order. Each new column is appended only in the `advanced_price_v1` experiment, whose feature arrays and source hashes are under `data/features/advanced_price_v1/`. The target remains the realised NSW1 wholesale price of the five-minute interval **starting** at `t+h`, where `h` is one of the exact scored offsets. An outcome, target timestamp, partition flag, local-fold metadata field or future realised weather/price/demand value is never appended to a predictor matrix.

At decision start `t`, the newest price/demand observation used is for `[t−5,t)`, under the existing **zero additional publication delay** assumption. This is an optimistic historical proxy because monthly AEMO files can be revised and do not certify first-publication times. All windows below use elapsed UTC five-minute intervals, so Sydney daylight-saving transitions cannot duplicate or skip a lookback row. Prices are AUD/kWh, regional demand is MW, and fractions are unitless. Negative and extreme prices are preserved.

| Feature | Definition from completed observations | Earliest data required |
| --- | --- | --- |
| `negative_fraction_60m` | Fraction of 12 prices in `[t−60,t)` below 0 | `t−60 min` |
| `negative_fraction_360m` | Fraction of 72 prices in `[t−360,t)` below 0 | `t−360 min` |
| `negative_run_360m_steps` | Consecutive negative completed prices ending at `t−5`, capped at 72 five-minute steps | Up to `t−360 min` |
| `price_abs_change_60m_mean_aud_per_kwh` | Mean of 11 adjacent absolute changes among the 12 prices in `[t−60,t)` | `t−60 min` |
| `demand_trailing_60m_mean_mw` | Mean NSW1 regional demand in `[t−60,t)` | `t−60 min` |
| `demand_change_5m_vs_1440m_mw` | Demand at `t−5` minus demand at `t−1440` | `t−1440 min` |

The first four form the prespecified price-state ablation; the last two form the demand ablation; the full extension uses all six. Existing 41-column features already include local calendar, lagged price and regional demand, trailing price mean/standard deviation/min/max, and price/demand changes. This extension specifically tests negative-price duration, short-term roughness, and demand level/day change. Historical renewable-generation and predispatch fields remain excluded because their exact decision-time publication and fallback contracts have not been established for the full development period. The primary forecasting model stays independent of predispatch.

The builder uses cumulative sums and a capped run counter, and checks strictly ordered UTC origins. Unit tests change future realised prices while holding the past fixed and verify that an earlier feature row is unchanged. Train, tuning and reused-development feature arrays are separate and fingerprinted; full-horizon target eligibility continues to enforce chronological boundaries and the January development-week exclusion.
