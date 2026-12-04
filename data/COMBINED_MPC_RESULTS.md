# Combined price, solar and modeled-demand MPC: offline financial diagnostic

All policies share the same illustrative tariff, battery physics, initial SOC and $0.20/kWh evaluator adjustment. The practical and oracle MPC variants share the frozen price hybrid unless explicitly marked price oracle, 12-hour horizon, four action candidates, 0.25 kWh SOC bins and $0.15/kWh planner terminal value; only their forecast information varies. Threshold and self-consumption are separate decision-time rules, and the MILP is a separate continuous-action whole-episode benchmark. The previously approved original unmasked solar and last-completed demand persistence remains the **provisional controller**. These are selected development episodes, not independent test or household bills. [Fixed design](COMBINED_MPC_EXPERIMENT_SPEC.md).

## Practical two-by-two and controls

The ordinary adapter checks the 144 UTC target starts, kW units, identifier, freshness and physical range for each saved solar or demand response. A bad field independently falls back to its last completed reading. The preparation and smoke checks found zero unexpected price/solar/demand fallbacks. Forecasts enter only MPC planning; realised observations alone drive `BatteryEnv` transitions and settlement. Existing original, solar-only, threshold and self traces were fingerprinted and replay-verified; only demand-using policies were newly simulated.

For each five-minute interval, net operating reward is export revenue minus import cost minus modeled battery wear. Evaluator-adjusted reward adds `0.95 × 0.20 AUD/kWh × (final stored battery kWh − initial stored battery kWh)` once at episode end. The 0.95 is discharge efficiency: one stored kWh yields only 0.95 AC kWh. The unchanged MPC instead chooses the first action of the best predicted 144-step path using `0.95 × 0.15 AUD/kWh × planned ending stored battery kWh` as its internal terminal term, then replans after the next completed reading. Its omitted initial-energy constant does not affect action choice. These values are held fixed across all MPC comparisons; the report correction changes no numeric result.

### Jan–Jun tuning windows

Sums are over independent episodes, each starting at 50% SOC. `Ordinary` and `spike-tagged` split **net interval reward** by whether the original spot exceeded $1.10/kWh; the terminal adjustment belongs only to the whole episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ threshold | Δ self | Δ provisional | Imports kWh | Charge-caused imports kWh | Exports kWh | Curtail kWh | Wear AUD | Throughput kWh | Ordinary net AUD | Spike-tagged net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | -8.645 | -11.686 | -10.361 | -1.114 | 0.000 | -1.272 | 33.844 | 2.537 | 24.558 | 1.410 | 3.041 | 135.558 | -11.686 | 0.000 |
| Threshold | -7.472 | -10.572 | -9.246 | 0.000 | 1.114 | -0.158 | 36.281 | 2.628 | 27.523 | 0.754 | 3.100 | 138.033 | -10.572 | 0.000 |
| Provisional: persistent solar+demand | -6.982 | -10.097 | -9.089 | 0.158 | 1.272 | 0.000 | 41.043 | 4.850 | 33.240 | 1.523 | 3.115 | 136.922 | -10.097 | 0.000 |
| Hybrid solar+persisted demand | -7.080 | -10.227 | -9.244 | 0.002 | 1.116 | -0.155 | 42.126 | 4.949 | 35.583 | 0.334 | 3.147 | 138.141 | -10.227 | 0.000 |
| Persistent solar+demand XGB | -6.845 | -10.041 | -9.117 | 0.130 | 1.244 | -0.028 | 41.410 | 7.201 | 33.998 | 1.422 | 3.196 | 139.861 | -10.041 | 0.000 |
| Hybrid solar+demand XGB | -6.794 | -10.205 | -9.304 | -0.058 | 1.056 | -0.216 | 44.034 | 11.651 | 37.483 | 0.226 | 3.411 | 148.804 | -10.205 | 0.000 |
| Persistent solar+calendar demand | -6.721 | -9.924 | -8.943 | 0.303 | 1.417 | 0.145 | 40.424 | 6.702 | 32.426 | 1.680 | 3.203 | 140.483 | -9.924 | 0.000 |

| Policy | Mean final SOC | Minimum SOC | Mean decision time ms | Summed simulation runtime s |
| --- | ---: | ---: | ---: | ---: |
| Self-consumption | 0.578 | 0.200 | 0.0 | 0.0 |
| Threshold | 0.578 | 0.200 | 0.0 | 0.0 |
| Provisional: persistent solar+demand | 0.559 | 0.200 | 60.5 | 104.6 |
| Hybrid solar+persisted demand | 0.558 | 0.200 | 95.8 | 165.7 |
| Persistent solar+demand XGB | 0.554 | 0.200 | 68.5 | 118.5 |
| Hybrid solar+demand XGB | 0.553 | 0.200 | 79.5 | 137.5 |
| Persistent solar+calendar demand | 0.557 | 0.200 | 81.2 | 140.4 |

Matched solar-demand adjusted-reward interaction: **-0.032 AUD** (`combined − solar-only − demand-only + original`). This is a nonadditive controller response on these episodes, not a forecast-error interaction.

### Reused Jul–Nov windows

Sums are over independent episodes, each starting at 50% SOC. `Ordinary` and `spike-tagged` split **net interval reward** by whether the original spot exceeded $1.10/kWh; the terminal adjustment belongs only to the whole episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ threshold | Δ self | Δ provisional | Imports kWh | Charge-caused imports kWh | Exports kWh | Curtail kWh | Wear AUD | Throughput kWh | Ordinary net AUD | Spike-tagged net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | -2.209 | -4.925 | -5.161 | 0.000 | 0.000 | 0.073 | 7.325 | 1.418 | 42.541 | 2.996 | 2.716 | 113.208 | -4.925 | 0.000 |
| Threshold | -2.209 | -4.925 | -5.161 | 0.000 | 0.000 | 0.073 | 7.325 | 1.418 | 42.541 | 2.996 | 2.716 | 113.208 | -4.925 | 0.000 |
| Provisional: persistent solar+demand | -2.425 | -5.093 | -5.234 | -0.073 | -0.073 | 0.000 | 8.476 | 1.353 | 44.322 | 1.946 | 2.668 | 111.695 | -5.093 | 0.000 |
| Hybrid solar+persisted demand | -1.825 | -5.026 | -6.012 | -0.851 | -0.851 | -0.778 | 8.666 | 1.551 | 48.421 | 1.565 | 3.201 | 129.499 | -5.026 | 0.000 |
| Persistent solar+demand XGB | -2.387 | -5.043 | -5.182 | -0.021 | -0.021 | 0.052 | 7.866 | 1.171 | 42.979 | 2.694 | 2.656 | 111.197 | -5.043 | 0.000 |
| Hybrid solar+demand XGB | -1.399 | -4.632 | -5.579 | -0.419 | -0.419 | -0.346 | 7.042 | 1.118 | 47.038 | 1.042 | 3.233 | 131.054 | -4.632 | 0.000 |
| Persistent solar+calendar demand | -2.376 | -4.993 | -5.229 | -0.069 | -0.069 | 0.004 | 8.008 | 0.850 | 44.479 | 1.957 | 2.618 | 109.048 | -4.993 | 0.000 |

| Policy | Mean final SOC | Minimum SOC | Mean decision time ms | Summed simulation runtime s |
| --- | ---: | ---: | ---: | ---: |
| Self-consumption | 0.479 | 0.200 | 0.0 | 0.0 |
| Threshold | 0.479 | 0.200 | 0.0 | 0.0 |
| Provisional: persistent solar+demand | 0.488 | 0.217 | 59.4 | 68.5 |
| Hybrid solar+persisted demand | 0.414 | 0.200 | 89.2 | 102.8 |
| Persistent solar+demand XGB | 0.488 | 0.234 | 98.2 | 113.2 |
| Hybrid solar+demand XGB | 0.417 | 0.200 | 106.5 | 122.8 |
| Persistent solar+calendar demand | 0.479 | 0.217 | 88.4 | 101.8 |

Matched solar-demand adjusted-reward interaction: **0.381 AUD** (`combined − solar-only − demand-only + original`). This is a nonadditive controller response on these episodes, not a forecast-error interaction.

### Observed original days

Sums are over independent episodes, each starting at 50% SOC. `Ordinary` and `spike-tagged` split **net interval reward** by whether the original spot exceeded $1.10/kWh; the terminal adjustment belongs only to the whole episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ threshold | Δ self | Δ provisional | Imports kWh | Charge-caused imports kWh | Exports kWh | Curtail kWh | Wear AUD | Throughput kWh | Ordinary net AUD | Spike-tagged net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | -2.066 | -4.124 | -1.417 | -34.527 | 0.000 | -33.658 | 3.911 | 0.986 | 40.495 | 2.372 | 2.058 | 101.764 | -4.223 | 0.099 |
| Threshold | 32.492 | 30.402 | 33.109 | 0.000 | 34.527 | 0.869 | 3.871 | 0.945 | 40.814 | 1.944 | 2.089 | 103.075 | -3.408 | 33.810 |
| Provisional: persistent solar+demand | 31.796 | 29.724 | 32.240 | -0.869 | 33.658 | 0.000 | 8.268 | 1.204 | 46.262 | 1.989 | 2.071 | 101.273 | -3.268 | 32.992 |
| Hybrid solar+persisted demand | 32.514 | 30.149 | 32.255 | -0.854 | 33.673 | 0.015 | 8.005 | 1.164 | 49.122 | 0.501 | 2.365 | 111.383 | -2.844 | 32.992 |
| Persistent solar+demand XGB | 33.721 | 31.250 | 32.135 | -0.974 | 33.552 | -0.105 | 7.797 | 1.407 | 53.990 | 1.965 | 2.471 | 109.083 | -1.742 | 32.992 |
| Hybrid solar+demand XGB | 34.296 | 31.647 | 32.178 | -0.931 | 33.595 | -0.062 | 6.870 | 0.763 | 55.857 | 0.745 | 2.649 | 114.619 | -1.346 | 32.992 |
| Persistent solar+calendar demand | 31.849 | 29.427 | 30.339 | -2.771 | 31.756 | -1.902 | 7.328 | 0.752 | 53.547 | 1.892 | 2.422 | 107.184 | -1.831 | 31.258 |

| Policy | Mean final SOC | Minimum SOC | Mean decision time ms | Summed simulation runtime s |
| --- | ---: | ---: | ---: | ---: |
| Self-consumption | 0.658 | 0.280 | 0.0 | 0.0 |
| Threshold | 0.658 | 0.280 | 0.0 | 0.0 |
| Provisional: persistent solar+demand | 0.647 | 0.280 | 506.1 | 437.3 |
| Hybrid solar+persisted demand | 0.623 | 0.254 | 79.9 | 69.1 |
| Persistent solar+demand XGB | 0.552 | 0.280 | 57.9 | 50.0 |
| Hybrid solar+demand XGB | 0.531 | 0.203 | 66.6 | 57.5 |
| Persistent solar+calendar demand | 0.553 | 0.282 | 56.9 | 49.2 |

Matched solar-demand adjusted-reward interaction: **0.028 AUD** (`combined − solar-only − demand-only + original`). This is a nonadditive controller response on these episodes, not a forecast-error interaction.

### Capped original days

Sums are over independent episodes, each starting at 50% SOC. `Ordinary` and `spike-tagged` split **net interval reward** by whether the original spot exceeded $1.10/kWh; the terminal adjustment belongs only to the whole episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ threshold | Δ self | Δ provisional | Imports kWh | Charge-caused imports kWh | Exports kWh | Curtail kWh | Wear AUD | Throughput kWh | Ordinary net AUD | Spike-tagged net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | -2.167 | -4.225 | -1.519 | -2.628 | 0.000 | -2.413 | 3.911 | 0.986 | 40.495 | 2.372 | 2.058 | 101.764 | -4.223 | -0.002 |
| Threshold | 0.492 | -1.598 | 1.109 | 0.000 | 2.628 | 0.215 | 3.871 | 0.945 | 40.814 | 1.944 | 2.089 | 103.075 | -3.408 | 1.810 |
| Provisional: persistent solar+demand | 0.661 | -1.453 | 0.894 | -0.215 | 2.413 | 0.000 | 8.727 | 1.679 | 47.382 | 2.171 | 2.114 | 102.116 | -3.221 | 1.768 |
| Hybrid solar+persisted demand | 1.396 | -1.026 | 1.001 | -0.108 | 2.519 | 0.107 | 8.208 | 1.367 | 49.466 | 0.675 | 2.422 | 113.351 | -2.795 | 1.768 |
| Persistent solar+demand XGB | 2.426 | -0.051 | 0.833 | -0.276 | 2.352 | -0.061 | 7.324 | 1.058 | 53.622 | 1.846 | 2.477 | 109.344 | -1.820 | 1.768 |
| Hybrid solar+demand XGB | 2.924 | 0.276 | 0.807 | -0.302 | 2.325 | -0.088 | 7.049 | 0.941 | 55.914 | 0.866 | 2.649 | 114.619 | -1.493 | 1.768 |
| Persistent solar+calendar demand | 2.162 | -0.264 | 0.648 | -0.461 | 2.167 | -0.246 | 7.597 | 1.070 | 53.652 | 2.050 | 2.425 | 107.300 | -1.943 | 1.679 |

| Policy | Mean final SOC | Minimum SOC | Mean decision time ms | Summed simulation runtime s |
| --- | ---: | ---: | ---: | ---: |
| Self-consumption | 0.658 | 0.280 | 0.0 | 0.0 |
| Threshold | 0.658 | 0.280 | 0.0 | 0.0 |
| Provisional: persistent solar+demand | 0.637 | 0.280 | 506.0 | 437.2 |
| Hybrid solar+persisted demand | 0.619 | 0.254 | 66.6 | 57.5 |
| Persistent solar+demand XGB | 0.552 | 0.280 | 61.7 | 53.3 |
| Hybrid solar+demand XGB | 0.531 | 0.203 | 77.7 | 67.1 |
| Persistent solar+calendar demand | 0.553 | 0.282 | 66.1 | 57.1 |

Matched solar-demand adjusted-reward interaction: **-0.133 AUD** (`combined − solar-only − demand-only + original`). This is a nonadditive controller response on these episodes, not a forecast-error interaction.

### Per-episode adjusted reward and combined deltas

Each row uses one matched episode and initial SOC. Cash, net reward, physical flows and runtime for every case remain in the machine-readable checkpoint.

| Case | Threshold | Self | Provisional | Solar only | Demand only | Combined | Calendar demand | Combined delta to threshold | Combined delta to self | Combined delta to provisional |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-02-10 | 2.168 | 1.053 | 2.271 | 2.266 | 2.221 | 2.252 | 2.300 | 0.085 | 1.199 | -0.019 |
| 2025-02-20 | -0.568 | -0.568 | -0.692 | -0.598 | -0.681 | -0.670 | -0.514 | -0.101 | -0.101 | 0.023 |
| 2025-05-21 | -10.846 | -10.846 | -10.668 | -10.912 | -10.657 | -10.887 | -10.730 | -0.041 | -0.041 | -0.219 |
| 2025-08-08 | -3.948 | -3.948 | -3.992 | -3.964 | -3.827 | -3.809 | -3.873 | 0.140 | 0.140 | 0.183 |
| 2025-10-11 | -1.212 | -1.212 | -1.242 | -2.048 | -1.355 | -1.771 | -1.357 | -0.558 | -0.558 | -0.528 |
| observed:2025-07-04 | -0.512 | -0.512 | -0.593 | -0.533 | -0.600 | -0.555 | -0.609 | -0.043 | -0.043 | 0.038 |
| observed:2025-09-20 | 0.015 | 0.015 | -0.186 | -0.241 | -0.146 | -0.363 | -0.153 | -0.378 | -0.378 | -0.177 |
| observed:2025-11-26 | 33.607 | -0.920 | 33.020 | 33.029 | 32.881 | 33.096 | 31.101 | -0.511 | 34.015 | 0.076 |
| capped:2025-07-04 | -0.512 | -0.512 | -0.593 | -0.533 | -0.600 | -0.555 | -0.609 | -0.043 | -0.043 | 0.038 |
| capped:2025-09-20 | 0.015 | 0.015 | -0.186 | -0.241 | -0.146 | -0.363 | -0.153 | -0.378 | -0.378 | -0.177 |
| capped:2025-11-26 | 1.607 | -1.021 | 1.674 | 1.775 | 1.580 | 1.725 | 1.411 | 0.118 | 2.745 | 0.051 |

Saved-response construction took 15.92 s for solar and 22.47 s for demand in the checkpointing run. Per-decision MPC timing above reads these prepared responses; it is not an end-to-end live inference latency measurement.

## Tuning-only descriptive selection

The highest three-window January–June adjusted-reward sum among the four fixed practical combinations was **original**. Its frozen tuning scores in AUD were combined=-9.304, demand_only=-9.117, original=-9.089, solar_only=-9.244. Reused July–November outcomes were not used to choose it. The original controller remains provisional pending review; a gain in demand MAE alone does not justify promotion.

## Oracle information and certified opportunity

Demand-only oracle sees true in-episode demand, with original solar and frozen price; beyond the episode it returns to demand XGBoost. Joint oracle sees true in-episode solar and demand, with frozen price; beyond the episode it returns to the practical combined input. All-oracle additionally sees in-episode true buy/sell prices; beyond the episode it also returns to the practical combined input. Each matching practical control is reported below. All oracles retain the same $0.15/kWh internal terminal value, 12-hour horizon and action/state approximation. The separate certified MILP sees the entire 48-hour episode, uses continuous actions and maximises the evaluator-adjusted objective directly. Its gap from all-oracle includes horizon, terminal-incentive and action/bin approximations as well as episode-edge effects; it is not solely numerical error.

| Window | Demand practical | Demand oracle | Joint practical | Joint oracle | All-oracle | Certified MILP | MILP − combined | MILP − all-oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-02-10 | 2.221 | 2.651 | 2.252 | 2.662 | 3.098 | 3.420 | 1.167 | 0.322 |
| 2025-02-20 | -0.681 | -0.181 | -0.670 | 0.024 | 0.042 | 0.158 | 0.828 | 0.116 |
| 2025-05-21 | -10.657 | -10.424 | -10.887 | -10.530 | -10.358 | -9.861 | 1.026 | 0.498 |
| 2025-08-08 | -3.827 | -3.521 | -3.809 | -3.472 | -3.438 | -3.369 | 0.439 | 0.068 |
| 2025-10-11 | -1.355 | -1.099 | -1.771 | -0.640 | -0.224 | 0.358 | 2.128 | 0.582 |

### Five-window financial and physical totals

| Policy | Cash AUD | Net AUD | Adjusted AUD | Imports kWh | Charge-caused imports kWh | Exports kWh | Curtail kWh | Wear AUD | Throughput kWh | Min SOC | Mean final SOC | Mean decision ms / solver s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision_self | -10.854 | -16.611 | -15.521 | 41.169 | 3.955 | 67.098 | 4.406 | 5.757 | 248.766 | 0.200 | 0.538 | 0.0 ms |
| decision_threshold | -9.681 | -15.497 | -14.407 | 43.606 | 4.047 | 70.064 | 3.750 | 5.816 | 251.240 | 0.200 | 0.538 | 0.0 ms |
| original | -9.407 | -15.190 | -14.322 | 49.519 | 6.203 | 77.562 | 3.469 | 5.783 | 248.617 | 0.200 | 0.530 | 60.1 ms |
| solar_only | -8.905 | -15.254 | -15.256 | 50.793 | 6.500 | 84.003 | 1.899 | 6.348 | 267.640 | 0.200 | 0.500 | 93.2 ms |
| demand_only | -9.233 | -15.084 | -14.299 | 49.276 | 8.372 | 76.978 | 4.116 | 5.852 | 251.058 | 0.200 | 0.528 | 80.4 ms |
| combined | -8.193 | -14.837 | -14.884 | 51.075 | 12.768 | 84.521 | 1.269 | 6.644 | 279.859 | 0.200 | 0.498 | 90.3 ms |
| demand_oracle | -7.698 | -13.525 | -12.575 | 40.959 | 5.309 | 67.662 | 4.252 | 5.827 | 250.944 | 0.200 | 0.533 | 67.4 ms |
| joint_solar_demand_oracle | -6.148 | -12.689 | -11.956 | 37.989 | 6.372 | 67.958 | 0.651 | 6.541 | 279.825 | 0.200 | 0.526 | 70.8 ms |
| all_oracle | -5.114 | -11.617 | -10.880 | 38.545 | 5.881 | 66.861 | 2.363 | 6.503 | 278.254 | 0.200 | 0.526 | 71.1 ms |
| milp | -4.274 | -11.065 | -9.295 | 40.218 | 11.026 | 63.548 | 1.004 | 6.791 | 296.107 | 0.200 | 0.562 | 3.66 s |

Oracle padding uses the **matching practical** forecast for every target beyond the last recorded interval. Across five windows, beyond-edge target-step uses were demand_oracle=51480, joint_solar_demand_oracle=51480, all_oracle=51480; the count is identical by design, but practical fallback content differs for demand-only versus joint/all. No opportunity-capture ratios are reported where a small denominator could mislead. Individual case cash/net/adjusted, imports, exports, curtailment, wear, SOC and runtime remain in the [machine-readable checkpoint](derived/combined_mpc_v1/results.json).

## Net-demand diagnostic

Net demand is household load minus solar kW. These matched target pairs are restricted to intervals inside each episode; realised prices only select retrospective expensive-import groups. The full 144-horizon MAE/RMSE/bias for every method and group is in [CSV](derived/combined_mpc_v1/net_demand_per_horizon.csv). Net surplus is net demand <0; expensive import means realised buy >=$0.30/kWh and net demand >0; near export saturation means actual net demand <=−4.5 kW. Forecast residual correlation is Pearson correlation between solar and demand errors on the same target pairs.

| Group | Forecast inputs | Net MAE kW | RMSE kW | Bias kW | Surplus F1 | Expensive-import MAE kW | Near-cap MAE kW | Morning peak MAE kW | Evening peak MAE kW | Solar-demand residual corr. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jan–Jun windows | original | 1.564 | 2.312 | 0.032 | 0.352 | 1.289 | 4.882 | 1.067 | 3.598 | -0.246 |
| Jan–Jun windows | solar_only | 0.812 | 1.106 | -0.420 | 0.825 | 0.614 | 1.152 | 1.093 | 1.053 | 0.053 |
| Jan–Jun windows | demand_only | 1.373 | 2.158 | 0.122 | 0.393 | 0.892 | 4.763 | 0.107 | 2.459 | -0.120 |
| Jan–Jun windows | combined | 0.563 | 0.957 | -0.330 | 0.872 | 0.246 | 1.047 | 0.160 | 0.076 | 0.172 |
| Jan–Jun windows | calendar_demand | 1.352 | 2.128 | 0.087 | 0.408 | 0.890 | 4.702 | 0.102 | 2.512 | 0.068 |
| Reused windows/days | original | 2.553 | 3.462 | -0.089 | 0.399 | 2.378 | 4.632 | 0.652 | 6.897 | 0.152 |
| Reused windows/days | solar_only | 0.670 | 0.939 | -0.133 | 0.948 | 0.573 | 0.562 | 0.877 | 1.093 | 0.102 |
| Reused windows/days | demand_only | 2.473 | 3.443 | -0.084 | 0.420 | 2.092 | 4.607 | 0.323 | 6.044 | 0.202 |
| Reused windows/days | combined | 0.362 | 0.648 | -0.128 | 0.959 | 0.135 | 0.504 | 0.086 | 0.369 | 0.206 |
| Reused windows/days | calendar_demand | 2.507 | 3.469 | -0.192 | 0.424 | 2.129 | 4.493 | 0.347 | 6.168 | 0.131 |

Classification counts, per-horizon metrics, matching sample trajectories and group sizes are in [`net_demand.json`](derived/combined_mpc_v1/net_demand.json). Better separate solar and demand MAE need not improve their difference or battery dispatch: `net error = demand error − solar error`, so `Var(net error) = Var(demand error)+Var(solar error)−2 Cov(demand error, solar error)`. The covariance is measured, not an assumption.

### Representative same-state first actions

These dates were chosen **after** seeing the trace as the largest realised-action difference between original and combined MPC. Each comparison resets to the original policy's starting SOC at that decision and holds the last completed observation and frozen price forecast fixed. Only practical solar/demand forecasts change. Positive action charges; negative action discharges. The immediate reward omits future SOC opportunity cost.

| Decision Sydney | Fixed SOC | Original request/executed kW | Solar-only kW | Demand-only kW | Combined kW | Original 12h mean solar/load kW | Combined 12h mean solar/load kW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-02-20T08:00:00+11:00 | 0.281 | 5.000/5.000 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.207/1.553 | 1.912/1.141 |
| 2025-08-08T07:15:00+10:00 | 0.315 | -1.135/-1.135 | -5.000/-5.000 | -1.168/-1.168 | -5.000/-5.000 | 0.448/1.583 | 1.638/0.964 |
| 2025-10-11T10:10:00+11:00 | 0.444 | 0.000/-0.000 | 5.944/5.000 | 0.000/-0.000 | 6.123/5.000 | 6.781/0.837 | 4.071/1.211 |

On reused development episodes, the combined inputs reduce matched net-demand MAE from 2.553 to 0.362 kW, while the combined MPC changes adjusted reward by -0.346 AUD on the two reused 48-hour windows. The forecast-error score covers those windows plus the three original observed days, so the subsets differ; this is a directional diagnostic, not a paired forecast-score/financial causal estimate.

The full same-state record includes realised first-interval flows and immediate reward. It illustrates action sensitivity, not a causal attribution of episode-level financial differences.

## Figures and limits

See [adjusted reward by case](../plots/combined_mpc_v1/reward_by_case.png), [SOC/actions](../plots/combined_mpc_v1/dispatch_2025-08-08.png), [net-demand error by horizon](../plots/combined_mpc_v1/net_horizon_mae.png) and [net-demand trajectories](../plots/combined_mpc_v1/net_trajectories.png). Runtime comparisons include different cached-source and model-preparation paths; per-decision planner time is more comparable than entire process wall time. The household demand and solar are modeled proxies, the tariff/hardware are hypothetical, the dates were previously inspected, and no held-out summer, live feed or hardware was used.
