# First forecast-driven MPC financial comparison

This is **reused development evaluation**, not an independent test. The three Sydney-local days were fixed from market regimes before the financial runs; January 13–19 was excluded. No December 2025–February 2026 held-out data was read. The equipment, household demand and spot-linked retailer tariff are illustrative.

## Fixed design and interpretation

Every policy starts each day at 50% SOC with the preceding completed interval available. MPC plans 144 five-minute intervals (12 hours), retains the original four requests and 0.25 kWh state bins, and uses the same $0.20/kWh internal terminal value. Financial evaluation adds only the existing final-minus-initial energy adjustment at $0.20/kWh. Solar and load persist from the latest completed interval for every MPC. Predicted wholesale prices are converted with `buy = spot + 0.17` and `sell = spot - 0.01` AUD/kWh; settlement separately uses realised spot and the same mapping.

The frozen price choices are persistence, 144 direct XGBoost outputs, fixed +0/+5 persistence hybrid, tuning-selected +0/+5/+10 persistence hybrid, and the 144-output TCN. The three rule baselines see only completed readings or the current clock. The perfect-foresight MILP is an offline, future-informed upper reference where its solver certifies and simulator replay agrees.

At each decision the MPC maximises `sum(sell_k * export_kWh_k - buy_k * import_kWh_k - 0.05 * discharge_kWh_k) + 0.95 * 0.20 * ending_battery_kWh` over its 144 predicted intervals. Its physical update is `E_next = E + 0.95 * charge_kW * 5/60 - discharge_kW * (5/60) / 0.95`, with the existing reserve, capacity, power and export constraints. It searches the same four candidate requests, merges states in 0.25 kWh bins, executes only the first requested action, then replans from the measured next SOC. The evaluator separately adds `0.95 * 0.20 * (E_final - E_initial)` once at the end of the daily episode; it does not use predicted prices for settlement.

**Net operating profit** is export revenue minus grid-import expenditure minus modeled discharge wear. Positive net profit means net cash inflow under the illustrative tariff; it is not an estimated household bill saving. The `vs self` and `vs threshold` columns are incremental *terminal-adjusted* dollars relative to those matched policies. Equivalent cycles equal AC charge-plus-discharge throughput divided by twice the 30 kWh usable battery capacity. Solar self-consumption uses a one-bus attribution convention: `min(solar, max(0, load + executed battery power))` per interval; physical provenance of exported electricity is not observable in this simulator.

## Smoke test and computational cost

The first 12 decisions passed full feature-to-model-to-MPC-to-settlement replay with 0 forecast fallbacks. XGBoost/TCN inference took 1.32 s and the twelve MPC decisions took 1.00 s. Total script wall time including loading and feature verification was 1008.2 s. These are measured on this machine and include offline data preparation where noted.

## Three-day sums with independent daily battery resets

These sums describe the selected development episodes, not a three-day chronological operating schedule. Each day starts at 50% SOC.

| Policy | Observed net AUD | Observed adjusted AUD | Capped net AUD | Capped adjusted AUD | Capped vs threshold adjusted AUD |
| --- | ---: | ---: | ---: | ---: | ---: |
| decision_self | -4.124 | -1.417 | -4.225 | -1.519 | -2.628 |
| decision_threshold | +30.402 | +33.109 | -1.598 | +1.109 | +0.000 |
| evening_schedule | -2.355 | -6.005 | -2.456 | -6.106 | -7.215 |
| persistence_mpc | +26.032 | +29.784 | -5.192 | -1.440 | -2.549 |
| direct | +25.932 | +30.542 | -4.820 | -0.210 | -1.319 |
| hybrid_fixed | +25.793 | +30.458 | -5.009 | -0.564 | -1.673 |
| hybrid_tuned | +25.962 | +30.643 | -5.231 | -0.764 | -1.873 |
| tcn | +27.177 | +29.815 | -3.193 | -0.099 | -1.208 |
| perfect_foresight | +32.500 | +36.697 | +0.500 | +4.697 | +3.588 |

## Observed wholesale scenario

### 2025-07-04

Original wholesale: 3 negative and 0 >$1.10/kWh intervals; daily maximum $0.300/kWh. Forecast inference took 32.83 s for 288 decisions.

| Policy | Export AUD | Import AUD | Wear AUD | Net AUD | Adjusted AUD | vs self AUD | vs threshold AUD | Import kWh | Export kWh | Throughput kWh | Cycles | Curtail kWh | Solar onsite kWh | SOC min/max/final | Runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| decision_self | 0.209 | 0.501 | 0.749 | -1.040 | -0.512 | +0.000 | +0.000 | 1.64 | 1.61 | 34.48 | 0.575 | 0.00 | 25.56 | 28.0/89.8/59.3% | 0.00 |
| decision_threshold | 0.209 | 0.501 | 0.749 | -1.040 | -0.512 | +0.000 | +0.000 | 1.64 | 1.61 | 34.48 | 0.575 | 0.00 | 25.56 | 28.0/89.8/59.3% | 0.00 |
| direct | 0.280 | 0.488 | 0.767 | -0.975 | -0.523 | -0.010 | -0.010 | 1.61 | 1.96 | 34.83 | 0.580 | 0.00 | 25.55 | 28.0/89.7/57.9% | 22.41 |
| evening_schedule | 2.471 | 0.420 | 1.279 | +0.772 | -0.824 | -0.311 | -0.311 | 1.43 | 12.02 | 45.10 | 0.752 | 0.00 | 25.56 | 22.0/89.8/22.0% | 0.00 |
| hybrid_fixed | 0.337 | 0.692 | 0.783 | -1.137 | -0.548 | -0.035 | -0.035 | 2.67 | 2.22 | 36.26 | 0.604 | 0.00 | 25.58 | 28.0/93.2/60.3% | 21.39 |
| hybrid_tuned | 0.280 | 0.651 | 0.767 | -1.138 | -0.526 | -0.014 | -0.014 | 2.46 | 1.93 | 35.71 | 0.595 | 0.00 | 25.58 | 28.0/92.5/60.7% | 21.18 |
| perfect_foresight | 0.521 | 0.215 | 0.846 | -0.540 | -0.176 | +0.337 | +0.337 | 1.26 | 1.93 | 37.67 | 0.628 | 0.00 | 26.30 | 23.8/89.5/56.4% | 0.00 |
| persistence_mpc | 0.368 | 0.655 | 0.766 | -1.053 | -1.470 | -0.958 | -0.958 | 2.45 | 7.62 | 29.97 | 0.500 | 0.00 | 19.78 | 28.0/73.2/42.7% | 21.64 |
| tcn | 0.996 | 0.507 | 0.933 | -0.444 | -0.704 | -0.192 | -0.192 | 1.63 | 5.57 | 37.88 | 0.631 | 0.00 | 25.15 | 28.6/89.5/45.4% | 20.80 |

| Price input | First-interval MAE AUD/kWh | 144-point trajectory MAE AUD/kWh | Forecasts |
| --- | ---: | ---: | ---: |
| persistence_mpc | 0.01981 | 0.08892 | 288 |
| direct | 0.01864 | 0.03109 | 288 |
| hybrid_fixed | 0.01981 | 0.03112 | 288 |
| hybrid_tuned | 0.01981 | 0.03115 | 288 |
| tcn | 0.02987 | 0.03269 | 288 |

Lowest 144-point trajectory MAE: **direct**. Highest adjusted profit among the five MPC price inputs: **direct**. These rankings are descriptive on the selected development day.

| Policy | Ordinary-interval net AUD | Original >$1.10 interval net AUD | Forecast fallbacks |
| --- | ---: | ---: | ---: |
| decision_self | -1.040 | +0.000 | 0 |
| decision_threshold | -1.040 | +0.000 | 0 |
| direct | -0.975 | +0.000 | 0 |
| evening_schedule | +0.772 | +0.000 | 0 |
| hybrid_fixed | -1.137 | +0.000 | 0 |
| hybrid_tuned | -1.138 | +0.000 | 0 |
| perfect_foresight | -0.540 | +0.000 | 0 |
| persistence_mpc | -1.053 | +0.000 | 0 |
| tcn | -0.444 | +0.000 | 0 |

Perfect-foresight HiGHS status: `kOptimal`; relative gap 0; objective bound $-0.1757; replay agrees: True; proven optimum: True; total solve/replay runtime 0.16 s.

### 2025-09-20

Original wholesale: 118 negative and 0 >$1.10/kWh intervals; daily maximum $0.093/kWh. Forecast inference took 32.91 s for 288 decisions.

| Policy | Export AUD | Import AUD | Wear AUD | Net AUD | Adjusted AUD | vs self AUD | vs threshold AUD | Import kWh | Export kWh | Throughput kWh | Cycles | Curtail kWh | Solar onsite kWh | SOC min/max/final | Runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| decision_self | -0.420 | 0.217 | 0.617 | -1.254 | +0.015 | +0.000 | +0.000 | 1.00 | 20.96 | 33.05 | 0.551 | 1.59 | 30.07 | 34.4/100.0/72.3% | 0.00 |
| decision_threshold | -0.420 | 0.217 | 0.617 | -1.254 | +0.015 | +0.000 | +0.000 | 1.00 | 20.96 | 33.05 | 0.551 | 1.59 | 30.07 | 34.4/100.0/72.3% | 0.00 |
| direct | -0.584 | 2.466 | 0.111 | -3.160 | -0.647 | -0.662 | -0.662 | 10.83 | 24.98 | 18.58 | 0.310 | 1.59 | 25.53 | 50.0/100.0/94.1% | 14.61 |
| evening_schedule | 0.263 | 0.151 | 1.167 | -1.055 | -1.984 | -1.998 | -1.998 | 0.73 | 31.67 | 44.04 | 0.734 | 1.59 | 29.73 | 33.7/100.0/33.7% | 0.00 |
| hybrid_fixed | -0.599 | 2.610 | 0.095 | -3.303 | -0.799 | -0.813 | -0.813 | 11.63 | 25.67 | 17.88 | 0.298 | 1.78 | 24.56 | 50.0/100.0/93.9% | 14.62 |
| hybrid_tuned | -0.605 | 2.615 | 0.086 | -3.306 | -0.801 | -0.816 | -0.816 | 11.66 | 25.51 | 17.52 | 0.292 | 1.99 | 24.46 | 50.0/100.0/93.9% | 15.57 |
| perfect_foresight | -0.079 | 1.498 | 0.514 | -2.090 | +0.414 | +0.400 | +0.400 | 6.22 | 18.20 | 35.54 | 0.592 | 2.94 | 34.87 | 20.0/100.0/93.9% | 0.00 |
| persistence_mpc | -0.550 | 2.480 | 0.103 | -3.133 | -0.629 | -0.643 | -0.643 | 10.91 | 24.33 | 18.22 | 0.304 | 2.38 | 25.37 | 50.0/100.0/93.9% | 13.66 |
| tcn | -0.570 | 1.854 | 0.242 | -2.666 | -0.676 | -0.691 | -0.691 | 8.27 | 25.67 | 21.21 | 0.354 | 0.96 | 25.61 | 50.0/100.0/84.9% | 31.93 |

| Price input | First-interval MAE AUD/kWh | 144-point trajectory MAE AUD/kWh | Forecasts |
| --- | ---: | ---: | ---: |
| persistence_mpc | 0.00638 | 0.04169 | 288 |
| direct | 0.00731 | 0.01378 | 288 |
| hybrid_fixed | 0.00638 | 0.01377 | 288 |
| hybrid_tuned | 0.00638 | 0.01376 | 288 |
| tcn | 0.02274 | 0.01868 | 288 |

Lowest 144-point trajectory MAE: **hybrid_tuned**. Highest adjusted profit among the five MPC price inputs: **persistence_mpc**. These rankings are descriptive on the selected development day.

| Policy | Ordinary-interval net AUD | Original >$1.10 interval net AUD | Forecast fallbacks |
| --- | ---: | ---: | ---: |
| decision_self | -1.254 | +0.000 | 0 |
| decision_threshold | -1.254 | +0.000 | 0 |
| direct | -3.160 | +0.000 | 0 |
| evening_schedule | -1.055 | +0.000 | 0 |
| hybrid_fixed | -3.303 | +0.000 | 0 |
| hybrid_tuned | -3.306 | +0.000 | 0 |
| perfect_foresight | -2.090 | +0.000 | 0 |
| persistence_mpc | -3.133 | +0.000 | 0 |
| tcn | -2.666 | +0.000 | 0 |

Perfect-foresight HiGHS status: `kOptimal`; relative gap 0; objective bound $0.4143; replay agrees: True; proven optimum: True; total solve/replay runtime 0.68 s.

### 2025-11-26

Original wholesale: 86 negative and 4 >$1.10/kWh intervals; daily maximum $20.300/kWh. Forecast inference took 40.27 s for 288 decisions.

| Policy | Export AUD | Import AUD | Wear AUD | Net AUD | Adjusted AUD | vs self AUD | vs threshold AUD | Import kWh | Export kWh | Throughput kWh | Cycles | Curtail kWh | Solar onsite kWh | SOC min/max/final | Runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| decision_self | 0.003 | 1.141 | 0.692 | -1.830 | -0.920 | +0.000 | -34.527 | 1.27 | 17.92 | 34.23 | 0.571 | 0.78 | 45.95 | 35.4/100.0/66.0% | 0.00 |
| decision_threshold | 33.685 | 0.265 | 0.723 | +32.696 | +33.607 | +34.527 | +0.000 | 1.23 | 18.24 | 35.55 | 0.592 | 0.36 | 46.06 | 35.4/100.0/66.0% | 0.00 |
| direct | 32.406 | 1.929 | 0.410 | +30.067 | +31.712 | +32.632 | -1.895 | 9.57 | 22.45 | 26.40 | 0.440 | 1.10 | 41.03 | 45.0/100.0/78.9% | 26.28 |
| evening_schedule | 0.210 | 1.081 | 1.201 | -2.073 | -3.198 | -2.278 | -36.805 | 0.90 | 27.73 | 44.41 | 0.740 | 0.78 | 40.95 | 30.3/100.0/30.3% | 0.00 |
| hybrid_fixed | 32.907 | 2.217 | 0.456 | +30.233 | +31.804 | +32.724 | -1.803 | 10.53 | 23.67 | 27.92 | 0.465 | 1.15 | 40.36 | 44.4/99.3/77.6% | 26.49 |
| hybrid_tuned | 32.927 | 2.064 | 0.457 | +30.406 | +31.971 | +32.890 | -1.636 | 9.76 | 22.99 | 27.96 | 0.466 | 1.08 | 41.13 | 44.4/99.3/77.5% | 26.33 |
| perfect_foresight | 36.578 | 0.541 | 0.907 | +35.130 | +36.458 | +37.378 | +2.852 | 4.58 | 19.24 | 45.59 | 0.760 | 0.00 | 51.43 | 20.0/100.0/73.3% | 0.00 |
| persistence_mpc | 33.312 | 2.707 | 0.385 | +30.219 | +31.883 | +32.803 | -1.723 | 13.53 | 26.51 | 25.47 | 0.425 | 0.95 | 37.26 | 44.4/94.3/79.2% | 29.19 |
| tcn | 32.740 | 1.961 | 0.492 | +30.287 | +31.195 | +32.115 | -2.412 | 8.10 | 25.04 | 25.76 | 0.429 | 0.95 | 38.80 | 41.3/88.4/65.9% | 29.83 |

| Price input | First-interval MAE AUD/kWh | 144-point trajectory MAE AUD/kWh | Forecasts |
| --- | ---: | ---: | ---: |
| persistence_mpc | 0.19125 | 0.68645 | 288 |
| direct | 0.32713 | 0.38255 | 288 |
| hybrid_fixed | 0.19125 | 0.38147 | 288 |
| hybrid_tuned | 0.19125 | 0.38226 | 288 |
| tcn | 0.35561 | 0.38694 | 288 |

Lowest 144-point trajectory MAE: **hybrid_fixed**. Highest adjusted profit among the five MPC price inputs: **hybrid_tuned**. These rankings are descriptive on the selected development day.

| Policy | Ordinary-interval net AUD | Original >$1.10 interval net AUD | Forecast fallbacks |
| --- | ---: | ---: | ---: |
| decision_self | -1.929 | +0.099 | 0 |
| decision_threshold | -1.114 | +33.810 | 0 |
| direct | -2.925 | +32.992 | 0 |
| evening_schedule | -2.172 | +0.099 | 0 |
| hybrid_fixed | -2.759 | +32.992 | 0 |
| hybrid_tuned | -2.587 | +32.992 | 0 |
| perfect_foresight | +1.320 | +33.810 | 0 |
| persistence_mpc | -2.773 | +32.992 | 0 |
| tcn | -1.839 | +32.125 | 0 |

Perfect-foresight HiGHS status: `kOptimal`; relative gap 0; objective bound $36.4585; replay agrees: True; proven optimum: True; total solve/replay runtime 0.14 s.

## Capped wholesale scenario

### 2025-07-04

Original wholesale: 3 negative and 0 >$1.10/kWh intervals; daily maximum $0.300/kWh. Forecast inference took 42.50 s for 288 decisions.

| Policy | Export AUD | Import AUD | Wear AUD | Net AUD | Adjusted AUD | vs self AUD | vs threshold AUD | Import kWh | Export kWh | Throughput kWh | Cycles | Curtail kWh | Solar onsite kWh | SOC min/max/final | Runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| decision_self | 0.209 | 0.501 | 0.749 | -1.040 | -0.512 | +0.000 | +0.000 | 1.64 | 1.61 | 34.48 | 0.575 | 0.00 | 25.56 | 28.0/89.8/59.3% | 0.00 |
| decision_threshold | 0.209 | 0.501 | 0.749 | -1.040 | -0.512 | +0.000 | +0.000 | 1.64 | 1.61 | 34.48 | 0.575 | 0.00 | 25.56 | 28.0/89.8/59.3% | 0.00 |
| direct | 0.280 | 0.488 | 0.767 | -0.975 | -0.523 | -0.010 | -0.010 | 1.61 | 1.96 | 34.83 | 0.580 | 0.00 | 25.55 | 28.0/89.7/57.9% | 33.41 |
| evening_schedule | 2.471 | 0.420 | 1.279 | +0.772 | -0.824 | -0.311 | -0.311 | 1.43 | 12.02 | 45.10 | 0.752 | 0.00 | 25.56 | 22.0/89.8/22.0% | 0.00 |
| hybrid_fixed | 0.337 | 0.692 | 0.783 | -1.137 | -0.548 | -0.035 | -0.035 | 2.67 | 2.22 | 36.26 | 0.604 | 0.00 | 25.58 | 28.0/93.2/60.3% | 32.97 |
| hybrid_tuned | 0.280 | 0.651 | 0.767 | -1.138 | -0.526 | -0.014 | -0.014 | 2.46 | 1.93 | 35.71 | 0.595 | 0.00 | 25.58 | 28.0/92.5/60.7% | 33.34 |
| perfect_foresight | 0.521 | 0.215 | 0.846 | -0.540 | -0.176 | +0.337 | +0.337 | 1.26 | 1.93 | 37.67 | 0.628 | 0.00 | 26.30 | 23.8/89.5/56.4% | 0.00 |
| persistence_mpc | 0.368 | 0.655 | 0.766 | -1.053 | -1.470 | -0.958 | -0.958 | 2.45 | 7.62 | 29.97 | 0.500 | 0.00 | 19.78 | 28.0/73.2/42.7% | 32.94 |
| tcn | 0.996 | 0.507 | 0.933 | -0.444 | -0.704 | -0.192 | -0.192 | 1.63 | 5.57 | 37.88 | 0.631 | 0.00 | 25.15 | 28.6/89.5/45.4% | 32.35 |

| Price input | First-interval MAE AUD/kWh | 144-point trajectory MAE AUD/kWh | Forecasts |
| --- | ---: | ---: | ---: |
| persistence_mpc | 0.01981 | 0.08892 | 288 |
| direct | 0.01864 | 0.03109 | 288 |
| hybrid_fixed | 0.01981 | 0.03112 | 288 |
| hybrid_tuned | 0.01981 | 0.03115 | 288 |
| tcn | 0.02990 | 0.03271 | 288 |

Lowest 144-point trajectory MAE: **direct**. Highest adjusted profit among the five MPC price inputs: **direct**. These rankings are descriptive on the selected development day.

| Policy | Ordinary-interval net AUD | Original >$1.10 interval net AUD | Forecast fallbacks |
| --- | ---: | ---: | ---: |
| decision_self | -1.040 | +0.000 | 0 |
| decision_threshold | -1.040 | +0.000 | 0 |
| direct | -0.975 | +0.000 | 0 |
| evening_schedule | +0.772 | +0.000 | 0 |
| hybrid_fixed | -1.137 | +0.000 | 0 |
| hybrid_tuned | -1.138 | +0.000 | 0 |
| perfect_foresight | -0.540 | +0.000 | 0 |
| persistence_mpc | -1.053 | +0.000 | 0 |
| tcn | -0.444 | +0.000 | 0 |

Perfect-foresight HiGHS status: `kOptimal`; relative gap 0; objective bound $-0.1757; replay agrees: True; proven optimum: True; total solve/replay runtime 0.20 s.

### 2025-09-20

Original wholesale: 118 negative and 0 >$1.10/kWh intervals; daily maximum $0.093/kWh. Forecast inference took 43.75 s for 288 decisions.

| Policy | Export AUD | Import AUD | Wear AUD | Net AUD | Adjusted AUD | vs self AUD | vs threshold AUD | Import kWh | Export kWh | Throughput kWh | Cycles | Curtail kWh | Solar onsite kWh | SOC min/max/final | Runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| decision_self | -0.420 | 0.217 | 0.617 | -1.254 | +0.015 | +0.000 | +0.000 | 1.00 | 20.96 | 33.05 | 0.551 | 1.59 | 30.07 | 34.4/100.0/72.3% | 0.00 |
| decision_threshold | -0.420 | 0.217 | 0.617 | -1.254 | +0.015 | +0.000 | +0.000 | 1.00 | 20.96 | 33.05 | 0.551 | 1.59 | 30.07 | 34.4/100.0/72.3% | 0.00 |
| direct | -0.584 | 2.466 | 0.111 | -3.160 | -0.647 | -0.662 | -0.662 | 10.83 | 24.98 | 18.58 | 0.310 | 1.59 | 25.53 | 50.0/100.0/94.1% | 22.78 |
| evening_schedule | 0.263 | 0.151 | 1.167 | -1.055 | -1.984 | -1.998 | -1.998 | 0.73 | 31.67 | 44.04 | 0.734 | 1.59 | 29.73 | 33.7/100.0/33.7% | 0.00 |
| hybrid_fixed | -0.599 | 2.610 | 0.095 | -3.303 | -0.799 | -0.813 | -0.813 | 11.63 | 25.67 | 17.88 | 0.298 | 1.78 | 24.56 | 50.0/100.0/93.9% | 22.75 |
| hybrid_tuned | -0.605 | 2.615 | 0.086 | -3.306 | -0.801 | -0.816 | -0.816 | 11.66 | 25.51 | 17.52 | 0.292 | 1.99 | 24.46 | 50.0/100.0/93.9% | 22.68 |
| perfect_foresight | -0.079 | 1.498 | 0.514 | -2.090 | +0.414 | +0.400 | +0.400 | 6.22 | 18.20 | 35.54 | 0.592 | 2.94 | 34.87 | 20.0/100.0/93.9% | 0.00 |
| persistence_mpc | -0.550 | 2.480 | 0.103 | -3.133 | -0.629 | -0.643 | -0.643 | 10.91 | 24.33 | 18.22 | 0.304 | 2.38 | 25.37 | 50.0/100.0/93.9% | 21.69 |
| tcn | -0.570 | 1.854 | 0.242 | -2.666 | -0.676 | -0.691 | -0.691 | 8.27 | 25.67 | 21.21 | 0.354 | 0.96 | 25.61 | 50.0/100.0/84.9% | 22.49 |

| Price input | First-interval MAE AUD/kWh | 144-point trajectory MAE AUD/kWh | Forecasts |
| --- | ---: | ---: | ---: |
| persistence_mpc | 0.00638 | 0.04169 | 288 |
| direct | 0.00731 | 0.01378 | 288 |
| hybrid_fixed | 0.00638 | 0.01377 | 288 |
| hybrid_tuned | 0.00638 | 0.01376 | 288 |
| tcn | 0.02274 | 0.01868 | 288 |

Lowest 144-point trajectory MAE: **hybrid_tuned**. Highest adjusted profit among the five MPC price inputs: **persistence_mpc**. These rankings are descriptive on the selected development day.

| Policy | Ordinary-interval net AUD | Original >$1.10 interval net AUD | Forecast fallbacks |
| --- | ---: | ---: | ---: |
| decision_self | -1.254 | +0.000 | 0 |
| decision_threshold | -1.254 | +0.000 | 0 |
| direct | -3.160 | +0.000 | 0 |
| evening_schedule | -1.055 | +0.000 | 0 |
| hybrid_fixed | -3.303 | +0.000 | 0 |
| hybrid_tuned | -3.306 | +0.000 | 0 |
| perfect_foresight | -2.090 | +0.000 | 0 |
| persistence_mpc | -3.133 | +0.000 | 0 |
| tcn | -2.666 | +0.000 | 0 |

Perfect-foresight HiGHS status: `kOptimal`; relative gap 0; objective bound $0.4143; replay agrees: True; proven optimum: True; total solve/replay runtime 1.07 s.

### 2025-11-26

Original wholesale: 86 negative and 4 >$1.10/kWh intervals; daily maximum $20.300/kWh. Forecast inference took 43.94 s for 288 decisions.

| Policy | Export AUD | Import AUD | Wear AUD | Net AUD | Adjusted AUD | vs self AUD | vs threshold AUD | Import kWh | Export kWh | Throughput kWh | Cycles | Curtail kWh | Solar onsite kWh | SOC min/max/final | Runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| decision_self | -0.921 | 0.318 | 0.692 | -1.931 | -1.021 | +0.000 | -2.628 | 1.27 | 17.92 | 34.23 | 0.571 | 0.78 | 45.95 | 35.4/100.0/66.0% | 0.00 |
| decision_threshold | 1.685 | 0.265 | 0.723 | +0.696 | +1.607 | +2.628 | +0.000 | 1.23 | 18.24 | 35.55 | 0.592 | 0.36 | 46.06 | 35.4/100.0/66.0% | 0.00 |
| direct | 1.596 | 1.863 | 0.418 | -0.685 | +0.960 | +1.980 | -0.647 | 9.24 | 22.33 | 26.74 | 0.446 | 0.87 | 41.43 | 45.0/100.0/78.9% | 19.34 |
| evening_schedule | -0.714 | 0.259 | 1.201 | -2.174 | -3.299 | -2.278 | -4.906 | 0.90 | 27.73 | 44.41 | 0.740 | 0.78 | 40.95 | 30.3/100.0/30.3% | 0.00 |
| hybrid_fixed | 2.006 | 2.054 | 0.521 | -0.569 | +0.782 | +1.803 | -0.825 | 9.71 | 24.29 | 29.43 | 0.491 | 0.79 | 41.35 | 44.4/100.0/73.7% | 25.20 |
| hybrid_tuned | 1.788 | 2.056 | 0.521 | -0.788 | +0.563 | +1.584 | -1.044 | 9.72 | 24.19 | 29.43 | 0.491 | 0.90 | 41.34 | 44.4/100.0/73.7% | 24.52 |
| perfect_foresight | 4.578 | 0.541 | 0.907 | +3.130 | +4.459 | +5.479 | +2.852 | 4.58 | 19.24 | 45.59 | 0.760 | 0.00 | 51.43 | 20.0/100.0/73.3% | 0.00 |
| persistence_mpc | 2.088 | 2.707 | 0.385 | -1.005 | +0.659 | +1.680 | -0.947 | 13.53 | 26.51 | 25.47 | 0.425 | 0.95 | 37.26 | 44.4/94.3/79.2% | 26.80 |
| tcn | 1.815 | 1.407 | 0.491 | -0.083 | +1.281 | +2.302 | -0.325 | 6.79 | 21.48 | 28.28 | 0.471 | 0.66 | 42.50 | 39.2/97.0/73.9% | 29.23 |

| Price input | First-interval MAE AUD/kWh | 144-point trajectory MAE AUD/kWh | Forecasts |
| --- | ---: | ---: | ---: |
| persistence_mpc | 0.05791 | 0.15867 | 288 |
| direct | 0.05620 | 0.09440 | 288 |
| hybrid_fixed | 0.05791 | 0.09440 | 288 |
| hybrid_tuned | 0.05791 | 0.09442 | 288 |
| tcn | 0.08767 | 0.10031 | 288 |

Lowest 144-point trajectory MAE: **direct**. Highest adjusted profit among the five MPC price inputs: **tcn**. These rankings are descriptive on the selected development day.

| Policy | Ordinary-interval net AUD | Original >$1.10 interval net AUD | Forecast fallbacks |
| --- | ---: | ---: | ---: |
| decision_self | -1.929 | -0.002 | 0 |
| decision_threshold | -1.114 | +1.810 | 0 |
| direct | -2.454 | +1.768 | 0 |
| evening_schedule | -2.172 | -0.002 | 0 |
| hybrid_fixed | -2.337 | +1.768 | 0 |
| hybrid_tuned | -2.556 | +1.768 | 0 |
| perfect_foresight | +1.320 | +1.810 | 0 |
| persistence_mpc | -2.773 | +1.768 | 0 |
| tcn | -1.763 | +1.679 | 0 |

Perfect-foresight HiGHS status: `kOptimal`; relative gap 3.98e-16; objective bound $4.4585; replay agrees: True; proven optimum: True; total solve/replay runtime 0.24 s.

## Capped-price interpretation

The capped experiment is a **counterfactual replay**: all earlier price observations used by feature engineering are capped at $1.10/kWh, the frozen models infer again, policies replan, and actual settlement tariffs are recalculated. It is not merely settlement-only repricing. Solar, modeled demand and battery physics stay fixed. No model was retrained on the capped market. Forecast outputs were not clipped to the hypothetical cap; a frozen model could still anticipate an impossible price. The cap is an illustrative stress test, not a realistic retailer contract.

| Day | Policy | Observed adjusted AUD | Capped adjusted AUD | Change AUD |
| --- | --- | ---: | ---: | ---: |
| 2025-07-04 | decision_self | -0.512 | -0.512 | +0.000 |
| 2025-07-04 | decision_threshold | -0.512 | -0.512 | +0.000 |
| 2025-07-04 | persistence_mpc | -1.470 | -1.470 | +0.000 |
| 2025-07-04 | direct | -0.523 | -0.523 | +0.000 |
| 2025-07-04 | hybrid_fixed | -0.548 | -0.548 | +0.000 |
| 2025-07-04 | hybrid_tuned | -0.526 | -0.526 | +0.000 |
| 2025-07-04 | tcn | -0.704 | -0.704 | +0.000 |
| 2025-09-20 | decision_self | +0.015 | +0.015 | +0.000 |
| 2025-09-20 | decision_threshold | +0.015 | +0.015 | +0.000 |
| 2025-09-20 | persistence_mpc | -0.629 | -0.629 | +0.000 |
| 2025-09-20 | direct | -0.647 | -0.647 | +0.000 |
| 2025-09-20 | hybrid_fixed | -0.799 | -0.799 | +0.000 |
| 2025-09-20 | hybrid_tuned | -0.801 | -0.801 | +0.000 |
| 2025-09-20 | tcn | -0.676 | -0.676 | +0.000 |
| 2025-11-26 | decision_self | -0.920 | -1.021 | -0.101 |
| 2025-11-26 | decision_threshold | +33.607 | +1.607 | -32.000 |
| 2025-11-26 | persistence_mpc | +31.883 | +0.659 | -31.224 |
| 2025-11-26 | direct | +31.712 | +0.960 | -30.752 |
| 2025-11-26 | hybrid_fixed | +31.804 | +0.782 | -31.022 |
| 2025-11-26 | hybrid_tuned | +31.971 | +0.563 | -31.408 |
| 2025-11-26 | tcn | +31.195 | +1.281 | -29.914 |

## Limitations

These three days were selected from known development-period market regimes and are too few for a reliable expected-return claim. July–November forecasting results have already been inspected. Their historical AEMO records may be revised, and the assumed immediate availability of the previous completed five-minute price remains optimistic. Solar is an irradiance-derived proxy and demand is modeled, not the user's meter data. The household tariff, wear cost, reserve, capacity and terminal value are illustrative. The finite 12-hour planner continues beyond each one-day evaluation boundary, whereas the daily terminal adjustment occurs at midnight. Perfect foresight has future data and continuous actions, so it is an offline reference rather than a deployable policy. No reactive spike mechanism, hardware control, retraining or held-out test evaluation occurred.

Full machine-readable results and traces: `data/derived/forecast_mpc_v1/results.json`. Six Matplotlib comparison plots: `plots/forecasting/forecast_mpc_v1/`.
