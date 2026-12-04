# Continuous financial development backtest

[Fixed design](CONTINUOUS_FINANCIAL_EXPERIMENT_SPEC.md). Four calendar-selected, season-spaced **14-day continuous** episodes, each with 4,032 five-minute decisions and its own identical 15 kWh starting battery energy. The two tuning episodes are February and May; August and November are reused development evaluation. No daily SOC reset occurs. All forecasts are frozen and decision-time safe. Solar and household demand are modeled from retrospective ERA5, the retail tariff and equipment are hypothetical, and these dollars are not actual household bills.

## Accounting verification and primary objective

The previous code and 180 saved solar/combined financial policy checkpoints were rechecked (maximum accounting discrepancy 8.9e-16 AUD): `cash = export receipts − import expenditure`; `net = cash − modeled discharge wear`; `adjusted = net + 0.95 × 0.20 AUD/kWh × (final stored kWh − initial stored kWh)`. The 0.95 is discharge efficiency. The unchanged MPC uses `0.95 × 0.15 AUD/kWh × planned ending stored kWh` inside its predicted objective; the common initial-energy constant does not change its chosen action. The earlier combined-report equation omitted 0.95 in prose, now corrected; no numeric result or controller changed. This report treats cash, net return and incremental household savings as primary; adjusted reward is secondary. A negative absolute bill can still represent savings relative to the same-household control.

The 96-decision feasibility benchmark measured 112 ms per provisional MPC decision and projected about 3.1 hours for all 24 MPC policy-episode runs if serial. Four independently checkpointed episode workers were used; the offline MILP also overlapped some computation. Observed per-policy wall and decision times below are feasibility measurements under shared CPU load, not a controlled speed ranking of forecast variants.

## Natural 14-day operation

Receipts, import expense, net cash and wear are **simulated**. A positive delta means the policy improved cash/net relative to the named matched battery controller. The no-battery row changes the equipment and is a separate ownership reference. Every battery policy starts at 15 kWh; all policies use the exact same realised five-minute inputs in each episode.

### FEB — 2025-02-01 through day 14 (tuning)

Modeled solar 694.4 kWh; modeled household demand 395.6 kWh; 180 negative-spot intervals; maximum spot 17.500 AUD/kWh.

| Policy | Export receipts AUD | Import expense AUD | Cash AUD | Net after wear AUD | Cash Δ self | Net Δ self | Cash Δ threshold | Net Δ threshold | Adjusted AUD | End kWh / SOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | 28.949 | 54.683 | -25.734 | -25.734 | -42.311 | -33.878 | -58.774 | -49.541 | -25.734 | — |
| Self-consumption | 21.600 | 5.023 | 16.577 | 8.144 | 0.000 | 0.000 | -16.463 | -15.662 | 9.350 | 21.346 / 71.2% |
| Threshold | 37.576 | 4.535 | 33.040 | 23.807 | 16.463 | 15.662 | 0.000 | 0.000 | 25.012 | 21.346 / 71.2% |
| Provisional MPC | 52.718 | 8.385 | 44.333 | 33.330 | 27.756 | 25.186 | 11.293 | 9.524 | 34.536 | 21.346 / 71.2% |
| Clear-sky solar MPC | 46.183 | 6.289 | 39.894 | 28.065 | 23.317 | 19.921 | 6.853 | 4.259 | 28.357 | 16.538 / 55.1% |
| Hybrid solar MPC | 45.889 | 5.939 | 39.949 | 28.117 | 23.372 | 19.972 | 6.909 | 4.310 | 28.673 | 17.930 / 59.8% |
| Demand XGBoost MPC | 53.264 | 8.455 | 44.809 | 33.542 | 28.232 | 25.398 | 11.769 | 9.736 | 34.763 | 21.425 / 71.4% |
| Calendar demand MPC | 56.525 | 10.179 | 46.347 | 35.224 | 29.770 | 27.080 | 13.306 | 11.418 | 36.751 | 23.036 / 76.8% |
| Combined MPC | 53.520 | 5.687 | 47.833 | 35.583 | 31.256 | 27.438 | 14.793 | 11.776 | 36.132 | 17.893 / 59.6% |

| Policy | Imports kWh | Charging-caused imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear AUD | Min SOC | Mean decision ms | Episode wall s | Ordinary cash/net AUD | Spike cash/net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | 168.648 | 0.000 | 437.482 | 29.975 | 0.000 | 0.000 | — | 0.000 | 0.228 | -26.128/-26.128 | 0.394/0.394 |
| Self-consumption | 15.929 | 2.925 | 266.279 | 23.558 | 362.216 | 8.433 | 0.297 | 0.000 | 0.447 | 12.992/4.574 | 3.585/3.570 |
| Threshold | 16.257 | 3.537 | 268.400 | 20.033 | 395.986 | 9.234 | 0.297 | 0.000 | 0.270 | 17.278/8.123 | 15.762/15.683 |
| Provisional MPC | 27.692 | 5.570 | 285.190 | 10.857 | 470.562 | 11.003 | 0.200 | 123.781 | 499.705 | 26.036/15.130 | 18.297/18.200 |
| Clear-sky solar MPC | 20.545 | 4.359 | 285.746 | 6.430 | 500.323 | 11.829 | 0.200 | 147.063 | 593.872 | 27.753/16.003 | 12.141/12.062 |
| Hybrid solar MPC | 19.537 | 4.458 | 283.441 | 6.254 | 501.960 | 11.833 | 0.200 | 152.233 | 614.448 | 27.808/16.054 | 12.141/12.062 |
| Demand XGBoost MPC | 27.475 | 5.346 | 284.226 | 10.950 | 481.773 | 11.267 | 0.200 | 113.630 | 458.695 | 26.538/15.368 | 18.271/18.175 |
| Calendar demand MPC | 36.649 | 13.062 | 292.114 | 10.851 | 477.398 | 11.123 | 0.200 | 82.241 | 332.072 | 24.429/13.403 | 21.918/21.821 |
| Combined MPC | 18.434 | 5.018 | 282.110 | 5.619 | 519.532 | 12.250 | 0.200 | 124.902 | 504.113 | 29.562/17.408 | 18.271/18.175 |

The original wholesale spot exceeded $1.10/kWh in 6 of 4,032 intervals. The spike split uses the original spot even in the hypothetical tariff; terminal inventory value is never assigned to an interval.

### MAY — 2025-05-01 through day 14 (tuning)

Modeled solar 347.0 kWh; modeled household demand 311.2 kWh; 393 negative-spot intervals; maximum spot 17.480 AUD/kWh.

| Policy | Export receipts AUD | Import expense AUD | Cash AUD | Net after wear AUD | Cash Δ self | Net Δ self | Cash Δ threshold | Net Δ threshold | Adjusted AUD | End kWh / SOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | 2.052 | 71.636 | -69.584 | -69.584 | -65.001 | -54.713 | -115.463 | -104.876 | -69.584 | — |
| Self-consumption | 2.274 | 6.857 | -4.583 | -14.871 | 0.000 | 0.000 | -50.461 | -50.163 | -14.787 | 15.439 / 51.5% |
| Threshold | 53.166 | 7.288 | 45.878 | 35.292 | 50.461 | 50.163 | 0.000 | 0.000 | 34.180 | 9.151 / 30.5% |
| Provisional MPC | 57.360 | 10.564 | 46.796 | 35.839 | 51.379 | 50.710 | 0.918 | 0.548 | 34.583 | 8.389 / 28.0% |
| Clear-sky solar MPC | 56.966 | 9.152 | 47.814 | 36.829 | 52.397 | 51.700 | 1.935 | 1.537 | 35.543 | 8.232 / 27.4% |
| Hybrid solar MPC | 56.930 | 9.166 | 47.763 | 36.778 | 52.346 | 51.649 | 1.885 | 1.486 | 35.492 | 8.232 / 27.4% |
| Demand XGBoost MPC | 57.525 | 9.936 | 47.588 | 36.497 | 52.171 | 51.368 | 1.710 | 1.205 | 35.261 | 8.493 / 28.3% |
| Calendar demand MPC | 58.000 | 10.456 | 47.544 | 36.541 | 52.127 | 51.412 | 1.666 | 1.249 | 35.203 | 7.958 / 26.5% |
| Combined MPC | 57.742 | 9.241 | 48.501 | 37.456 | 53.084 | 52.327 | 2.623 | 2.164 | 36.190 | 8.336 / 27.8% |

| Policy | Imports kWh | Charging-caused imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear AUD | Min SOC | Mean decision ms | Episode wall s | Ordinary cash/net AUD | Spike cash/net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | 205.961 | 0.000 | 241.713 | 0.000 | 0.000 | 0.000 | — | 0.000 | 0.261 | -58.918/-58.918 | -10.666/-10.666 |
| Self-consumption | 22.435 | 8.255 | 35.495 | 0.000 | 434.210 | 10.288 | 0.200 | 0.000 | 0.451 | -4.302/-14.547 | -0.281/-0.324 |
| Threshold | 27.377 | 8.255 | 46.412 | 0.000 | 440.184 | 10.587 | 0.200 | 0.001 | 0.361 | -0.984/-11.337 | 46.863/46.629 |
| Provisional MPC | 39.985 | 10.419 | 59.023 | 0.000 | 454.980 | 10.957 | 0.200 | 144.260 | 582.320 | -0.067/-10.789 | 46.863/46.629 |
| Clear-sky solar MPC | 33.809 | 6.539 | 52.950 | 0.000 | 456.010 | 10.985 | 0.200 | 158.113 | 638.197 | 0.951/-9.800 | 46.863/46.629 |
| Hybrid solar MPC | 33.848 | 6.539 | 52.990 | 0.000 | 456.010 | 10.985 | 0.200 | 157.643 | 636.232 | 0.901/-9.850 | 46.863/46.629 |
| Demand XGBoost MPC | 37.901 | 10.094 | 56.538 | 0.000 | 460.753 | 11.091 | 0.200 | 115.092 | 464.578 | 0.683/-10.174 | 46.905/46.671 |
| Calendar demand MPC | 39.810 | 9.384 | 59.201 | 0.000 | 456.492 | 11.003 | 0.200 | 126.983 | 512.472 | 0.606/-10.163 | 46.939/46.704 |
| Combined MPC | 34.271 | 5.622 | 53.172 | 0.000 | 458.665 | 11.045 | 0.200 | 86.199 | 348.018 | 1.596/-9.215 | 46.905/46.671 |

The original wholesale spot exceeded $1.10/kWh in 13 of 4,032 intervals. The spike split uses the original spot even in the hypothetical tariff; terminal inventory value is never assigned to an interval.

### AUG — 2025-08-01 through day 14 (reused_evaluation)

Modeled solar 284.5 kWh; modeled household demand 307.9 kWh; 236 negative-spot intervals; maximum spot 0.500 AUD/kWh.

| Policy | Export receipts AUD | Import expense AUD | Cash AUD | Net after wear AUD | Cash Δ self | Net Δ self | Cash Δ threshold | Net Δ threshold | Adjusted AUD | End kWh / SOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | 4.879 | 67.354 | -62.475 | -62.475 | -44.744 | -36.904 | -45.284 | -37.446 | -62.475 | — |
| Self-consumption | 2.132 | 19.862 | -17.730 | -25.570 | 0.000 | 0.000 | -0.540 | -0.542 | -25.727 | 14.174 / 47.2% |
| Threshold | 4.769 | 21.959 | -17.190 | -25.029 | 0.540 | 0.542 | 0.000 | 0.000 | -25.186 | 14.174 / 47.2% |
| Provisional MPC | 10.679 | 24.915 | -14.237 | -23.259 | 3.494 | 2.311 | 2.954 | 1.769 | -24.969 | 6.000 / 20.0% |
| Clear-sky solar MPC | 11.267 | 24.930 | -13.663 | -22.967 | 4.067 | 2.604 | 3.527 | 2.062 | -24.677 | 6.000 / 20.0% |
| Hybrid solar MPC | 11.218 | 24.970 | -13.751 | -22.903 | 3.979 | 2.667 | 3.439 | 2.126 | -24.613 | 6.000 / 20.0% |
| Demand XGBoost MPC | 11.600 | 25.020 | -13.420 | -22.731 | 4.310 | 2.839 | 3.770 | 2.297 | -24.417 | 6.126 / 20.4% |
| Calendar demand MPC | 11.572 | 25.451 | -13.879 | -22.998 | 3.851 | 2.573 | 3.311 | 2.031 | -24.684 | 6.125 / 20.4% |
| Combined MPC | 12.405 | 24.601 | -12.196 | -21.999 | 5.534 | 3.571 | 4.994 | 3.030 | -23.664 | 6.235 / 20.8% |

| Policy | Imports kWh | Charging-caused imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear AUD | Min SOC | Mean decision ms | Episode wall s | Ordinary cash/net AUD | Spike cash/net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | 212.776 | 0.000 | 189.370 | 0.000 | 0.000 | 0.000 | — | 0.000 | 0.264 | -62.475/-62.475 | 0.000/0.000 |
| Self-consumption | 73.135 | 7.070 | 33.659 | 0.000 | 329.665 | 7.840 | 0.200 | 0.000 | 0.452 | -17.730/-25.570 | 0.000/0.000 |
| Threshold | 80.938 | 7.070 | 41.465 | 0.000 | 329.599 | 7.838 | 0.200 | 0.000 | 0.350 | -17.190/-25.029 | 0.000/0.000 |
| Provisional MPC | 93.361 | 17.031 | 59.933 | 0.000 | 370.928 | 9.023 | 0.200 | 142.310 | 574.403 | -14.237/-23.259 | 0.000/0.000 |
| Clear-sky solar MPC | 94.026 | 18.857 | 59.991 | 0.000 | 382.772 | 9.304 | 0.200 | 151.271 | 610.622 | -13.663/-22.967 | 0.000/0.000 |
| Hybrid solar MPC | 93.363 | 15.827 | 59.657 | 0.000 | 376.354 | 9.151 | 0.200 | 152.347 | 614.893 | -13.751/-22.903 | 0.000/0.000 |
| Demand XGBoost MPC | 94.877 | 20.835 | 60.694 | 0.000 | 383.225 | 9.311 | 0.200 | 119.319 | 481.550 | -13.420/-22.731 | 0.000/0.000 |
| Calendar demand MPC | 96.259 | 18.393 | 62.492 | 0.000 | 375.096 | 9.118 | 0.200 | 115.699 | 466.946 | -13.879/-22.998 | 0.000/0.000 |
| Combined MPC | 95.539 | 26.492 | 60.179 | 0.000 | 404.065 | 9.803 | 0.200 | 94.352 | 380.977 | -12.196/-21.999 | 0.000/0.000 |

The original wholesale spot exceeded $1.10/kWh in 0 of 4,032 intervals. The spike split uses the original spot even in the hypothetical tariff; terminal inventory value is never assigned to an interval.

### NOV — 2025-11-01 through day 14 (reused_evaluation)

Modeled solar 849.5 kWh; modeled household demand 352.7 kWh; 1186 negative-spot intervals; maximum spot 0.564 AUD/kWh.

| Policy | Export receipts AUD | Import expense AUD | Cash AUD | Net after wear AUD | Cash Δ self | Net Δ self | Cash Δ threshold | Net Δ threshold | Adjusted AUD | End kWh / SOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | -5.648 | 43.395 | -49.043 | -49.043 | -41.397 | -33.760 | -42.358 | -34.494 | -49.043 | — |
| Self-consumption | -3.900 | 3.746 | -7.646 | -15.283 | 0.000 | 0.000 | -0.961 | -0.734 | -13.627 | 23.717 / 79.1% |
| Threshold | -2.954 | 3.731 | -6.685 | -14.549 | 0.961 | 0.734 | 0.000 | 0.000 | -12.892 | 23.717 / 79.1% |
| Provisional MPC | 0.653 | 3.782 | -3.129 | -11.710 | 4.517 | 3.572 | 3.556 | 2.838 | -10.054 | 23.717 / 79.1% |
| Clear-sky solar MPC | 11.828 | 3.592 | 8.235 | -5.249 | 15.882 | 10.034 | 14.920 | 9.299 | -3.619 | 23.582 / 78.6% |
| Hybrid solar MPC | 12.286 | 3.745 | 8.541 | -4.945 | 16.187 | 10.337 | 15.226 | 9.603 | -3.387 | 23.201 / 77.3% |
| Demand XGBoost MPC | 0.694 | 3.441 | -2.746 | -11.339 | 4.900 | 3.943 | 3.939 | 3.209 | -9.694 | 23.661 / 78.9% |
| Calendar demand MPC | 0.680 | 4.608 | -3.929 | -12.411 | 3.717 | 2.871 | 2.756 | 2.137 | -10.745 | 23.769 / 79.2% |
| Combined MPC | 11.254 | 2.829 | 8.425 | -4.478 | 16.071 | 10.805 | 15.110 | 10.071 | -2.860 | 23.513 / 78.4% |

| Policy | Imports kWh | Charging-caused imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear AUD | Min SOC | Mean decision ms | Episode wall s | Ordinary cash/net AUD | Spike cash/net AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | 152.719 | 0.000 | 547.221 | 102.302 | 0.000 | 0.000 | — | 0.000 | 0.335 | -49.043/-49.043 | 0.000/0.000 |
| Self-consumption | 13.831 | 1.562 | 402.509 | 82.450 | 331.143 | 7.637 | 0.338 | 0.000 | 0.502 | -7.646/-15.283 | 0.000/0.000 |
| Threshold | 13.849 | 1.680 | 403.543 | 80.944 | 340.709 | 7.864 | 0.338 | 0.000 | 0.357 | -6.685/-14.549 | 0.000/0.000 |
| Provisional MPC | 14.721 | 1.567 | 430.111 | 53.697 | 370.966 | 8.581 | 0.281 | 111.338 | 449.457 | -3.129/-11.710 | 0.000/0.000 |
| Clear-sky solar MPC | 14.785 | 3.268 | 437.917 | 35.502 | 577.555 | 13.485 | 0.200 | 139.520 | 563.147 | 8.235/-5.249 | 0.000/0.000 |
| Hybrid solar MPC | 15.263 | 3.228 | 441.126 | 33.168 | 577.232 | 13.486 | 0.200 | 150.683 | 608.181 | 8.541/-4.945 | 0.000/0.000 |
| Demand XGBoost MPC | 13.393 | 1.604 | 430.334 | 52.180 | 371.408 | 8.593 | 0.246 | 104.415 | 421.538 | -2.746/-11.339 | 0.000/0.000 |
| Calendar demand MPC | 18.154 | 3.990 | 433.598 | 53.801 | 366.870 | 8.483 | 0.241 | 74.869 | 302.366 | -3.929/-12.411 | 0.000/0.000 |
| Combined MPC | 11.378 | 1.632 | 435.400 | 35.942 | 552.937 | 12.902 | 0.200 | 125.460 | 506.282 | 8.425/-4.478 | 0.000/0.000 |

The original wholesale spot exceeded $1.10/kWh in 0 of 4,032 intervals. The spike split uses the original spot even in the hypothetical tariff; terminal inventory value is never assigned to an interval.

## Aggregate and paired financial outcomes

These are sums across **separately started** episodes within each chronological group; there is no midnight reset inside an episode. Controller selection uses only the two February/May tuning episodes. August/November remain reused development evaluation, not a fresh test.

| Group | Policy | Cash AUD | Net AUD | Adjusted AUD | Cash Δ self | Net Δ self | Cash Δ threshold | Net Δ threshold | End energy mean kWh |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuning | No battery | -95.318 | -95.318 | -95.318 | -107.313 | -88.592 | -174.237 | -154.416 | — |
| Tuning | Self-consumption | 11.994 | -6.727 | -5.437 | 0.000 | 0.000 | -66.925 | -65.825 | 18.393 |
| Tuning | Threshold | 78.919 | 59.098 | 59.193 | 66.925 | 65.825 | 0.000 | 0.000 | 15.248 |
| Tuning | Provisional MPC | 91.129 | 69.170 | 69.119 | 79.135 | 75.896 | 12.210 | 10.071 | 14.867 |
| Tuning | Clear-sky solar MPC | 87.708 | 64.894 | 63.900 | 75.713 | 71.620 | 8.789 | 5.796 | 12.385 |
| Tuning | Hybrid solar MPC | 87.713 | 64.895 | 64.166 | 75.718 | 71.621 | 8.794 | 5.797 | 13.081 |
| Tuning | Demand XGBoost MPC | 92.397 | 70.039 | 70.024 | 80.403 | 76.766 | 13.478 | 10.941 | 14.959 |
| Tuning | Calendar demand MPC | 93.891 | 71.765 | 71.954 | 81.897 | 78.492 | 14.972 | 12.667 | 15.497 |
| Tuning | Combined MPC | 96.334 | 73.039 | 72.322 | 84.340 | 79.765 | 17.416 | 13.940 | 13.115 |
| Reused evaluation | No battery | -111.518 | -111.518 | -111.518 | -86.141 | -70.665 | -87.642 | -71.940 | — |
| Reused evaluation | Self-consumption | -25.376 | -40.853 | -39.354 | 0.000 | 0.000 | -1.501 | -1.276 | 18.945 |
| Reused evaluation | Threshold | -23.875 | -39.577 | -38.078 | 1.501 | 1.276 | 0.000 | 0.000 | 18.945 |
| Reused evaluation | Provisional MPC | -17.366 | -34.970 | -35.023 | 8.011 | 5.883 | 6.510 | 4.608 | 14.858 |
| Reused evaluation | Clear-sky solar MPC | -5.428 | -28.216 | -28.295 | 19.949 | 12.637 | 18.448 | 11.361 | 14.791 |
| Reused evaluation | Hybrid solar MPC | -5.210 | -27.848 | -28.000 | 20.166 | 13.005 | 18.665 | 11.729 | 14.601 |
| Reused evaluation | Demand XGBoost MPC | -16.166 | -34.071 | -34.111 | 9.210 | 6.782 | 7.709 | 5.507 | 14.893 |
| Reused evaluation | Calendar demand MPC | -17.808 | -35.409 | -35.429 | 7.569 | 5.444 | 6.068 | 4.168 | 14.947 |
| Reused evaluation | Combined MPC | -3.771 | -26.477 | -26.525 | 21.605 | 14.376 | 20.104 | 13.101 | 14.874 |

Tuning cash leader: **Combined MPC** (96.334 AUD). Reused evaluation cash leader: **Combined MPC** (-3.771 AUD). This is a ranking on modeled development paths, not automatic controller promotion.

Tuning net after wear leader: **Combined MPC** (73.039 AUD). Reused evaluation net after wear leader: **Combined MPC** (-26.477 AUD). This is a ranking on modeled development paths, not automatic controller promotion.

### Ordinary versus spike-tagged settlement

The original wholesale spot >$1.10/kWh criterion is fixed from earlier work. This is an additive interval accounting split of cash/net, not an alternative replay or a claim that only a spike caused a particular battery action.

| Group | Policy | Ordinary cash AUD | Ordinary net AUD | Spike cash AUD | Spike net AUD | Ordinary net change vs self AUD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tuning | No battery | -85.046 | -85.046 | -10.272 | -10.272 | -75.073 |
| Tuning | Self-consumption | 8.690 | -9.973 | 3.304 | 3.247 | 0.000 |
| Tuning | Threshold | 16.294 | -3.214 | 62.625 | 62.312 | 6.760 |
| Tuning | Provisional MPC | 25.970 | 4.341 | 65.159 | 64.829 | 14.314 |
| Tuning | Clear-sky solar MPC | 28.704 | 6.203 | 59.004 | 58.691 | 16.176 |
| Tuning | Hybrid solar MPC | 28.709 | 6.204 | 59.004 | 58.691 | 16.177 |
| Tuning | Demand XGBoost MPC | 27.221 | 5.194 | 65.176 | 64.845 | 15.167 |
| Tuning | Calendar demand MPC | 25.034 | 3.239 | 68.857 | 68.526 | 13.213 |
| Tuning | Combined MPC | 31.158 | 8.193 | 65.176 | 64.845 | 18.166 |
| Reused evaluation | No battery | -111.518 | -111.518 | 0.000 | 0.000 | -70.665 |
| Reused evaluation | Self-consumption | -25.376 | -40.853 | 0.000 | 0.000 | 0.000 |
| Reused evaluation | Threshold | -23.875 | -39.577 | 0.000 | 0.000 | 1.276 |
| Reused evaluation | Provisional MPC | -17.366 | -34.970 | 0.000 | 0.000 | 5.883 |
| Reused evaluation | Clear-sky solar MPC | -5.428 | -28.216 | 0.000 | 0.000 | 12.637 |
| Reused evaluation | Hybrid solar MPC | -5.210 | -27.848 | 0.000 | 0.000 | 13.005 |
| Reused evaluation | Demand XGBoost MPC | -16.166 | -34.071 | 0.000 | 0.000 | 6.782 |
| Reused evaluation | Calendar demand MPC | -17.808 | -35.409 | 0.000 | 0.000 | 5.444 |
| Reused evaluation | Combined MPC | -3.771 | -26.477 | 0.000 | 0.000 | 14.376 |

Tuning ordinary-interval net leader: **Combined MPC** (8.193 AUD). This split is diagnostic because battery actions before spike intervals can still be influenced by forecasted ordinary prices and accumulated state; it is not a freshly optimized no-spike scenario.

[Daily financial CSV](derived/continuous_financial_v1/daily_financial.csv) covers all policies; compressed battery-policy traces show cumulative cash/net, SOC, actions and flows without daily reset. Paired differences by day are plotted separately; do not annualise these selected weeks.

## Mechanism diagnostics

Grid charging below counts incremental grid draw caused by charging when modeled solar is ≤0.01 kW. Expensive import means realised illustrative buy price ≥$0.30/kWh. Avoidance is relative to the **no-battery** physical reference, so it combines battery ownership and dispatch; it is not a controller-only savings estimate. Negative-price figures use original realised wholesale spot <0. Battery energy has no identifiable provenance in this one-bus model, so subsequent discharge cannot be uniquely labelled as resale versus import avoidance.

| Episode | Policy | High-price imports kWh | Avoided vs no battery kWh | Negative-price imports kWh | Negative-price exports kWh | Near-zero-solar grid charge kWh |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| feb | Self-consumption | 4.826 | 58.814 | 0.411 | 20.801 | 0.000 |
| feb | Threshold | 4.559 | 59.082 | 0.769 | 20.531 | 0.000 |
| feb | Provisional MPC | 9.569 | 54.071 | 1.709 | 19.000 | 0.000 |
| feb | Clear-sky solar MPC | 6.780 | 56.861 | 1.560 | 19.224 | 0.000 |
| feb | Hybrid solar MPC | 5.772 | 57.868 | 1.668 | 19.006 | 0.000 |
| feb | Demand XGBoost MPC | 10.606 | 53.035 | 1.443 | 20.781 | 0.000 |
| feb | Calendar demand MPC | 11.820 | 51.821 | 1.872 | 21.294 | 0.000 |
| feb | Combined MPC | 6.247 | 57.394 | 1.584 | 19.016 | 0.000 |
| may | Self-consumption | 5.024 | 80.587 | 2.188 | 8.091 | 0.000 |
| may | Threshold | 6.845 | 78.766 | 2.188 | 8.091 | 0.000 |
| may | Provisional MPC | 10.498 | 75.113 | 3.604 | 6.636 | 0.000 |
| may | Clear-sky solar MPC | 9.457 | 76.154 | 2.578 | 5.453 | 0.000 |
| may | Hybrid solar MPC | 9.496 | 76.115 | 2.578 | 5.453 | 0.000 |
| may | Demand XGBoost MPC | 9.435 | 76.176 | 3.487 | 6.332 | 0.000 |
| may | Calendar demand MPC | 9.488 | 76.123 | 3.083 | 6.032 | 0.000 |
| may | Combined MPC | 9.621 | 75.990 | 2.532 | 4.396 | 0.000 |
| aug | Self-consumption | 16.832 | 92.562 | 2.209 | 2.465 | 0.000 |
| aug | Threshold | 18.068 | 91.326 | 2.209 | 2.465 | 0.000 |
| aug | Provisional MPC | 19.978 | 89.416 | 4.411 | 1.626 | 0.000 |
| aug | Clear-sky solar MPC | 19.387 | 90.007 | 4.853 | 1.375 | 0.000 |
| aug | Hybrid solar MPC | 19.513 | 89.881 | 4.906 | 1.357 | 0.000 |
| aug | Demand XGBoost MPC | 18.729 | 90.665 | 4.570 | 1.245 | 1.667 |
| aug | Calendar demand MPC | 18.887 | 90.507 | 4.624 | 1.724 | 1.250 |
| aug | Combined MPC | 16.657 | 92.737 | 7.493 | 0.964 | 0.417 |
| nov | Self-consumption | 3.455 | 42.110 | 0.705 | 312.684 | 0.000 |
| nov | Threshold | 3.354 | 42.211 | 0.759 | 309.819 | 0.000 |
| nov | Provisional MPC | 2.960 | 42.605 | 1.354 | 315.042 | 0.000 |
| nov | Clear-sky solar MPC | 2.164 | 43.402 | 2.408 | 237.753 | 0.000 |
| nov | Hybrid solar MPC | 2.422 | 43.143 | 2.393 | 240.405 | 0.000 |
| nov | Demand XGBoost MPC | 2.479 | 43.086 | 1.292 | 316.920 | 0.000 |
| nov | Calendar demand MPC | 2.935 | 42.630 | 2.071 | 319.817 | 0.000 |
| nov | Combined MPC | 1.725 | 43.840 | 1.595 | 247.703 | 0.000 |

### Grid-charge follow-through screen

The next table counts discharge and avoided household imports during intervals with at least one incremental grid-charge event in the preceding 12 hours. Each discharge interval is counted once. Exports in these intervals may also include solar. This is a temporal association, **not** a proof that a particular purchased kWh was later resold or avoided an import; the one-bus simulator does not track energy provenance.

| Episode | Policy | Incremental charge-caused grid draw kWh | Discharge after recent grid charge kWh | Potential import avoidance then kWh | Exports then kWh | Negative-spot cash AUD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| feb | Provisional MPC | 5.570 | 180.679 | 110.750 | 80.187 | -0.914 |
| feb | Combined MPC | 5.018 | 183.305 | 108.430 | 85.193 | -0.919 |
| may | Provisional MPC | 10.419 | 178.970 | 139.119 | 40.058 | -0.758 |
| may | Combined MPC | 5.622 | 179.659 | 140.969 | 38.771 | -0.517 |
| aug | Provisional MPC | 17.031 | 158.790 | 117.917 | 41.071 | -0.744 |
| aug | Combined MPC | 26.492 | 171.948 | 127.101 | 44.931 | -1.210 |
| nov | Provisional MPC | 1.567 | 131.187 | 105.922 | 26.797 | -8.093 |
| nov | Combined MPC | 1.632 | 126.468 | 75.453 | 51.905 | -6.647 |

## Equivalent ending stored energy: separate closing diagnostic

The natural 14-day results above are untouched. Every battery policy then continues for the **same next 48 hours** using one causal rule that requests the exact charge or discharge needed toward 15 kWh, limited by existing power and simulator constraints, then holds. The rule sees current SOC only; all transactions, losses and wear are settled. The 16-day total is comparable across policies only where every final battery energy is within 1e-5 kWh of 15 kWh. It is an explicit closing diagnostic, not ordinary controller operation or free terminal energy.

### FEB matched 16-day settlement

| Policy | Natural end kWh | Closing extension cash AUD | Closing extension wear AUD | Full cash AUD | Full net AUD | Final kWh | Cash change vs self | Net change vs self | Cash change vs threshold | Net change vs threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | 21.346 | -8.203 | 0.301 | 8.374 | -0.360 | 15.000 | 0.000 | 0.000 | -16.463 | -15.662 |
| Threshold | 21.346 | -8.203 | 0.301 | 24.838 | 15.302 | 15.000 | 16.463 | 15.662 | 0.000 | 0.000 |
| Provisional MPC | 21.346 | -8.203 | 0.301 | 36.130 | 24.826 | 15.000 | 27.756 | 25.186 | 11.293 | 9.524 |
| Clear-sky solar MPC | 16.538 | -8.766 | 0.073 | 31.128 | 19.226 | 15.000 | 22.754 | 19.586 | 6.291 | 3.924 |
| Hybrid solar MPC | 17.930 | -8.610 | 0.139 | 31.339 | 19.367 | 15.000 | 22.965 | 19.727 | 6.502 | 4.065 |
| Demand XGBoost MPC | 21.425 | -8.196 | 0.305 | 36.613 | 25.041 | 15.000 | 28.239 | 25.401 | 11.776 | 9.739 |
| Calendar demand MPC | 23.036 | -8.027 | 0.382 | 38.320 | 26.815 | 15.000 | 29.945 | 27.175 | 13.482 | 11.513 |
| Combined MPC | 17.893 | -8.614 | 0.137 | 39.219 | 26.832 | 15.000 | 30.845 | 27.192 | 14.382 | 11.529 |

### MAY matched 16-day settlement

| Policy | Natural end kWh | Closing extension cash AUD | Closing extension wear AUD | Full cash AUD | Full net AUD | Final kWh | Cash change vs self | Net change vs self | Cash change vs threshold | Net change vs threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | 15.439 | -10.821 | 0.021 | -15.403 | -25.712 | 15.000 | 0.000 | 0.000 | -48.603 | -48.325 |
| Threshold | 9.151 | -12.679 | 0.000 | 33.199 | 22.613 | 15.000 | 48.603 | 48.325 | 0.000 | 0.000 |
| Provisional MPC | 8.389 | -12.911 | 0.000 | 33.885 | 22.928 | 15.000 | 49.288 | 48.640 | 0.685 | 0.316 |
| Clear-sky solar MPC | 8.232 | -12.959 | 0.000 | 34.855 | 23.870 | 15.000 | 50.258 | 49.582 | 1.656 | 1.257 |
| Hybrid solar MPC | 8.232 | -12.959 | 0.000 | 34.804 | 23.819 | 15.000 | 50.208 | 49.532 | 1.605 | 1.207 |
| Demand XGBoost MPC | 8.493 | -12.879 | 0.000 | 34.709 | 23.618 | 15.000 | 50.112 | 49.330 | 1.509 | 1.005 |
| Calendar demand MPC | 7.958 | -13.042 | 0.000 | 34.502 | 23.499 | 15.000 | 49.905 | 49.211 | 1.302 | 0.886 |
| Combined MPC | 8.336 | -12.927 | 0.000 | 35.574 | 24.529 | 15.000 | 50.978 | 50.241 | 2.375 | 1.916 |

### AUG matched 16-day settlement

| Policy | Natural end kWh | Closing extension cash AUD | Closing extension wear AUD | Full cash AUD | Full net AUD | Final kWh | Cash change vs self | Net change vs self | Cash change vs threshold | Net change vs threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | 14.174 | -9.005 | 0.000 | -26.735 | -34.575 | 15.000 | 0.000 | 0.000 | -0.540 | -0.542 |
| Threshold | 14.174 | -9.005 | 0.000 | -26.195 | -34.033 | 15.000 | 0.540 | 0.542 | 0.000 | 0.000 |
| Provisional MPC | 6.000 | -11.167 | 0.000 | -25.404 | -34.426 | 15.000 | 1.331 | 0.149 | 0.791 | -0.393 |
| Clear-sky solar MPC | 6.000 | -11.167 | 0.000 | -24.830 | -34.134 | 15.000 | 1.905 | 0.441 | 1.365 | -0.100 |
| Hybrid solar MPC | 6.000 | -11.167 | 0.000 | -24.919 | -34.070 | 15.000 | 1.817 | 0.505 | 1.277 | -0.036 |
| Demand XGBoost MPC | 6.126 | -11.135 | 0.000 | -24.555 | -33.866 | 15.000 | 2.180 | 0.709 | 1.640 | 0.167 |
| Calendar demand MPC | 6.125 | -11.135 | 0.000 | -25.014 | -34.132 | 15.000 | 1.721 | 0.443 | 1.181 | -0.099 |
| Combined MPC | 6.235 | -11.107 | 0.000 | -23.303 | -33.106 | 15.000 | 3.432 | 1.469 | 2.892 | 0.928 |

### NOV matched 16-day settlement

| Policy | Natural end kWh | Closing extension cash AUD | Closing extension wear AUD | Full cash AUD | Full net AUD | Final kWh | Cash change vs self | Net change vs self | Cash change vs threshold | Net change vs threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-consumption | 23.717 | -6.282 | 0.414 | -13.928 | -21.979 | 15.000 | 0.000 | 0.000 | -0.961 | -0.734 |
| Threshold | 23.717 | -6.282 | 0.414 | -12.967 | -21.245 | 15.000 | 0.961 | 0.734 | 0.000 | 0.000 |
| Provisional MPC | 23.717 | -6.282 | 0.414 | -9.411 | -18.406 | 15.000 | 4.517 | 3.572 | 3.556 | 2.838 |
| Clear-sky solar MPC | 23.582 | -6.296 | 0.408 | 1.940 | -11.952 | 15.000 | 15.868 | 10.026 | 14.907 | 9.292 |
| Hybrid solar MPC | 23.201 | -6.345 | 0.390 | 2.196 | -11.680 | 15.000 | 16.124 | 10.299 | 15.163 | 9.564 |
| Demand XGBoost MPC | 23.661 | -6.288 | 0.411 | -9.034 | -18.038 | 15.000 | 4.894 | 3.940 | 3.933 | 3.206 |
| Calendar demand MPC | 23.769 | -6.277 | 0.417 | -10.205 | -19.104 | 15.000 | 3.723 | 2.874 | 2.762 | 2.140 |
| Combined MPC | 23.513 | -6.303 | 0.404 | 2.122 | -11.185 | 15.000 | 16.050 | 10.794 | 15.089 | 10.060 |

Equivalent-ending-energy tuning cash leader: **Combined MPC**, 74.794 AUD across two separate matched 16-day settlements.

Equivalent-ending-energy reused evaluation cash leader: **Combined MPC**, -21.181 AUD across two separate matched 16-day settlements.

Equivalent-ending-energy tuning net leader: **Combined MPC**, 51.360 AUD across two separate matched 16-day settlements.

Equivalent-ending-energy reused evaluation net leader: **Combined MPC**, -44.290 AUD across two separate matched 16-day settlements.

Combined minus provisional under equal ending energy, tuning: 4.779 AUD cash and 3.606 AUD net after wear.

Combined minus provisional under equal ending energy, reused evaluation: 13.634 AUD cash and 8.542 AUD net after wear.

## Starting battery energy sensitivity

Each case replays the first 48 hours of the named development episode. The two fixed MPC policies are replanned at 30% and 70% initial SOC; the 50% case replays its natural 14-day prefix. No settings or forecasts are retuned. These are short matching-input diagnostics, not independent data or evidence for changing the default 50% start.

| Episode | Start SOC | Policy | Cash AUD | Net AUD | Adjusted AUD | Final SOC | Cash change vs provisional AUD | Net change vs provisional AUD |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| feb | 30% | Provisional MPC | 0.653 | -0.593 | 1.617 | 68.778 | 0.000 | 0.000 |
| feb | 30% | Combined MPC | 1.047 | -0.269 | 1.733 | 65.131 | 0.395 | 0.324 |
| feb | 50% | Provisional MPC | 1.406 | 0.026 | 1.096 | 68.778 | 0.000 | 0.000 |
| feb | 50% | Combined MPC | 1.848 | 0.402 | 1.265 | 65.131 | 0.442 | 0.377 |
| feb | 70% | Provisional MPC | 1.745 | 0.364 | 0.295 | 68.778 | 0.000 | 0.000 |
| feb | 70% | Combined MPC | 2.255 | 0.748 | 0.471 | 65.131 | 0.510 | 0.384 |
| aug | 30% | Provisional MPC | -6.293 | -7.035 | -7.605 | 20.000 | 0.000 | 0.000 |
| aug | 30% | Combined MPC | -5.667 | -6.662 | -7.232 | 20.000 | 0.626 | 0.372 |
| aug | 50% | Provisional MPC | -4.101 | -5.128 | -6.838 | 20.000 | 0.000 | 0.000 |
| aug | 50% | Combined MPC | -3.740 | -5.021 | -6.731 | 20.000 | 0.361 | 0.107 |
| aug | 70% | Provisional MPC | -2.565 | -3.877 | -6.727 | 20.000 | 0.000 | 0.000 |
| aug | 70% | Combined MPC | -2.069 | -3.649 | -6.499 | 20.000 | 0.497 | 0.229 |

[Starting-energy comparison plot](../plots/continuous_financial_v1/start_energy_sensitivity.png).

## Whole-episode offline opportunity

For interval length `dt = 1/12` hour, the battery constraint is `E[t+1] = E[t] + 0.95 × charge_kW[t] × dt − discharge_kW[t] × dt / 0.95`. The AC balance is `solar + grid_import + battery_discharge = household_load + grid_export + battery_charge + curtailment`, all in kW. The MILP bounds stored energy by reserve/capacity, battery power by 5 kW and export by 5 kW; binary modes prevent simultaneous charge/discharge or import/export and allow curtailment only when required by the export cap. These match the simulator, including negative prices.

Whole-episode `cash = Σ dt × (grid_export × sell_price − grid_import × buy_price)`. `Net = cash − Σ dt × discharge_kW × wear_per_kWh`. The adjusted MILP maximises `net + 0.95 × 0.20 × (E[end] − E[start])`. The cash-equal and net-equal MILPs instead impose `E[end] = E[start] = 15 kWh` and maximise cash or net, respectively. There is no intermediate terminal bonus. These are offline perfect-foresight, continuous-action bounds, not deployable controls. Only identical intervals and endpoints permit direct comparisons. A 48-hour fallback proof is **not** a 14-day optimum. Solver objective, dual bound, gap and complete simulator replay are recorded below.

Initial February runtime gate: **all_14d**. This permits attempting all 14-day objectives; it does not imply they all certified. A `kOptimal` row with replay agreement and a small gap is certified for its stated interval only. A replayable `kTimeLimit` incumbent is an achievable offline schedule with a solver upper bound, not a proven optimum.

| Episode | Interval | Objective | Status | Certified | Objective AUD | Bound AUD | Relative gap | Replay agrees | Replay max discrepancy | Solver s | Final kWh |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| feb | main_14d | adjusted | kOptimal | True | 54.157 | 54.157 | 0.00e+00 | True | 7.20e-13 | 10.848 | 21.473 |
| feb | main_14d | cash_equal | kOptimal | True | 68.390 | 68.390 | 9.08e-08 | True | 6.29e-13 | 14.846 | 15.000 |
| feb | main_14d | net_equal | kOptimal | True | 53.661 | 53.661 | 0.00e+00 | True | 8.01e-13 | 12.263 | 15.000 |
| feb | first_48h | adjusted | kOptimal | True | 3.024 | 3.024 | 0.00e+00 | True | 2.84e-13 | 0.470 | 22.841 |
| feb | first_48h | cash_equal | kOptimal | True | 4.767 | 4.767 | 0.00e+00 | True | 2.03e-13 | 0.472 | 15.000 |
| feb | first_48h | net_equal | kOptimal | True | 2.502 | 2.502 | 1.77e-16 | True | 2.84e-13 | 0.532 | 15.000 |
| may | main_14d | adjusted | kOptimal | True | 45.953 | 45.953 | 0.00e+00 | True | 4.52e-13 | 50.118 | 8.618 |
| may | main_14d | cash_equal | kOptimal | True | 57.642 | 57.642 | 0.00e+00 | True | 5.17e-13 | 56.804 | 15.000 |
| may | main_14d | net_equal | kOptimal | True | 45.767 | 45.767 | 1.55e-16 | True | 2.62e-13 | 45.787 | 15.000 |
| may | first_48h | adjusted | kOptimal | True | -0.857 | -0.857 | 0.00e+00 | True | 3.55e-14 | 1.178 | 15.954 |
| may | first_48h | cash_equal | kOptimal | True | 0.919 | 0.919 | 8.45e-15 | True | 1.78e-14 | 0.714 | 15.000 |
| may | first_48h | net_equal | kOptimal | True | -0.874 | -0.874 | 0.00e+00 | True | 2.49e-14 | 1.523 | 15.000 |
| aug | main_14d | adjusted | kOptimal | True | -17.541 | -17.541 | 0.00e+00 | True | 1.12e-13 | 41.558 | 12.024 |
| aug | main_14d | cash_equal | kOptimal | True | -6.419 | -6.419 | 0.00e+00 | True | 3.93e-13 | 45.496 | 15.000 |
| aug | main_14d | net_equal | kOptimal | True | -17.551 | -17.551 | 0.00e+00 | True | 1.39e-13 | 45.320 | 15.000 |
| aug | first_48h | adjusted | kOptimal | True | -5.709 | -5.709 | 0.00e+00 | True | 1.30e-14 | 3.323 | 6.000 |
| aug | first_48h | cash_equal | kOptimal | True | -4.615 | -4.615 | 0.00e+00 | True | 2.49e-14 | 2.073 | 15.000 |
| aug | first_48h | net_equal | kOptimal | True | -5.985 | -5.985 | 0.00e+00 | True | 1.60e-14 | 2.379 | 15.000 |
| nov | main_14d | adjusted | kOptimal | True | 10.493 | 10.493 | 0.00e+00 | True | 5.92e-13 | 150.250 | 23.727 |
| nov | main_14d | cash_equal | kTimeLimit | False | 25.882 | 25.883 | 3.42e-05 | True | 5.31e-13 | 180.089 | 15.000 |
| nov | main_14d | net_equal | kTimeLimit | False | 9.366 | 9.367 | 4.15e-05 | True | 7.38e-13 | 180.586 | 15.000 |
| nov | first_48h | adjusted | kOptimal | True | 2.407 | 2.407 | 0.00e+00 | True | 4.30e-13 | 0.448 | 22.458 |
| nov | first_48h | cash_equal | kOptimal | True | 4.398 | 4.398 | 0.00e+00 | True | 4.30e-13 | 0.451 | 15.000 |
| nov | first_48h | net_equal | kOptimal | True | 2.007 | 2.007 | 0.00e+00 | True | 4.30e-13 | 0.430 | 15.000 |

### Matched opportunity comparisons

The 14-day adjusted objective uses the same initial energy, observations and evaluator terminal formula as each natural policy, so its adjusted gap is comparable despite different ending energy. Cash/net equal-energy MILP values require a practical policy with the **same complete interval and endpoint** before a direct gap can be reported.

| Episode | Certified 14-day adjusted bound AUD | Gap above provisional adjusted AUD | Gap above combined adjusted AUD |
| --- | ---: | ---: | ---: |
| feb | 54.157 | 19.621 | 18.025 |
| may | 45.953 | 11.370 | 9.763 |
| aug | -17.541 | 7.428 | 6.123 |
| nov | 10.493 | 20.548 | 13.354 |

Full 16-day equal-energy MILP certification is incomplete. Its 14-day equal-energy objectives are separately bounded opportunities; they are not subtracted from the practical 16-day closing outcomes. Certified first-48-hour fallbacks, when present, also have a different interval.

## Interpretation and limits

Across the two separately started tuning episodes, combined minus provisional was 5.205 AUD cash and 3.869 AUD net after wear; 3.852 AUD of the net difference came from ordinary-spot intervals. On the two reused evaluation episodes, the same differences were 13.594 AUD cash and 8.493 AUD net, all ordinary-spot because those episodes had no >$1.10/kWh spikes. These are observed simulated differences, not evidence of actual household savings. The combined controller's ending stored energy differed from provisional by feb -3.453 kWh, may -0.053 kWh, aug 0.235 kWh, nov -0.204 kWh. Thus lower ending energy is visible in February but is not a consistent four-episode direction. The common closing procedure tests its financial effect directly.

Summed across these four separately started episodes, combined versus provisional changed grid imports by -16.138 kWh, curtailment by -22.993 kWh, battery throughput by 267.762 kWh and modeled wear by 6.438 AUD. Under the fixed >=$0.30/kWh illustrative buy-price screen, it imported 34.251 versus 43.005 kWh. Thus the improvement coexists with substantially more cycling and wear, while expensive-interval imports and solar curtailment were lower. These are measured associations across paired replays, not proof that any one forecast feature caused the gain.

Closing may be expensive because it deliberately ignores future prices; its result is an equal-inventory accounting experiment rather than an optimised retail strategy. The MILP can use future episode prices, solar and load and continuous battery actions, and its cash/net equal-energy objectives are different from the practical MPC's fixed internal objective. Do not treat its gap as forecast error alone. The development months have been repeatedly examined; no final summer test, actual tariff or home telemetry was accessed.

See [daily cash/net trajectories](../plots/continuous_financial_v1/daily_cumulative.png), [SOC paths](../plots/continuous_financial_v1/soc_paths.png), [paired gains](../plots/continuous_financial_v1/paired_differences.png), [battery actions and grid flows](../plots/continuous_financial_v1/actions_grid_flows.png) and [closing costs](../plots/continuous_financial_v1/closing_costs.png). All machine-readable results and traces are under [`data/derived/continuous_financial_v1`](derived/continuous_financial_v1/results.json).
