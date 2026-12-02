# Solar forecast inputs to fixed MPC: development financial comparison

This is an **offline diagnostic with modeled solar**, hypothetical battery/tariff and previously examined development dates. It is not a household bill forecast or an independent test. The December 2025–February 2026 held-out period was untouched. [Fixed design](SOLAR_MPC_EXPERIMENT_SPEC.md).

## Fixed comparison and solar forecast selection

Each five-minute decision uses the same frozen tuning-selected 144-point wholesale price hybrid, latest-completed household load, 12-hour MPC, 0.25 kWh bins, $0.15/kWh internal terminal value and $0.20/kWh evaluation adjustment. Only the 144-point solar trajectory changes between MPC policies. The original last-reading persistence is retained unmasked. The offline oracle alone sees future episode solar; beyond the episode edge it returns to original persistence solar. All policies settle against the same actual episode observations.

The tuning-only single-crossover rule selected **145 minutes** of clear-sky adjustment, followed by solar XGBoost. Its saved tuning MAE is **0.2829 kW**, versus 0.3066 all-clear and 0.2879 all-XGBoost. Hybrid constructed: **True**. This choice was frozen before the financial backtest or reused evaluation scores. Its frozen crossover has **0.2929 kW** mean MAE on reused July–November evaluation, versus 0.3196 clear and 0.2989 XGBoost; this period is not an independent test.

Night masking differs from raw original persistence at **137,526** origin/horizon pairs across the prepared decisions, and is kept as its own control. The 12-decision smoke check used **0** masked-solar fallbacks. The model and source response checksums are stored in the result JSON. Preparing all 3,744 unique solar decision responses took **22.8 s** on this machine, before MPC simulation time; the checkpointed policy/episode loop took **1971.5 s**. Frozen price-input verification and source loading occur before these two timers. The saved XGBoost model is about 1.01 MB.

## Financial outcomes

`Cash = export receipts − import expense`; `net = cash − battery wear`; `adjusted = net + 0.95 × $0.20 × (final − initial battery kWh)`. Deltas and opportunity capture use **adjusted** reward. Capture is shown only when the oracle beats original persistence by more than $0.10 in that group; negative or above-one values are possible because oracle MPC is approximate. Runtime values for the original persistence and rule controls come from the previous fingerprint-verified run; new solar variants were timed in this run, so small timing differences are not a controlled speed benchmark. Ordinary/spike columns split net interval rewards by whether the **original** wholesale price exceeded $1.10/kWh, including under the price-cap counterfactual. This does not attribute terminal energy value to an interval.

### Three observed original days

3 matched episodes; adjusted sums include one final-minus-initial energy adjustment per episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ original | Δ threshold | Δ self | Ordinary net | Spike-tagged net | Oracle capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 31.796 | 29.724 | 32.240 | 0.000 | -0.869 | 33.658 | -3.268 | 32.992 | 0.00 |
| Decision-time threshold | 32.492 | 30.402 | 33.109 | 0.869 | 0.000 | 34.527 | -3.408 | 33.810 | 0.84 |
| Decision-time self-consumption | -2.066 | -4.124 | -1.417 | -33.658 | -34.527 | 0.000 | -4.223 | 0.099 | -32.45 |
| Night-masked solar persistence MPC | 31.886 | 29.805 | 32.290 | 0.050 | -0.819 | 33.707 | -3.187 | 32.992 | 0.05 |
| Clear-sky-adjusted MPC | 32.680 | 30.302 | 32.222 | -0.018 | -0.887 | 33.640 | -2.690 | 32.992 | -0.02 |
| Solar XGBoost MPC | 32.429 | 30.057 | 32.174 | -0.067 | -0.935 | 33.591 | -2.936 | 32.992 | -0.06 |
| Tuning-selected solar hybrid MPC | 32.514 | 30.149 | 32.255 | 0.015 | -0.854 | 33.673 | -2.844 | 32.992 | 0.01 |
| Offline solar oracle MPC | 33.130 | 30.817 | 33.277 | 1.037 | 0.168 | 34.695 | -2.993 | 33.810 | 1.00 |

| Policy | Import kWh | Import due to charging kWh | Export kWh | Solar self-use kWh | Curtail kWh | Wear AUD | Throughput kWh | Held import above reserve kWh | Physically displaceable held import kWh | Zero-solar grid charge kWh | Mean 06:00 free battery kWh | Min/Max SOC | Mean final SOC | Mean decision ms | Sim runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 8.268 | 1.204 | 46.262 | 100.078 | 1.989 | 2.071 | 101.273 | 4.653 | 4.653 | 0.417 | 18.545 | 28.0%/100.0% | 64.7% | 506.1 | 437.3 |
| Decision-time threshold | 3.871 | 0.945 | 40.814 | 101.698 | 1.944 | 2.089 | 103.075 | 0.068 | 0.068 | 0.000 | 18.991 | 28.0%/100.0% | 65.8% | 0.0 | 0.0 |
| Decision-time self-consumption | 3.911 | 0.986 | 40.495 | 101.590 | 2.372 | 2.058 | 101.764 | 0.068 | 0.068 | 0.000 | 18.991 | 28.0%/100.0% | 65.8% | 0.0 | 0.0 |
| Night-masked solar persistence MPC | 8.259 | 1.227 | 46.210 | 100.200 | 2.182 | 2.081 | 101.491 | 4.653 | 4.653 | 0.417 | 18.556 | 28.0%/100.0% | 64.5% | 85.1 | 73.5 |
| Clear-sky-adjusted MPC | 7.986 | 1.176 | 49.825 | 103.678 | 0.785 | 2.378 | 110.882 | 4.565 | 4.565 | 0.417 | 19.702 | 21.8%/100.0% | 61.2% | 81.7 | 70.6 |
| Solar XGBoost MPC | 7.581 | 0.888 | 48.664 | 104.567 | 0.459 | 2.372 | 111.748 | 4.565 | 4.565 | 0.417 | 20.071 | 21.7%/100.0% | 62.4% | 80.9 | 69.9 |
| Tuning-selected solar hybrid MPC | 8.005 | 1.164 | 49.122 | 104.527 | 0.501 | 2.365 | 111.383 | 4.565 | 4.565 | 0.417 | 19.940 | 25.4%/100.0% | 62.3% | 79.9 | 69.1 |
| Offline solar oracle MPC | 7.914 | 1.028 | 46.804 | 105.424 | 0.879 | 2.313 | 111.149 | 4.565 | 4.565 | 0.417 | 20.069 | 21.7%/100.0% | 64.4% | 78.9 | 68.2 |

### Solar error versus adjusted reward: Three observed original days

Errors use only matched targets inside the episodes; ranks include the original and masked persistence controls.

| Practical solar input | MAE kW | MAE rank | Adjusted AUD | Reward rank |
| --- | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 2.8715 | 5 | 32.240 | 3 |
| Night-masked solar persistence MPC | 1.9244 | 4 | 32.290 | 1 |
| Clear-sky-adjusted MPC | 0.2595 | 2 | 32.222 | 4 |
| Solar XGBoost MPC | 0.2635 | 3 | 32.174 | 5 |
| Tuning-selected solar hybrid MPC | 0.2536 | 1 | 32.255 | 2 |

### Three capped original days

3 matched episodes; adjusted sums include one final-minus-initial energy adjustment per episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ original | Δ threshold | Δ self | Ordinary net | Spike-tagged net | Oracle capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 0.661 | -1.453 | 0.894 | 0.000 | -0.215 | 2.413 | -3.221 | 1.768 | 0.00 |
| Decision-time threshold | 0.492 | -1.598 | 1.109 | 0.215 | 0.000 | 2.628 | -3.408 | 1.810 | 0.27 |
| Decision-time self-consumption | -2.167 | -4.225 | -1.519 | -2.413 | -2.628 | 0.000 | -4.223 | -0.002 | -2.99 |
| Night-masked solar persistence MPC | 0.797 | -1.327 | 0.985 | 0.091 | -0.124 | 2.504 | -3.095 | 1.768 | 0.11 |
| Clear-sky-adjusted MPC | 1.463 | -0.935 | 0.906 | 0.012 | -0.203 | 2.425 | -2.703 | 1.768 | 0.01 |
| Solar XGBoost MPC | 1.845 | -0.617 | 1.276 | 0.381 | 0.167 | 2.794 | -2.385 | 1.768 | 0.47 |
| Tuning-selected solar hybrid MPC | 1.396 | -1.026 | 1.001 | 0.107 | -0.108 | 2.519 | -2.795 | 1.768 | 0.13 |
| Offline solar oracle MPC | 1.820 | -0.605 | 1.701 | 0.807 | 0.592 | 3.220 | -2.415 | 1.810 | 1.00 |

| Policy | Import kWh | Import due to charging kWh | Export kWh | Solar self-use kWh | Curtail kWh | Wear AUD | Throughput kWh | Held import above reserve kWh | Physically displaceable held import kWh | Zero-solar grid charge kWh | Mean 06:00 free battery kWh | Min/Max SOC | Mean final SOC | Mean decision ms | Sim runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 8.727 | 1.679 | 47.382 | 99.552 | 2.171 | 2.114 | 102.116 | 4.653 | 4.653 | 0.417 | 18.545 | 28.0%/100.0% | 63.7% | 506.0 | 437.2 |
| Decision-time threshold | 3.871 | 0.945 | 40.814 | 101.698 | 1.944 | 2.089 | 103.075 | 0.068 | 0.068 | 0.000 | 18.991 | 28.0%/100.0% | 65.8% | 0.0 | 0.0 |
| Decision-time self-consumption | 3.911 | 0.986 | 40.495 | 101.590 | 2.372 | 2.058 | 101.764 | 0.068 | 0.068 | 0.000 | 18.991 | 28.0%/100.0% | 65.8% | 0.0 | 0.0 |
| Night-masked solar persistence MPC | 8.616 | 1.602 | 47.349 | 99.754 | 2.265 | 2.124 | 102.355 | 4.653 | 4.653 | 0.417 | 18.556 | 28.0%/100.0% | 63.5% | 64.4 | 55.6 |
| Clear-sky-adjusted MPC | 8.305 | 1.480 | 50.356 | 103.363 | 0.967 | 2.397 | 111.277 | 4.565 | 4.565 | 0.417 | 19.702 | 21.8%/100.0% | 60.8% | 66.3 | 57.3 |
| Solar XGBoost MPC | 8.155 | 1.463 | 50.116 | 104.743 | 0.632 | 2.462 | 114.290 | 4.565 | 4.565 | 0.417 | 20.333 | 21.7%/100.0% | 61.1% | 67.0 | 57.9 |
| Tuning-selected solar hybrid MPC | 8.208 | 1.367 | 49.466 | 105.141 | 0.675 | 2.422 | 113.351 | 4.565 | 4.565 | 0.417 | 20.202 | 25.4%/100.0% | 61.9% | 66.6 | 57.5 |
| Offline solar oracle MPC | 8.103 | 1.247 | 47.596 | 106.802 | 0.887 | 2.425 | 115.027 | 4.565 | 4.565 | 0.417 | 20.587 | 21.7%/100.0% | 63.5% | 65.6 | 56.7 |

### Solar error versus adjusted reward: Three capped original days

Errors use only matched targets inside the episodes; ranks include the original and masked persistence controls.

| Practical solar input | MAE kW | MAE rank | Adjusted AUD | Reward rank |
| --- | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 2.8715 | 5 | 0.894 | 5 |
| Night-masked solar persistence MPC | 1.9244 | 4 | 0.985 | 3 |
| Clear-sky-adjusted MPC | 0.2595 | 2 | 0.906 | 4 |
| Solar XGBoost MPC | 0.2635 | 3 | 1.276 | 1 |
| Tuning-selected solar hybrid MPC | 0.2536 | 1 | 1.001 | 2 |

### Three January–June 48-hour windows

3 matched episodes; adjusted sums include one final-minus-initial energy adjustment per episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ original | Δ threshold | Δ self | Ordinary net | Spike-tagged net | Oracle capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | -6.982 | -10.097 | -9.089 | 0.000 | 0.158 | 1.272 | -10.097 | 0.000 | 0.00 |
| Decision-time threshold | -7.472 | -10.572 | -9.246 | -0.158 | 0.000 | 1.114 | -10.572 | 0.000 | -0.52 |
| Decision-time self-consumption | -8.645 | -11.686 | -10.361 | -1.272 | -1.114 | 0.000 | -11.686 | 0.000 | -4.21 |
| Night-masked solar persistence MPC | -6.949 | -10.080 | -9.076 | 0.013 | 0.171 | 1.285 | -10.080 | 0.000 | 0.04 |
| Clear-sky-adjusted MPC | -7.014 | -10.221 | -9.237 | -0.149 | 0.009 | 1.123 | -10.221 | 0.000 | -0.49 |
| Solar XGBoost MPC | -7.282 | -10.745 | -9.710 | -0.621 | -0.463 | 0.651 | -10.745 | 0.000 | -2.06 |
| Tuning-selected solar hybrid MPC | -7.080 | -10.227 | -9.244 | -0.155 | 0.002 | 1.116 | -10.227 | 0.000 | -0.51 |
| Offline solar oracle MPC | -6.508 | -9.743 | -8.787 | 0.302 | 0.460 | 1.574 | -9.743 | 0.000 | 1.00 |

| Policy | Import kWh | Import due to charging kWh | Export kWh | Solar self-use kWh | Curtail kWh | Wear AUD | Throughput kWh | Held import above reserve kWh | Physically displaceable held import kWh | Zero-solar grid charge kWh | Mean 06:00 free battery kWh | Min/Max SOC | Mean final SOC | Mean decision ms | Sim runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 41.043 | 4.850 | 33.240 | 114.110 | 1.523 | 3.115 | 136.922 | 2.966 | 2.966 | 0.000 | 19.891 | 20.0%/100.0% | 55.9% | 60.5 | 104.6 |
| Decision-time threshold | 36.281 | 2.628 | 27.523 | 117.585 | 0.754 | 3.100 | 138.033 | 0.043 | 0.043 | 0.000 | 20.213 | 20.0%/100.0% | 57.8% | 0.0 | 0.0 |
| Decision-time self-consumption | 33.844 | 2.537 | 24.558 | 116.835 | 1.410 | 3.041 | 135.558 | 0.043 | 0.043 | 0.000 | 19.503 | 20.0%/100.0% | 57.8% | 0.0 | 0.0 |
| Night-masked solar persistence MPC | 41.209 | 5.329 | 33.878 | 114.036 | 1.040 | 3.131 | 137.564 | 3.377 | 3.377 | 0.000 | 19.942 | 20.0%/100.0% | 55.9% | 97.2 | 168.0 |
| Clear-sky-adjusted MPC | 43.338 | 7.068 | 36.774 | 113.753 | 0.226 | 3.207 | 140.644 | 5.850 | 5.850 | 0.000 | 19.900 | 20.0%/100.0% | 55.8% | 104.0 | 179.7 |
| Solar XGBoost MPC | 46.298 | 14.918 | 38.893 | 112.298 | 0.226 | 3.463 | 151.736 | 2.642 | 2.642 | 0.000 | 19.360 | 20.0%/100.0% | 56.1% | 96.2 | 166.2 |
| Tuning-selected solar hybrid MPC | 42.126 | 4.949 | 35.583 | 114.513 | 0.334 | 3.147 | 138.141 | 4.584 | 4.584 | 0.000 | 19.941 | 20.0%/100.0% | 55.8% | 95.8 | 165.7 |
| Offline solar oracle MPC | 39.282 | 5.166 | 32.656 | 116.033 | 0.378 | 3.235 | 141.685 | 4.912 | 4.912 | 0.000 | 19.947 | 20.0%/100.0% | 55.6% | 91.2 | 157.6 |

### Solar error versus adjusted reward: Three January–June 48-hour windows

Errors use only matched targets inside the episodes; ranks include the original and masked persistence controls.

| Practical solar input | MAE kW | MAE rank | Adjusted AUD | Reward rank |
| --- | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 1.3311 | 5 | -9.089 | 2 |
| Night-masked solar persistence MPC | 0.9360 | 4 | -9.076 | 1 |
| Clear-sky-adjusted MPC | 0.5907 | 3 | -9.237 | 3 |
| Solar XGBoost MPC | 0.5619 | 2 | -9.710 | 5 |
| Tuning-selected solar hybrid MPC | 0.5431 | 1 | -9.244 | 4 |

### Two reused July–November 48-hour windows

2 matched episodes; adjusted sums include one final-minus-initial energy adjustment per episode.

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ original | Δ threshold | Δ self | Ordinary net | Spike-tagged net | Oracle capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | -2.425 | -5.093 | -5.234 | 0.000 | -0.073 | -0.073 | -5.093 | 0.000 | — |
| Decision-time threshold | -2.209 | -4.925 | -5.161 | 0.073 | 0.000 | 0.000 | -4.925 | 0.000 | — |
| Decision-time self-consumption | -2.209 | -4.925 | -5.161 | 0.073 | 0.000 | 0.000 | -4.925 | 0.000 | — |
| Night-masked solar persistence MPC | -2.491 | -5.133 | -5.268 | -0.035 | -0.108 | -0.108 | -5.133 | 0.000 | — |
| Clear-sky-adjusted MPC | -1.794 | -4.995 | -5.995 | -0.761 | -0.834 | -0.834 | -4.995 | 0.000 | — |
| Solar XGBoost MPC | -2.517 | -5.735 | -6.142 | -0.908 | -0.981 | -0.981 | -5.735 | 0.000 | — |
| Tuning-selected solar hybrid MPC | -1.825 | -5.026 | -6.012 | -0.778 | -0.851 | -0.851 | -5.026 | 0.000 | — |
| Offline solar oracle MPC | -1.674 | -4.875 | -5.146 | 0.088 | 0.015 | 0.015 | -4.875 | 0.000 | — |

| Policy | Import kWh | Import due to charging kWh | Export kWh | Solar self-use kWh | Curtail kWh | Wear AUD | Throughput kWh | Held import above reserve kWh | Physically displaceable held import kWh | Zero-solar grid charge kWh | Mean 06:00 free battery kWh | Min/Max SOC | Mean final SOC | Mean decision ms | Sim runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 8.476 | 1.353 | 44.322 | 103.657 | 1.946 | 2.668 | 111.695 | 3.473 | 3.473 | 0.000 | 18.290 | 21.7%/100.0% | 48.8% | 59.4 | 68.5 |
| Decision-time threshold | 7.325 | 1.418 | 42.541 | 103.908 | 2.996 | 2.716 | 113.208 | 0.102 | 0.102 | 0.000 | 18.376 | 20.0%/100.0% | 47.9% | 0.0 | 0.0 |
| Decision-time self-consumption | 7.325 | 1.418 | 42.541 | 103.908 | 2.996 | 2.716 | 113.208 | 0.102 | 0.102 | 0.000 | 18.376 | 20.0%/100.0% | 47.9% | 0.0 | 0.0 |
| Night-masked solar persistence MPC | 8.866 | 1.341 | 44.733 | 103.279 | 1.946 | 2.642 | 110.660 | 4.013 | 4.013 | 0.000 | 18.154 | 22.1%/100.0% | 48.8% | 64.8 | 74.7 |
| Clear-sky-adjusted MPC | 8.016 | 1.547 | 47.591 | 110.687 | 1.823 | 3.201 | 129.420 | 0.916 | 0.916 | 0.000 | 21.088 | 20.0%/100.0% | 41.2% | 85.9 | 99.0 |
| Solar XGBoost MPC | 11.675 | 4.671 | 48.054 | 111.306 | 1.695 | 3.218 | 133.425 | 1.082 | 1.082 | 0.000 | 20.992 | 20.0%/100.0% | 46.4% | 94.5 | 108.9 |
| Tuning-selected solar hybrid MPC | 8.666 | 1.551 | 48.421 | 110.718 | 1.565 | 3.201 | 129.499 | 0.916 | 0.916 | 0.000 | 21.263 | 20.0%/100.0% | 41.4% | 89.2 | 102.8 |
| Offline solar oracle MPC | 8.167 | 1.126 | 44.601 | 115.148 | 0.927 | 3.201 | 133.453 | 0.921 | 0.921 | 0.000 | 21.250 | 20.0%/100.0% | 47.6% | 88.5 | 102.0 |

### Solar error versus adjusted reward: Two reused July–November 48-hour windows

Errors use only matched targets inside the episodes; ranks include the original and masked persistence controls.

| Practical solar input | MAE kW | MAE rank | Adjusted AUD | Reward rank |
| --- | ---: | ---: | ---: | ---: |
| Original solar persistence MPC | 2.2327 | 5 | -5.234 | 1 |
| Night-masked solar persistence MPC | 1.4504 | 4 | -5.268 | 2 |
| Clear-sky-adjusted MPC | 0.4226 | 3 | -5.995 | 3 |
| Solar XGBoost MPC | 0.3334 | 2 | -6.142 | 5 |
| Tuning-selected solar hybrid MPC | 0.3276 | 1 | -6.012 | 4 |

## Episode-level comparison

| Episode | Policy | Cash AUD | Net AUD | Adjusted AUD | Δ original | Import kWh | Export kWh | Curtail kWh | Final SOC | Oracle capture |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-02-10 | Original solar persistence MPC | 2.508 | 1.163 | 2.271 | 0.000 | 6.732 | 26.674 | 1.523 | 69.4% | — |
| 2025-02-10 | Decision-time threshold | 1.782 | 0.516 | 2.168 | -0.104 | 5.096 | 22.973 | 0.754 | 79.0% | — |
| 2025-02-10 | Decision-time self-consumption | 0.609 | -0.598 | 1.053 | -1.218 | 2.659 | 20.008 | 1.410 | 79.0% | — |
| 2025-02-10 | Night-masked solar persistence MPC | 2.497 | 1.132 | 2.238 | -0.034 | 6.805 | 27.205 | 1.040 | 69.4% | — |
| 2025-02-10 | Clear-sky-adjusted MPC | 2.572 | 1.206 | 2.291 | 0.020 | 6.849 | 28.175 | 0.226 | 69.0% | — |
| 2025-02-10 | Solar XGBoost MPC | 2.610 | 1.164 | 2.280 | 0.008 | 7.352 | 28.330 | 0.226 | 69.6% | — |
| 2025-02-10 | Tuning-selected solar hybrid MPC | 2.547 | 1.181 | 2.266 | -0.005 | 6.833 | 28.051 | 0.334 | 69.0% | — |
| 2025-02-10 | Offline solar oracle MPC | 2.635 | 1.248 | 2.329 | 0.057 | 6.696 | 27.850 | 0.378 | 69.0% | — |
| 2025-02-20 | Original solar persistence MPC | -1.068 | -2.302 | -0.692 | 0.000 | 6.427 | 5.424 | 0.000 | 78.2% | 0.00 |
| 2025-02-20 | Decision-time threshold | -0.617 | -1.953 | -0.568 | 0.124 | 3.314 | 3.339 | 0.000 | 74.3% | 0.46 |
| 2025-02-20 | Decision-time self-consumption | -0.617 | -1.953 | -0.568 | 0.124 | 3.314 | 3.339 | 0.000 | 74.3% | 0.46 |
| 2025-02-20 | Night-masked solar persistence MPC | -1.067 | -2.297 | -0.688 | 0.004 | 6.587 | 5.598 | 0.000 | 78.2% | 0.01 |
| 2025-02-20 | Clear-sky-adjusted MPC | -1.112 | -2.342 | -0.733 | -0.041 | 6.923 | 5.936 | 0.000 | 78.2% | -0.15 |
| 2025-02-20 | Solar XGBoost MPC | -1.603 | -2.779 | -1.150 | -0.457 | 9.138 | 8.155 | 0.000 | 78.6% | -1.72 |
| 2025-02-20 | Tuning-selected solar hybrid MPC | -0.980 | -2.207 | -0.598 | 0.094 | 5.874 | 4.893 | 0.000 | 78.2% | 0.35 |
| 2025-02-20 | Offline solar oracle MPC | -0.775 | -2.011 | -0.426 | 0.267 | 4.453 | 3.578 | 0.000 | 77.8% | 1.00 |
| 2025-05-21 | Original solar persistence MPC | -8.422 | -8.958 | -10.668 | 0.000 | 27.884 | 1.142 | 0.000 | 20.0% | — |
| 2025-05-21 | Decision-time threshold | -8.637 | -9.136 | -10.846 | -0.178 | 27.871 | 1.211 | 0.000 | 20.0% | — |
| 2025-05-21 | Decision-time self-consumption | -8.637 | -9.136 | -10.846 | -0.178 | 27.871 | 1.211 | 0.000 | 20.0% | — |
| 2025-05-21 | Night-masked solar persistence MPC | -8.379 | -8.915 | -10.625 | 0.043 | 27.817 | 1.075 | 0.000 | 20.0% | — |
| 2025-05-21 | Clear-sky-adjusted MPC | -8.474 | -9.085 | -10.795 | -0.127 | 29.566 | 2.664 | 0.000 | 20.0% | — |
| 2025-05-21 | Solar XGBoost MPC | -8.289 | -9.130 | -10.840 | -0.172 | 29.808 | 2.407 | 0.000 | 20.0% | — |
| 2025-05-21 | Tuning-selected solar hybrid MPC | -8.648 | -9.202 | -10.912 | -0.244 | 29.419 | 2.639 | 0.000 | 20.0% | — |
| 2025-05-21 | Offline solar oracle MPC | -8.368 | -8.979 | -10.689 | -0.022 | 28.133 | 1.229 | 0.000 | 20.0% | — |
| 2025-08-08 | Original solar persistence MPC | -1.233 | -2.616 | -3.992 | 0.000 | 5.725 | 3.169 | 0.000 | 25.9% | — |
| 2025-08-08 | Decision-time threshold | -1.063 | -2.478 | -3.948 | 0.043 | 5.117 | 3.014 | 0.000 | 24.2% | — |
| 2025-08-08 | Decision-time self-consumption | -1.063 | -2.478 | -3.948 | 0.043 | 5.117 | 3.014 | 0.000 | 24.2% | — |
| 2025-08-08 | Night-masked solar persistence MPC | -1.209 | -2.590 | -3.958 | 0.034 | 5.655 | 3.061 | 0.000 | 26.0% | — |
| 2025-08-08 | Clear-sky-adjusted MPC | -1.008 | -2.419 | -3.918 | 0.074 | 4.889 | 2.957 | 0.000 | 23.7% | — |
| 2025-08-08 | Solar XGBoost MPC | -1.293 | -2.753 | -3.957 | 0.035 | 6.467 | 2.789 | 0.000 | 28.9% | — |
| 2025-08-08 | Tuning-selected solar hybrid MPC | -1.054 | -2.465 | -3.964 | 0.027 | 5.515 | 3.583 | 0.000 | 23.7% | — |
| 2025-08-08 | Offline solar oracle MPC | -1.023 | -2.431 | -3.919 | 0.073 | 5.137 | 3.146 | 0.000 | 23.9% | — |
| 2025-10-11 | Original solar persistence MPC | -1.192 | -2.477 | -1.242 | 0.000 | 2.751 | 41.154 | 1.946 | 71.7% | — |
| 2025-10-11 | Decision-time threshold | -1.146 | -2.447 | -1.212 | 0.030 | 2.208 | 39.526 | 2.996 | 71.7% | — |
| 2025-10-11 | Decision-time self-consumption | -1.146 | -2.447 | -1.212 | 0.030 | 2.208 | 39.526 | 2.996 | 71.7% | — |
| 2025-10-11 | Night-masked solar persistence MPC | -1.282 | -2.544 | -1.310 | -0.068 | 3.210 | 41.672 | 1.946 | 71.6% | — |
| 2025-10-11 | Clear-sky-adjusted MPC | -0.786 | -2.576 | -2.077 | -0.835 | 3.126 | 44.634 | 1.823 | 58.8% | — |
| 2025-10-11 | Solar XGBoost MPC | -1.224 | -2.982 | -2.185 | -0.943 | 5.208 | 45.264 | 1.695 | 64.0% | — |
| 2025-10-11 | Tuning-selected solar hybrid MPC | -0.771 | -2.562 | -2.048 | -0.806 | 3.151 | 44.837 | 1.565 | 59.0% | — |
| 2025-10-11 | Offline solar oracle MPC | -0.651 | -2.444 | -1.227 | 0.015 | 3.030 | 41.455 | 0.927 | 71.3% | — |
| capped:2025-07-04 | Original solar persistence MPC | 0.274 | -0.595 | -0.593 | 0.000 | 1.457 | 4.088 | 0.000 | 50.0% | — |
| capped:2025-07-04 | Decision-time threshold | -0.292 | -1.040 | -0.512 | 0.081 | 1.638 | 1.611 | 0.000 | 59.3% | — |
| capped:2025-07-04 | Decision-time self-consumption | -0.292 | -1.040 | -0.512 | 0.081 | 1.638 | 1.611 | 0.000 | 59.3% | — |
| capped:2025-07-04 | Night-masked solar persistence MPC | 0.349 | -0.527 | -0.555 | 0.038 | 1.458 | 4.233 | 0.000 | 49.5% | — |
| capped:2025-07-04 | Clear-sky-adjusted MPC | 0.572 | -0.343 | -0.528 | 0.065 | 1.256 | 4.820 | 0.000 | 46.7% | — |
| capped:2025-07-04 | Solar XGBoost MPC | 0.314 | -0.521 | -0.606 | -0.012 | 0.969 | 4.148 | 0.000 | 48.5% | — |
| capped:2025-07-04 | Tuning-selected solar hybrid MPC | 0.336 | -0.533 | -0.533 | 0.060 | 1.279 | 3.917 | 0.000 | 50.0% | — |
| capped:2025-07-04 | Offline solar oracle MPC | 0.395 | -0.478 | -0.496 | 0.097 | 1.207 | 3.933 | 0.000 | 49.7% | — |
| capped:2025-09-20 | Original solar persistence MPC | -0.901 | -1.454 | -0.186 | 0.000 | 2.099 | 22.093 | 1.688 | 72.3% | — |
| capped:2025-09-20 | Decision-time threshold | -0.636 | -1.254 | 0.015 | 0.201 | 1.003 | 20.959 | 1.589 | 72.3% | — |
| capped:2025-09-20 | Decision-time self-consumption | -0.636 | -1.254 | 0.015 | 0.201 | 1.003 | 20.959 | 1.589 | 72.3% | — |
| capped:2025-09-20 | Night-masked solar persistence MPC | -0.898 | -1.453 | -0.191 | -0.005 | 2.103 | 22.033 | 1.781 | 72.1% | — |
| capped:2025-09-20 | Clear-sky-adjusted MPC | -0.596 | -1.356 | -0.279 | -0.093 | 1.886 | 23.699 | 0.483 | 68.9% | — |
| capped:2025-09-20 | Solar XGBoost MPC | -0.457 | -1.306 | -0.236 | -0.050 | 1.931 | 23.873 | 0.199 | 68.8% | — |
| capped:2025-09-20 | Tuning-selected solar hybrid MPC | -0.526 | -1.319 | -0.241 | -0.055 | 1.882 | 23.898 | 0.199 | 68.9% | — |
| capped:2025-09-20 | Offline solar oracle MPC | -0.594 | -1.365 | -0.118 | 0.068 | 1.967 | 22.684 | 0.619 | 71.9% | — |
| capped:2025-11-26 | Original solar persistence MPC | 1.287 | 0.596 | 1.674 | 0.000 | 5.171 | 21.201 | 0.484 | 68.9% | 0.00 |
| capped:2025-11-26 | Decision-time threshold | 1.420 | 0.696 | 1.607 | -0.067 | 1.230 | 18.244 | 0.355 | 66.0% | -0.10 |
| capped:2025-11-26 | Decision-time self-consumption | -1.239 | -1.931 | -1.021 | -2.694 | 1.271 | 17.925 | 0.783 | 66.0% | -4.20 |
| capped:2025-11-26 | Night-masked solar persistence MPC | 1.346 | 0.654 | 1.731 | 0.058 | 5.055 | 21.082 | 0.484 | 68.9% | 0.09 |
| capped:2025-11-26 | Clear-sky-adjusted MPC | 1.487 | 0.764 | 1.713 | 0.040 | 5.162 | 21.837 | 0.484 | 66.7% | 0.06 |
| capped:2025-11-26 | Solar XGBoost MPC | 1.988 | 1.210 | 2.117 | 0.444 | 5.255 | 22.095 | 0.433 | 65.9% | 0.69 |
| capped:2025-11-26 | Tuning-selected solar hybrid MPC | 1.586 | 0.826 | 1.775 | 0.102 | 5.048 | 21.650 | 0.476 | 66.7% | 0.16 |
| capped:2025-11-26 | Offline solar oracle MPC | 2.019 | 1.238 | 2.316 | 0.642 | 4.929 | 20.979 | 0.268 | 68.9% | 1.00 |
| observed:2025-07-04 | Original solar persistence MPC | 0.274 | -0.595 | -0.593 | 0.000 | 1.457 | 4.088 | 0.000 | 50.0% | — |
| observed:2025-07-04 | Decision-time threshold | -0.292 | -1.040 | -0.512 | 0.081 | 1.638 | 1.611 | 0.000 | 59.3% | — |
| observed:2025-07-04 | Decision-time self-consumption | -0.292 | -1.040 | -0.512 | 0.081 | 1.638 | 1.611 | 0.000 | 59.3% | — |
| observed:2025-07-04 | Night-masked solar persistence MPC | 0.349 | -0.527 | -0.555 | 0.038 | 1.458 | 4.233 | 0.000 | 49.5% | — |
| observed:2025-07-04 | Clear-sky-adjusted MPC | 0.572 | -0.343 | -0.528 | 0.065 | 1.256 | 4.820 | 0.000 | 46.7% | — |
| observed:2025-07-04 | Solar XGBoost MPC | 0.314 | -0.521 | -0.606 | -0.012 | 0.969 | 4.148 | 0.000 | 48.5% | — |
| observed:2025-07-04 | Tuning-selected solar hybrid MPC | 0.336 | -0.533 | -0.533 | 0.060 | 1.279 | 3.917 | 0.000 | 50.0% | — |
| observed:2025-07-04 | Offline solar oracle MPC | 0.395 | -0.478 | -0.496 | 0.097 | 1.207 | 3.933 | 0.000 | 49.7% | — |
| observed:2025-09-20 | Original solar persistence MPC | -0.901 | -1.454 | -0.186 | 0.000 | 2.099 | 22.093 | 1.688 | 72.3% | — |
| observed:2025-09-20 | Decision-time threshold | -0.636 | -1.254 | 0.015 | 0.201 | 1.003 | 20.959 | 1.589 | 72.3% | — |
| observed:2025-09-20 | Decision-time self-consumption | -0.636 | -1.254 | 0.015 | 0.201 | 1.003 | 20.959 | 1.589 | 72.3% | — |
| observed:2025-09-20 | Night-masked solar persistence MPC | -0.898 | -1.453 | -0.191 | -0.005 | 2.103 | 22.033 | 1.781 | 72.1% | — |
| observed:2025-09-20 | Clear-sky-adjusted MPC | -0.596 | -1.356 | -0.279 | -0.093 | 1.886 | 23.699 | 0.483 | 68.9% | — |
| observed:2025-09-20 | Solar XGBoost MPC | -0.457 | -1.306 | -0.236 | -0.050 | 1.931 | 23.873 | 0.199 | 68.8% | — |
| observed:2025-09-20 | Tuning-selected solar hybrid MPC | -0.526 | -1.319 | -0.241 | -0.055 | 1.882 | 23.898 | 0.199 | 68.9% | — |
| observed:2025-09-20 | Offline solar oracle MPC | -0.594 | -1.365 | -0.118 | 0.068 | 1.967 | 22.684 | 0.619 | 71.9% | — |
| observed:2025-11-26 | Original solar persistence MPC | 32.422 | 31.773 | 33.020 | 0.000 | 4.712 | 20.081 | 0.302 | 71.9% | 0.00 |
| observed:2025-11-26 | Decision-time threshold | 33.420 | 32.696 | 33.607 | 0.587 | 1.230 | 18.244 | 0.355 | 66.0% | 0.67 |
| observed:2025-11-26 | Decision-time self-consumption | -1.138 | -1.830 | -0.920 | -33.939 | 1.271 | 17.925 | 0.783 | 66.0% | -38.90 |
| observed:2025-11-26 | Night-masked solar persistence MPC | 32.435 | 31.786 | 33.036 | 0.017 | 4.698 | 19.943 | 0.402 | 71.9% | 0.02 |
| observed:2025-11-26 | Clear-sky-adjusted MPC | 32.704 | 32.001 | 33.029 | 0.010 | 4.844 | 21.306 | 0.302 | 68.0% | 0.01 |
| observed:2025-11-26 | Solar XGBoost MPC | 32.572 | 31.884 | 33.015 | -0.004 | 4.681 | 20.643 | 0.260 | 69.8% | -0.01 |
| observed:2025-11-26 | Tuning-selected solar hybrid MPC | 32.704 | 32.001 | 33.029 | 0.010 | 4.844 | 21.306 | 0.302 | 68.0% | 0.01 |
| observed:2025-11-26 | Offline solar oracle MPC | 33.329 | 32.660 | 33.892 | 0.872 | 4.740 | 20.187 | 0.260 | 71.6% | 1.00 |

## Matched solar forecast errors inside each episode

Only targets **inside** each episode are scored; near the end the available forecast window shortens. These rows are not directly comparable with the full-horizon 2025 solar leaderboard. The 48-hour windows and three days have overlapping forecast targets, so pair counts are not independent samples.

| Episode | Solar input | Available pairs | MAE kW | First hour MAE | Later hours MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| 2025-02-10 | Clear-sky-adjusted MPC | 72,648 | 0.521 | 0.114 | 0.564 |
| 2025-02-10 | Tuning-selected solar hybrid MPC | 72,648 | 0.542 | 0.114 | 0.587 |
| 2025-02-10 | Offline solar oracle MPC | 72,648 | 0.000 | 0.000 | 0.000 |
| 2025-02-10 | Night-masked solar persistence MPC | 72,648 | 1.520 | 0.250 | 1.652 |
| 2025-02-10 | Original solar persistence MPC | 72,648 | 2.117 | 0.256 | 2.310 |
| 2025-02-10 | Solar XGBoost MPC | 72,648 | 0.547 | 0.162 | 0.587 |
| 2025-02-20 | Clear-sky-adjusted MPC | 72,648 | 0.635 | 0.113 | 0.689 |
| 2025-02-20 | Tuning-selected solar hybrid MPC | 72,648 | 0.536 | 0.113 | 0.580 |
| 2025-02-20 | Offline solar oracle MPC | 72,648 | 0.000 | 0.000 | 0.000 |
| 2025-02-20 | Night-masked solar persistence MPC | 72,648 | 1.111 | 0.192 | 1.206 |
| 2025-02-20 | Original solar persistence MPC | 72,648 | 1.579 | 0.193 | 1.724 |
| 2025-02-20 | Solar XGBoost MPC | 72,648 | 0.540 | 0.180 | 0.577 |
| 2025-05-21 | Clear-sky-adjusted MPC | 72,648 | 0.616 | 0.050 | 0.675 |
| 2025-05-21 | Tuning-selected solar hybrid MPC | 72,648 | 0.551 | 0.050 | 0.603 |
| 2025-05-21 | Offline solar oracle MPC | 72,648 | 0.000 | 0.000 | 0.000 |
| 2025-05-21 | Night-masked solar persistence MPC | 72,648 | 0.177 | 0.045 | 0.191 |
| 2025-05-21 | Original solar persistence MPC | 72,648 | 0.297 | 0.047 | 0.323 |
| 2025-05-21 | Solar XGBoost MPC | 72,648 | 0.599 | 0.291 | 0.631 |
| 2025-08-08 | Clear-sky-adjusted MPC | 72,648 | 0.420 | 0.060 | 0.457 |
| 2025-08-08 | Tuning-selected solar hybrid MPC | 72,648 | 0.235 | 0.060 | 0.253 |
| 2025-08-08 | Offline solar oracle MPC | 72,648 | 0.000 | 0.000 | 0.000 |
| 2025-08-08 | Night-masked solar persistence MPC | 72,648 | 0.694 | 0.136 | 0.752 |
| 2025-08-08 | Original solar persistence MPC | 72,648 | 1.175 | 0.148 | 1.282 |
| 2025-08-08 | Solar XGBoost MPC | 72,648 | 0.232 | 0.089 | 0.247 |
| 2025-10-11 | Clear-sky-adjusted MPC | 72,648 | 0.426 | 0.071 | 0.463 |
| 2025-10-11 | Tuning-selected solar hybrid MPC | 72,648 | 0.420 | 0.071 | 0.457 |
| 2025-10-11 | Offline solar oracle MPC | 72,648 | 0.000 | 0.000 | 0.000 |
| 2025-10-11 | Night-masked solar persistence MPC | 72,648 | 2.207 | 0.357 | 2.399 |
| 2025-10-11 | Original solar persistence MPC | 72,648 | 3.290 | 0.365 | 3.595 |
| 2025-10-11 | Solar XGBoost MPC | 72,648 | 0.435 | 0.150 | 0.465 |
| capped:2025-07-04 | Clear-sky-adjusted MPC | 31,176 | 0.031 | 0.014 | 0.033 |
| capped:2025-07-04 | Tuning-selected solar hybrid MPC | 31,176 | 0.155 | 0.014 | 0.172 |
| capped:2025-07-04 | Offline solar oracle MPC | 31,176 | 0.000 | 0.000 | 0.000 |
| capped:2025-07-04 | Night-masked solar persistence MPC | 31,176 | 1.130 | 0.190 | 1.245 |
| capped:2025-07-04 | Original solar persistence MPC | 31,176 | 1.880 | 0.199 | 2.085 |
| capped:2025-07-04 | Solar XGBoost MPC | 31,176 | 0.171 | 0.073 | 0.183 |
| capped:2025-09-20 | Clear-sky-adjusted MPC | 31,176 | 0.206 | 0.035 | 0.227 |
| capped:2025-09-20 | Tuning-selected solar hybrid MPC | 31,176 | 0.131 | 0.035 | 0.142 |
| capped:2025-09-20 | Offline solar oracle MPC | 31,176 | 0.000 | 0.000 | 0.000 |
| capped:2025-09-20 | Night-masked solar persistence MPC | 31,176 | 2.103 | 0.318 | 2.321 |
| capped:2025-09-20 | Original solar persistence MPC | 31,176 | 3.278 | 0.326 | 3.638 |
| capped:2025-09-20 | Solar XGBoost MPC | 31,176 | 0.130 | 0.052 | 0.139 |
| capped:2025-11-26 | Clear-sky-adjusted MPC | 31,176 | 0.541 | 0.225 | 0.580 |
| capped:2025-11-26 | Tuning-selected solar hybrid MPC | 31,176 | 0.475 | 0.225 | 0.506 |
| capped:2025-11-26 | Offline solar oracle MPC | 31,176 | 0.000 | 0.000 | 0.000 |
| capped:2025-11-26 | Night-masked solar persistence MPC | 31,176 | 2.540 | 0.443 | 2.796 |
| capped:2025-11-26 | Original solar persistence MPC | 31,176 | 3.456 | 0.448 | 3.823 |
| capped:2025-11-26 | Solar XGBoost MPC | 31,176 | 0.489 | 0.305 | 0.512 |
| observed:2025-07-04 | Clear-sky-adjusted MPC | 31,176 | 0.031 | 0.014 | 0.033 |
| observed:2025-07-04 | Tuning-selected solar hybrid MPC | 31,176 | 0.155 | 0.014 | 0.172 |
| observed:2025-07-04 | Offline solar oracle MPC | 31,176 | 0.000 | 0.000 | 0.000 |
| observed:2025-07-04 | Night-masked solar persistence MPC | 31,176 | 1.130 | 0.190 | 1.245 |
| observed:2025-07-04 | Original solar persistence MPC | 31,176 | 1.880 | 0.199 | 2.085 |
| observed:2025-07-04 | Solar XGBoost MPC | 31,176 | 0.171 | 0.073 | 0.183 |
| observed:2025-09-20 | Clear-sky-adjusted MPC | 31,176 | 0.206 | 0.035 | 0.227 |
| observed:2025-09-20 | Tuning-selected solar hybrid MPC | 31,176 | 0.131 | 0.035 | 0.142 |
| observed:2025-09-20 | Offline solar oracle MPC | 31,176 | 0.000 | 0.000 | 0.000 |
| observed:2025-09-20 | Night-masked solar persistence MPC | 31,176 | 2.103 | 0.318 | 2.321 |
| observed:2025-09-20 | Original solar persistence MPC | 31,176 | 3.278 | 0.326 | 3.638 |
| observed:2025-09-20 | Solar XGBoost MPC | 31,176 | 0.130 | 0.052 | 0.139 |
| observed:2025-11-26 | Clear-sky-adjusted MPC | 31,176 | 0.541 | 0.225 | 0.580 |
| observed:2025-11-26 | Tuning-selected solar hybrid MPC | 31,176 | 0.475 | 0.225 | 0.506 |
| observed:2025-11-26 | Offline solar oracle MPC | 31,176 | 0.000 | 0.000 | 0.000 |
| observed:2025-11-26 | Night-masked solar persistence MPC | 31,176 | 2.540 | 0.443 | 2.796 |
| observed:2025-11-26 | Original solar persistence MPC | 31,176 | 3.456 | 0.448 | 3.823 |
| observed:2025-11-26 | Solar XGBoost MPC | 31,176 | 0.489 | 0.305 | 0.512 |

## Same-state first-action checks

All rows at a given decision start from the **original persistence MPC's SOC**. That is the current fixed-$0.15 controller path, so it can differ from the older $0.20 bottleneck example's SOC and immediate opportunity. Price and load predictions and current-interval settlement are held fixed; only the solar trajectory changes. Immediate reward changes are physical one-step counterfactuals, not the full-episode gain.

| Decision | Before SOC | Solar input | Predicted +0 / actual kW | Requested / executed kW | Immediate net AUD | Import / export / curtail kWh | Available-horizon solar MAE kW |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| capped:2025-09-20 18:45 | 93.1% | Clear-sky-adjusted MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| capped:2025-09-20 18:45 | 93.1% | Tuning-selected solar hybrid MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| capped:2025-09-20 18:45 | 93.1% | Offline solar oracle MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| capped:2025-09-20 18:45 | 93.1% | Night-masked solar persistence MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| capped:2025-09-20 18:45 | 93.1% | Original solar persistence MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| capped:2025-09-20 18:45 | 93.1% | Solar XGBoost MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| capped:2025-11-26 12:00 | 83.9% | Clear-sky-adjusted MPC | 7.91/6.52 | 0.00/0.00 | 0.4101 | 0.000/0.376/0.000 | 0.352 |
| capped:2025-11-26 12:00 | 83.9% | Tuning-selected solar hybrid MPC | 7.91/6.52 | 0.00/0.00 | 0.4101 | 0.000/0.376/0.000 | 0.454 |
| capped:2025-11-26 12:00 | 83.9% | Offline solar oracle MPC | 6.52/6.52 | -5.00/-0.48 | 0.4521 | 0.000/0.417/0.000 | 0.000 |
| capped:2025-11-26 12:00 | 83.9% | Night-masked solar persistence MPC | 7.54/6.52 | 0.00/0.00 | 0.4101 | 0.000/0.376/0.000 | 2.103 |
| capped:2025-11-26 12:00 | 83.9% | Original solar persistence MPC | 7.54/6.52 | 0.00/0.00 | 0.4101 | 0.000/0.376/0.000 | 4.618 |
| capped:2025-11-26 12:00 | 83.9% | Solar XGBoost MPC | 7.78/6.52 | 0.00/0.00 | 0.4101 | 0.000/0.376/0.000 | 0.435 |
| observed:2025-09-20 18:45 | 93.1% | Clear-sky-adjusted MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| observed:2025-09-20 18:45 | 93.1% | Tuning-selected solar hybrid MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| observed:2025-09-20 18:45 | 93.1% | Offline solar oracle MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| observed:2025-09-20 18:45 | 93.1% | Night-masked solar persistence MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| observed:2025-09-20 18:45 | 93.1% | Original solar persistence MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| observed:2025-09-20 18:45 | 93.1% | Solar XGBoost MPC | 0.00/0.00 | -1.76/-1.76 | -0.0097 | 0.009/0.000/0.000 | 0.000 |
| observed:2025-11-26 12:00 | 88.7% | Clear-sky-adjusted MPC | 7.91/6.52 | 0.00/0.00 | 7.6342 | 0.000/0.376/0.000 | 0.352 |
| observed:2025-11-26 12:00 | 88.7% | Tuning-selected solar hybrid MPC | 7.91/6.52 | 0.00/0.00 | 7.6342 | 0.000/0.376/0.000 | 0.454 |
| observed:2025-11-26 12:00 | 88.7% | Offline solar oracle MPC | 6.52/6.52 | -5.00/-0.48 | 8.4521 | 0.000/0.417/0.000 | 0.000 |
| observed:2025-11-26 12:00 | 88.7% | Night-masked solar persistence MPC | 7.54/6.52 | 0.00/0.00 | 7.6342 | 0.000/0.376/0.000 | 2.103 |
| observed:2025-11-26 12:00 | 88.7% | Original solar persistence MPC | 7.54/6.52 | 0.00/0.00 | 7.6342 | 0.000/0.376/0.000 | 4.618 |
| observed:2025-11-26 12:00 | 88.7% | Solar XGBoost MPC | 7.78/6.52 | 0.00/0.00 | 7.6342 | 0.000/0.376/0.000 | 0.435 |

## One-step missed export headroom in November's spike intervals

For each original-wholesale >$1.10/kWh interval, this holds the policy's starting battery energy fixed and tries its maximum discharge request. It counts only extra export with positive **immediate** net reward. It does not subtract the future value of depleted battery energy, so it is an opportunity diagnostic rather than achievable episode profit.

| Scenario | Policy | Intervals with profitable extra export | Extra export kWh | One-step net gain AUD |
| --- | --- | ---: | ---: | ---: |
| observed | Original solar persistence MPC | 1 | 0.040 | 0.818 |
| observed | Decision-time threshold | 0 | 0.000 | 0.000 |
| observed | Decision-time self-consumption | 4 | 1.619 | 33.711 |
| observed | Night-masked solar persistence MPC | 1 | 0.040 | 0.818 |
| observed | Clear-sky-adjusted MPC | 1 | 0.040 | 0.818 |
| observed | Solar XGBoost MPC | 1 | 0.040 | 0.818 |
| observed | Tuning-selected solar hybrid MPC | 1 | 0.040 | 0.818 |
| observed | Offline solar oracle MPC | 0 | 0.000 | 0.000 |
| capped | Original solar persistence MPC | 1 | 0.040 | 0.042 |
| capped | Decision-time threshold | 0 | 0.000 | 0.000 |
| capped | Decision-time self-consumption | 4 | 1.619 | 1.812 |
| capped | Night-masked solar persistence MPC | 1 | 0.040 | 0.042 |
| capped | Clear-sky-adjusted MPC | 1 | 0.040 | 0.042 |
| capped | Solar XGBoost MPC | 1 | 0.040 | 0.042 |
| capped | Tuning-selected solar hybrid MPC | 1 | 0.040 | 0.042 |
| capped | Offline solar oracle MPC | 0 | 0.000 | 0.000 |

### Measured mechanisms in this checkpoint

On the two reused 48-hour windows, original persistence earns **$-5.234 adjusted**, while clear-sky, XGBoost and the frozen hybrid earn **$-5.995 / $-6.142 / $-6.012**. The oracle is only **$-5.146**, a $0.088 difference; the prespecified $0.10 opportunity-capture denominator is not met. XGBoost grid imports rise from 8.476 to 11.675 kWh, including additional grid draw from charging of 4.671 versus 1.353 kWh. It also uses more battery throughput and wear. These are observed path differences, not a claim that one forecast error alone caused them.

In the October high-solar window, clear-sky/XGBoost/hybrid curtailment is 1.823/1.695/1.565 kWh versus 1.946 kWh for original persistence. Less curtailment and more 06:00 capacity headroom did not offset the import, wear and ending-energy effects on adjusted reward. Across these groups, zero-solar incremental grid charging is 0.000 kWh for original and 0.000 kWh for XGBoost; this sample does not demonstrate extra overnight grid charging from the solar model.

At 20 September 18:45, the current fixed-$0.15 original controller starts at 93.1% SOC and every solar input requests -1.76 kW. Solar is zero then, so this is not the old fixed-$0.20 hold/import case. At 26 November 12:00, realised proxy solar is 6.52 kW, versus original/clear/XGBoost +0 forecasts of 7.54/7.91/7.78 kW. All practical policies hold at the common starting SOC, while the solar oracle requests full discharge. Its immediate realised net is higher by $0.818; this one-step gain excludes the later value of battery energy.

Across the original observed three days, the spike-tagged interval net is $32.992 for original and $32.992 for XGBoost. XGBoost changes ordinary-interval net by $0.332, but its lower terminal-adjusted result shows that net interval cash alone does not settle the comparison. Under capped prices, XGBoost captures 47.3% of the positive oracle gain on the three original days. The capped episode is a counterfactual, not a retailer tariff estimate.


## Interpretation and limits

The report's financial rankings are outcomes of the frozen controller on these development episodes, not proof of general improvement. Forecast MAE and battery reward weight errors differently: a solar error matters most when it changes an actionable import/export or charging decision at a relevant price. Same-state checks above isolate the first action, while episode traces include subsequent SOC feedback and replanning. The oracle knows future modeled solar inside the episode but retains the same finite-horizon, action-bin and terminal approximations as practical MPC. It is not a certified whole-episode optimum or a guaranteed reward upper bound. In the May low-solar window it earns −$10.690 adjusted versus −$10.668 for original persistence; thus the fixed design's phrase 'information bound' must be read as a non-deployable input diagnostic, not a formal mathematical bound.

Zero-solar grid charging is incremental import caused by executed charging in intervals where the proxy solar output is ≤0.01 kW; it does not identify astronomical night exactly. Mean 06:00 free battery capacity shows whether a policy left physical space for later solar; it does not reveal the planner's intent. Physically displaceable held imports are immediate full-discharge counterfactuals, not proven net gains after wear and future energy value. Solar self-consumption is the simulator's one-bus attribution convention. The modeled output repeats each ERA5 hourly mean over twelve five-minute intervals. Thus these scores do not validate actual panel telemetry, five-minute cloud ramps, true retailer tariffs or household profit. The current controller's one-survivor-within-bin weakness remains open for future algorithmic research; no MPC optimizer setting was changed.

Plots are saved under `plots/forecasting/solar_mpc_v1/`; the JSON checkpoint contains full policy traces, input hashes, fallback counts, forecast errors and per-policy runtime. No price or solar model was retrained.
