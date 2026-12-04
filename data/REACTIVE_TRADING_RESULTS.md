# Causal reactive trading: development results

[Fixed experiment design](REACTIVE_TRADING_EXPERIMENT_SPEC.md). All financial figures are simulated with historical NSW spot, modeled solar/load and a hypothetical spot-linked household tariff. February/May alone selected the reactive rule; August/November are reused development evaluation, and 26 November is a previously studied spike diagnostic. The held-out summer period was not accessed.

## Controller decision

The combined price-hybrid/solar-hybrid/demand-XGBoost MPC is the user-approved provisional simulation controller. The original persistence MPC remains a frozen benchmark. The prespecified reactive candidate was **immediate**; the promotion gate **was not met**. Zero additional price delay means the most recent completed five-minute reading is available at the next interval start. One/two additional delays mean the price is 10/15 minutes old. Solar/load remain the latest completed readings. No within-interval reaction or actual publication timestamp is represented.

## Matched 14-day natural operation

Each row is one continuous 4,032-interval simulation from 15 kWh. Cash = receipts − import expense; net = cash − modeled wear. The adjusted value additionally prices ending energy and is secondary. All monetary units are AUD.

### FEB (tuning)

| Policy | Receipts | Import expense | Cash | Net | Adjusted | Imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear | End kWh | Min SOC % | Ordinary net | Spike net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision_self | 21.600 | 5.023 | 16.577 | 8.144 | 9.350 | 15.929 | 266.279 | 23.558 | 362.216 | 8.433 | 21.346 | 29.675 | 4.574 | 3.570 |
| decision_threshold | 37.576 | 4.535 | 33.040 | 23.807 | 25.012 | 16.257 | 268.400 | 20.033 | 395.986 | 9.234 | 21.346 | 29.675 | 8.123 | 15.683 |
| original | 52.718 | 8.385 | 44.333 | 33.330 | 34.536 | 27.692 | 285.190 | 10.857 | 470.562 | 11.003 | 21.346 | 20.000 | 15.130 | 18.200 |
| combined | 53.520 | 5.687 | 47.833 | 35.583 | 36.132 | 18.434 | 282.110 | 5.619 | 519.532 | 12.250 | 17.893 | 20.000 | 17.408 | 18.175 |
| reactive +0m | 53.520 | 5.687 | 47.833 | 35.583 | 36.132 | 18.434 | 282.110 | 5.619 | 519.532 | 12.250 | 17.893 | 20.000 | 17.408 | 18.175 |
| reactive +5m | 54.047 | 6.329 | 47.718 | 35.429 | 35.978 | 20.436 | 284.083 | 5.562 | 521.195 | 12.290 | 17.893 | 20.000 | 17.254 | 18.175 |
| reactive +10m | 53.940 | 6.282 | 47.658 | 35.317 | 35.867 | 20.286 | 283.782 | 5.602 | 523.353 | 12.341 | 17.893 | 20.000 | 17.142 | 18.175 |

| Extra delay | Requested overrides | High-price signals absent at current expensive intervals | High-signal reserve/headroom limits | Immediate net regret events | Natural wall s | Measured mean decision ms | Reused baseline decisions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 min | 1 | 18 | 26 | 0 | 0.038 | 0.003 | 4032 |
| 5 min | 9 | 26 | 26 | 2 | 178.284 | 44.199 | 2487 |
| 10 min | 13 | 29 | 26 | 3 | 194.850 | 48.309 | 2761 |

[SOC, action and cumulative net plot](../plots/reactive_trading_v1/episode_feb.png)

### MAY (tuning)

| Policy | Receipts | Import expense | Cash | Net | Adjusted | Imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear | End kWh | Min SOC % | Ordinary net | Spike net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision_self | 2.274 | 6.857 | -4.583 | -14.871 | -14.787 | 22.435 | 35.495 | 0.000 | 434.210 | 10.288 | 15.439 | 20.000 | -14.547 | -0.324 |
| decision_threshold | 53.166 | 7.288 | 45.878 | 35.292 | 34.180 | 27.377 | 46.412 | 0.000 | 440.184 | 10.587 | 9.151 | 20.000 | -11.337 | 46.629 |
| original | 57.360 | 10.564 | 46.796 | 35.839 | 34.583 | 39.985 | 59.023 | 0.000 | 454.980 | 10.957 | 8.389 | 20.000 | -10.789 | 46.629 |
| combined | 57.742 | 9.241 | 48.501 | 37.456 | 36.190 | 34.271 | 53.172 | 0.000 | 458.665 | 11.045 | 8.336 | 20.000 | -9.215 | 46.671 |
| reactive +0m | 57.742 | 9.241 | 48.501 | 37.456 | 36.190 | 34.271 | 53.172 | 0.000 | 458.665 | 11.045 | 8.336 | 20.000 | -9.215 | 46.671 |
| reactive +5m | 58.021 | 9.400 | 48.621 | 37.543 | 36.145 | 34.813 | 54.371 | 0.000 | 459.322 | 11.078 | 7.645 | 20.000 | -9.128 | 46.671 |
| reactive +10m | 58.139 | 9.488 | 48.651 | 37.559 | 36.103 | 35.074 | 54.923 | 0.000 | 459.613 | 11.093 | 7.338 | 20.000 | -9.112 | 46.671 |

| Extra delay | Requested overrides | High-price signals absent at current expensive intervals | High-signal reserve/headroom limits | Immediate net regret events | Natural wall s | Measured mean decision ms | Reused baseline decisions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 min | 0 | 4 | 0 | 0 | 0.044 | 0.004 | 4032 |
| 5 min | 4 | 6 | 0 | 0 | 54.588 | 13.529 | 3639 |
| 10 min | 6 | 8 | 0 | 0 | 53.789 | 13.330 | 3640 |

[SOC, action and cumulative net plot](../plots/reactive_trading_v1/episode_may.png)

### AUG (reused development)

| Policy | Receipts | Import expense | Cash | Net | Adjusted | Imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear | End kWh | Min SOC % | Ordinary net | Spike net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision_self | 2.132 | 19.862 | -17.730 | -25.570 | -25.727 | 73.135 | 33.659 | 0.000 | 329.665 | 7.840 | 14.174 | 20.000 | -25.570 | 0.000 |
| decision_threshold | 4.769 | 21.959 | -17.190 | -25.029 | -25.186 | 80.938 | 41.465 | 0.000 | 329.599 | 7.838 | 14.174 | 20.000 | -25.029 | 0.000 |
| original | 10.679 | 24.915 | -14.237 | -23.259 | -24.969 | 93.361 | 59.933 | 0.000 | 370.928 | 9.023 | 6.000 | 20.000 | -23.259 | 0.000 |
| combined | 12.405 | 24.601 | -12.196 | -21.999 | -23.664 | 95.539 | 60.179 | 0.000 | 404.065 | 9.803 | 6.235 | 20.000 | -21.999 | 0.000 |
| reactive +0m | 13.149 | 25.357 | -12.208 | -22.011 | -23.676 | 97.755 | 62.395 | 0.000 | 404.065 | 9.803 | 6.235 | 20.000 | -22.011 | 0.000 |
| reactive +5m | 13.000 | 25.327 | -12.326 | -22.127 | -23.792 | 97.744 | 62.388 | 0.000 | 403.978 | 9.801 | 6.235 | 20.000 | -22.127 | 0.000 |
| reactive +10m | 13.088 | 25.412 | -12.324 | -22.138 | -23.804 | 98.165 | 62.779 | 0.000 | 404.562 | 9.815 | 6.235 | 20.000 | -22.138 | 0.000 |

| Extra delay | Requested overrides | High-price signals absent at current expensive intervals | High-signal reserve/headroom limits | Immediate net regret events | Natural wall s | Measured mean decision ms | Reused baseline decisions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 min | 8 | 9 | 8 | 0 | 26.905 | 6.661 | 3869 |
| 5 min | 8 | 14 | 8 | 0 | 46.420 | 11.501 | 3754 |
| 10 min | 11 | 18 | 8 | 0 | 65.885 | 16.327 | 3628 |

[SOC, action and cumulative net plot](../plots/reactive_trading_v1/episode_aug.png)

### NOV (reused development)

| Policy | Receipts | Import expense | Cash | Net | Adjusted | Imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear | End kWh | Min SOC % | Ordinary net | Spike net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision_self | -3.900 | 3.746 | -7.646 | -15.283 | -13.627 | 13.831 | 402.509 | 82.450 | 331.143 | 7.637 | 23.717 | 33.849 | -15.283 | 0.000 |
| decision_threshold | -2.954 | 3.731 | -6.685 | -14.549 | -12.892 | 13.849 | 403.543 | 80.944 | 340.709 | 7.864 | 23.717 | 33.849 | -14.549 | 0.000 |
| original | 0.653 | 3.782 | -3.129 | -11.710 | -10.054 | 14.721 | 430.111 | 53.697 | 370.966 | 8.581 | 23.717 | 28.087 | -11.710 | 0.000 |
| combined | 11.254 | 2.829 | 8.425 | -4.478 | -2.860 | 11.378 | 435.400 | 35.942 | 552.937 | 12.902 | 23.513 | 20.000 | -4.478 | 0.000 |
| reactive +0m | 11.254 | 2.829 | 8.425 | -4.478 | -2.860 | 11.378 | 435.400 | 35.942 | 552.937 | 12.902 | 23.513 | 20.000 | -4.478 | 0.000 |
| reactive +5m | 11.355 | 2.730 | 8.625 | -4.292 | -2.674 | 11.091 | 435.110 | 35.913 | 553.561 | 12.917 | 23.513 | 20.000 | -4.292 | 0.000 |
| reactive +10m | 11.392 | 2.856 | 8.537 | -4.367 | -2.750 | 11.437 | 435.385 | 36.012 | 553.004 | 12.904 | 23.513 | 20.000 | -4.367 | 0.000 |

| Extra delay | Requested overrides | High-price signals absent at current expensive intervals | High-signal reserve/headroom limits | Immediate net regret events | Natural wall s | Measured mean decision ms | Reused baseline decisions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 min | 0 | 12 | 2 | 0 | 0.058 | 0.005 | 4032 |
| 5 min | 5 | 8 | 2 | 1 | 97.574 | 24.184 | 3417 |
| 10 min | 3 | 10 | 2 | 1 | 77.973 | 19.323 | 3567 |

[SOC, action and cumulative net plot](../plots/reactive_trading_v1/episode_nov.png)

## Aggregated incremental outcome versus combined MPC

| Group | Extra price delay | Cash Δ vs combined | Net Δ vs combined | Cash Δ vs threshold | Net Δ vs threshold | Ordinary net Δ vs combined | 16-day equal-energy cash Δ vs combined | 16-day equal-energy net Δ vs combined | Requested overrides | Immediate net regret events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuning | 0 min | 0.000 | 0.000 | 17.416 | 13.940 | 0.000 | 0.000 | 0.000 | 1 | 0 |
| Tuning | 5 min | 0.005 | -0.067 | 17.420 | 13.873 | -0.067 | -0.206 | -0.278 | 13 | 2 |
| Tuning | 10 min | -0.025 | -0.163 | 17.391 | 13.777 | -0.163 | -0.328 | -0.466 | 19 | 3 |
| Reused development | 0 min | -0.012 | -0.012 | 20.092 | 13.089 | -0.012 | -0.012 | -0.012 | 8 | 0 |
| Reused development | 5 min | 0.070 | 0.058 | 20.175 | 13.158 | 0.058 | 0.070 | 0.058 | 13 | 1 |
| Reused development | 10 min | -0.016 | -0.029 | 20.089 | 13.072 | -0.029 | -0.016 | -0.029 | 14 | 1 |

[Delay sensitivity plot](../plots/reactive_trading_v1/delay_financial_effect.png)

Requested overrides count decisions where the proxy selected a different physically feasible *proxy* action. The simulator may clip both requests to the same actual action. Immediate regret compares the selected action against the MPC request at the same actual starting SOC and hidden current interval only; it does not capture future energy effects or prove an unnecessary action. The ordinary/spike split labels settlement intervals by original spot >$1.10/kWh and cannot attribute later SOC consequences to the initiating event. Current-price and immediate-regret diagnostics are computed offline *after* simulation; neither is passed to the reactive controller.

A current expensive interval with no high-price signal is a **potential missed signal**, not a proven tradable opportunity: the price was hidden then, and battery reserve or export headroom may prevent a profitable discharge.

## Previously studied 26 November spike day

Observed and capped forecasts use matching historical price features and matching settlement; solar/load and frozen model weights are the same. This day was not used for selection.

| Scenario | Policy | Cash | Net | Adjusted | End kWh | Requested overrides |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| observed | decision_self | -1.138 | -1.830 | -0.920 | 19.792 | — |
| observed | decision_threshold | 33.420 | 32.696 | 33.607 | 19.792 | — |
| observed | original | 32.422 | 31.773 | 33.020 | 21.560 | — |
| observed | combined | 33.370 | 32.557 | 33.096 | 17.835 | — |
| observed | reactive +0m | 33.339 | 32.526 | 33.095 | 17.995 | 2 |
| observed | reactive +5m | 33.678 | 32.861 | 33.430 | 17.995 | 6 |
| observed | reactive +10m | 33.368 | 32.572 | 33.225 | 18.434 | 4 |
| capped | decision_self | -1.239 | -1.931 | -1.021 | 19.792 | — |
| capped | decision_threshold | 1.420 | 0.696 | 1.607 | 19.792 | — |
| capped | original | 1.287 | 0.596 | 1.674 | 20.672 | — |
| capped | combined | 1.999 | 1.186 | 1.725 | 17.835 | — |
| capped | reactive +0m | 1.968 | 1.155 | 1.724 | 17.995 | 1 |
| capped | reactive +5m | 2.463 | 1.650 | 2.219 | 17.995 | 5 |
| capped | reactive +10m | 2.153 | 1.361 | 2.013 | 18.434 | 3 |

[Observed spike-day paths](../plots/reactive_trading_v1/spike_day_observed.png) · [Capped spike-day paths](../plots/reactive_trading_v1/spike_day_capped.png)

## Whole-episode, equal-energy opportunity

The HiGHS MILP has whole-episode hindsight and continuous battery actions. These values apply to the same 16 days as the physically closed practical paths, with exactly 15 kWh at both ends. A feasible incumbent is replayed through BatteryEnv; the bound is an upper bound. A gap below $0.01 is useful monetary precision even if solver status is a time limit.

| Episode | Objective | Status | Feasible replay AUD | Upper bound AUD | Gap AUD | Certified | Solver s | Combined closed AUD | Reactive closed AUD | Feasible advantage vs combined AUD |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| feb | cash_equal | kOptimal | 70.751265 | 70.751265 | 0.000000 | True | 22.034 | 39.219481 | 39.219481 | 31.531784 |
| feb | net_equal | kOptimal | 53.720354 | 53.720357 | 0.000003 | True | 18.197 | 26.831625 | 26.831625 | 26.888729 |
| may | cash_equal | kOptimal | 57.592334 | 57.592334 | 0.000000 | True | 56.295 | 35.574141 | 35.574141 | 22.018193 |
| may | net_equal | kOptimal | 44.390290 | 44.390290 | 0.000000 | True | 68.507 | 24.528780 | 24.528780 | 19.861509 |
| aug | cash_equal | kOptimal | -4.261099 | -4.261099 | 0.000000 | True | 51.589 | -23.302788 | -23.314673 | 19.041689 |
| aug | net_equal | kOptimal | -17.335674 | -17.335674 | 0.000000 | True | 99.055 | -33.105556 | -33.117441 | 15.769882 |
| nov | cash_equal | kTimeLimit | 29.115122 | 29.116036 | 0.000914 | False | 180.505 | 2.122114 | 2.122114 | 26.993008 |
| nov | net_equal | kTimeLimit | 10.207699 | 10.208253 | 0.000554 | False | 180.353 | -11.184715 | -11.184715 | 21.392414 |

## Fixed-action battery wear sensitivity

These are 16-day closed cash and discharge traces with **no replanning**. Changing wear in the MPC objective could change actions, so these rows are settlement sensitivity only.

| Group | Policy | Discharged AC kWh | Net at $0/kWh | Net at $0.05/kWh | Net at $0.10/kWh |
| --- | --- | ---: | ---: | ---: | ---: |
| Tuning | decision_threshold | 402.439 | 58.037 | 37.915 | 17.793 |
| Tuning | original | 445.216 | 70.015 | 47.754 | 25.493 |
| Tuning | combined | 468.664 | 74.794 | 51.360 | 27.927 |
| Tuning | reactive | 468.664 | 74.794 | 51.360 | 27.927 |
| Reused development | decision_threshold | 322.319 | -39.162 | -55.278 | -71.394 |
| Reused development | original | 360.359 | -34.815 | -52.833 | -70.851 |
| Reused development | combined | 462.192 | -21.181 | -44.290 | -67.400 |
| Reused development | reactive | 462.192 | -21.193 | -44.302 | -67.412 |

## Interpretation and limits

**Economic test.** For each candidate action `a`, the overlay computes `J(a) = estimated export receipts − estimated import expense − discharge wear + 0.95 × 0.15 × E_next(a)` in AUD. `battery_transition` clips the action before this score, so reserve, capacity, efficiency, export headroom and curtailment affect the comparison. Only a proxy advantage of at least $0.02 can replace the frozen 12-hour MPC request. The $0.15/kWh term is the unchanged MPC internal energy value; the evaluator still uses $0.20/kWh for secondary terminal adjustment.

**Measured controller evidence.** The zero-extra-delay overlay changed neither February nor May cash/net. It also matched November 1–14 exactly and lost $0.012 net in August 1–14. It therefore failed the prespecified tuning promotion gate. The 5- and 10-minute extra-delay tests produced small, mixed changes: February and August lost net, while May and November gained. A stale signal can coincide with a sustained market move or alter later SOC by chance; these results do not establish that extra delay improves decisions. On the previously studied 26 November spike day, the +5-minute variant beat combined MPC under both observed and capped prices, but that variant was not selected by tuning and the day is not independent evidence. All four 14-day experiments are development replays, and only February/May were used to choose a candidate.

**Financial opportunity.** The 16-day cash/net MILPs use complete future information and continuous actions. All six February/May/August solves certified. The two November solves ended at the 180-second limit with replayable incumbents and sub-cent upper-bound gaps. The gap between the combined controller and these whole-episode bounds includes forecast, action-resolution and planning-horizon limitations; it cannot be attributed solely to the absent reactive layer.

**Limits.** The one-step reactive score estimates the present interval from last completed solar/load and a possibly older published price, then adds an opportunity value for remaining battery energy. It is not the actual within-interval reward or an executable price quote. The historical files do not record actual five-minute publication and execution latencies; added delays stress price information age, and no subinterval reaction was invented. The simulator executes at the start of `t` using a completed reading assumed available by `t`; this effectively gives zero decision-to-execution latency. If the reading first arrives exactly at `t`, computation cannot finish before `t`, and an operational action would need a later execution time. These experiments do not simulate that shift. Measured reactive decision times benefit from the verified baseline-action shortcut whenever SOC matches the saved path; they are not live deployed end-to-end computation latencies. Capped results cover only the studied spike day; the four 14-day episodes retain their observed prices. The 2025 development replay and modeled household are insufficient for a household profitability claim or final controller selection. The combined controller remains provisional unless a separate reviewed milestone changes it.
