# Whole-episode economic opportunity audit

Five **development** windows of 48 consecutive hours each. All battery-equipped policies have the same initial SOC, illustrative spot-linked tariff, physical limits and $0.20/kWh evaluation terminal adjustment. The provisional controller remains original solar persistence, 12-hour frozen hybrid price MPC, fixed $0.15/kWh internal terminal value and 0.25 kWh bins. This audit did not change it. [Fixed design](ECONOMIC_DEMAND_EXPERIMENT_SPEC.md).

## Certified opportunity versus existing policies

Whole-episode MILP sees every future price, load and solar value, chooses continuous actions for the full 48 hours, and optimizes the same adjusted reward evaluated through `BatteryEnv`. Solar-oracle MPC sees only perfect solar within a finite 12-hour horizon, keeps imperfect frozen price and persisted load, and uses discrete actions/energy bins. Therefore the MILP gap includes **price/load forecast error, horizon, action/state approximation and planning objective differences**; it is not a solar-forecast-error estimate.

| Sydney window | Price/solar labels | No battery | Self | Threshold | Provisional | Clear | XGB | Hybrid | Solar oracle | Certified MILP | Above threshold | Above provisional |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-02-10 | negative | -3.785 | 1.053 | 2.168 | 2.271 | 2.291 | 2.280 | 2.266 | 2.329 | 3.420 | 1.252 | 1.148 |
| 2025-02-20 | negative | -7.628 | -0.568 | -0.568 | -0.692 | -0.733 | -1.150 | -0.598 | -0.426 | 0.158 | 0.727 | 0.851 |
| 2025-05-21 | nonnegative ordinary, low solar | -11.349 | -10.846 | -10.846 | -10.668 | -10.795 | -10.840 | -10.912 | -10.689 | -9.861 | 0.985 | 0.807 |
| 2025-08-08 | nonnegative ordinary, low solar | -7.549 | -3.948 | -3.948 | -3.992 | -3.918 | -3.957 | -3.964 | -3.919 | -3.369 | 0.579 | 0.622 |
| 2025-10-11 | negative | -8.179 | -1.212 | -1.212 | -1.242 | -2.077 | -2.185 | -2.048 | -1.227 | 0.358 | 1.570 | 1.600 |

### Five-window sums (independent 48-hour episodes)

| Policy | Cash AUD | Net AUD | Adjusted AUD | Grid imports kWh | Exports kWh | Wear AUD | Throughput kWh | Mean final SOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No battery | -38.490 | -38.490 | -38.490 | 143.876 | 178.879 | 0.000 | 0.000 | — |
| Self-consumption | -10.854 | -16.611 | -15.521 | 41.169 | 67.098 | 5.757 | 248.766 | 0.538 |
| Threshold | -9.681 | -15.497 | -14.407 | 43.606 | 70.064 | 5.816 | 251.240 | 0.538 |
| Provisional original-solar MPC | -9.407 | -15.190 | -14.322 | 49.519 | 77.562 | 5.783 | 248.617 | 0.530 |
| Clear-sky solar MPC | -8.808 | -15.215 | -15.232 | 51.354 | 84.365 | 6.408 | 270.063 | 0.499 |
| Solar XGBoost MPC | -9.799 | -16.480 | -15.852 | 57.973 | 86.947 | 6.681 | 285.161 | 0.522 |
| Solar hybrid MPC | -8.905 | -15.254 | -15.256 | 50.793 | 84.003 | 6.348 | 267.640 | 0.500 |
| Solar oracle MPC | -8.182 | -14.618 | -13.933 | 47.449 | 77.256 | 6.436 | 275.138 | 0.524 |
| Whole-episode MILP | -4.274 | -11.065 | -9.295 | 40.218 | 63.548 | 6.791 | 296.107 | 0.562 |

The negative-price and low-solar groups do not overlap here. Every window has maximum wholesale spot below $1/kWh, so these are ordinary-market opportunities without extreme spikes. Low solar means 48-hour modeled solar energy below modeled demand. The no-battery reference directly exports surplus up to the same 5 kW cap, including at negative sell prices, and curtails the remainder. It changes the equipment and has no terminal-energy adjustment; its difference from a battery policy indicates battery ownership plus control value, not a like-for-like controller uplift.

| Group (development) | Windows | MILP above threshold AUD | MILP above provisional AUD | MILP above no battery AUD |
| --- | ---: | ---: | ---: | ---: |
| Negative-price | 3 | 3.549 | 3.599 | 23.527 |
| No-negative ordinary | 2 | 1.564 | 1.429 | 5.668 |
| Low solar | 2 | 1.564 | 1.429 | 5.668 |
| All five | 5 | 5.112 | 5.028 | 29.195 |

### Solver certification and replay

| Window | Status | Relative gap | Objective bound AUD | Replay max discrepancy | Solver seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| 2025-02-10 | kOptimal | 2.6e-16 | 3.419535 | 2.1e-14 | 0.47 |
| 2025-02-20 | kOptimal | 1.1e-14 | 0.158139 | 2.9e-13 | 0.90 |
| 2025-05-21 | kOptimal | 1.8e-16 | -9.860827 | 9.8e-15 | 0.65 |
| 2025-08-08 | kOptimal | 0 | -3.369449 | 3.6e-15 | 0.87 |
| 2025-10-11 | kOptimal | 0 | 0.357756 | 3.6e-13 | 0.78 |

Each saved historical policy action trace was also replayed with the same simulator and matched its stored cash, wear, energy and adjusted reward to 2e-5. The MILP actions and proof metadata are in [`results.json`](derived/economic_opportunity_v1/results.json); source policy traces remain in the fingerprinted solar-MPC checkpoint. No solver result is used by an ordinary agent.

## Trading economics under current assumptions

For one AC kWh charged now and later discharged, round-trip delivery is $0.95\times0.95=0.9025$ kWh: **9.75% energy loss**. Wear is **$0.05 per discharged AC kWh**, or $0.045125 per input AC kWh for a full cycle. If charging from the grid at buy price $b$ and selling later at $s$, ex-post gross margin per input kWh is $0.9025(s-0.05)-b$; break-even is $s>b/0.9025+0.05$. If discharge avoids an import instead, substitute the later household buy price for $s$. For storing otherwise exportable solar, substitute current sell price for $b$; if the solar would have been curtailed, its immediate sale opportunity cost is zero. Negative sell prices and export-cap saturation change that opportunity cost, subject to the simulator's forced curtailment rule. These are marginal calculations before power, SOC, timing and export constraints.

The illustrative tariff is `buy = spot + $0.17/kWh`, `sell = spot - $0.01/kWh`; the $0.18/kWh buy/sell wedge matters even without an extreme event. Examples at the median observed buy/sell price of each window follow. The screen counts five-minute origins with a positive ex-post margin to the best **later** sell price, or to the highest later buy price at an actual household net-deficit interval, within 12 hours. It ignores battery and grid constraints, forecast availability and competition among trades; it is deliberately an upper screen, not a tradable schedule.

| Window | Median buy | Grid resale break-even sell | Median sell | Solar resale break-even sell | Grid resale intervals | Grid import-avoidance intervals | Solar resale intervals | Solar import-avoidance intervals | Export-cap surplus intervals / kWh (no battery) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-02-10 | 0.255 | 0.333 | 0.075 | 0.133 | 161 | 204 | 195 | 200 | 48 / 4.737 |
| 2025-02-20 | 0.222 | 0.296 | 0.042 | 0.097 | 0 | 271 | 203 | 204 | 0 / 0.000 |
| 2025-05-21 | 0.287 | 0.368 | 0.107 | 0.169 | 0 | 430 | 72 | 72 | 0 / 0.000 |
| 2025-08-08 | 0.255 | 0.332 | 0.075 | 0.133 | 0 | 306 | 168 | 172 | 0 / 0.000 |
| 2025-10-11 | 0.227 | 0.302 | 0.047 | 0.102 | 133 | 269 | 231 | 233 | 98 / 9.072 |

### Why solar XGBoost drew more grid energy on reused windows

Only the solar forecast input differs between the provisional and XGBoost MPC; their subsequent SOC paths also diverge, so a later action difference is not a same-state causal comparison. The following measured accounting compares actual executed outcomes. Terminal contribution is `adjusted - net`, with net equal to cash less wear.

| Window | Extra grid import kWh | Extra grid draw caused by charging kWh | Cash change AUD | Wear change AUD | Terminal contribution change AUD | Adjusted change AUD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-08-08 | 0.742 | 1.785 | -0.060 | 0.077 | 0.172 | 0.035 |
| 2025-10-11 | 2.457 | 1.533 | -0.032 | 0.473 | -0.438 | -0.943 |

On 2025-10-12 at 14:00 Sydney time, the XGBoost policy charged 4.55 kW while solar minus load was 1.82 kW, so about 2.73 kW crossed from grid into the battery; the original policy held at a much higher SOC. This illustrates the *mechanism* behind extra import. Changed solar trajectories and accumulated SOC jointly affect the later decision; these traces alone do not prove that a particular predicted solar error caused it. Better solar MAE or less curtailment alone is not a financial benefit. The two reused windows have no extreme positive price spike, and XGBoost's combined adjusted reward was lower despite some favorable cash changes on individual windows.

## Figures and limits

See [window rewards](../plots/economic_demand_v1/opportunity_by_window.png), [August dispatch](../plots/economic_demand_v1/dispatch_2025-08-08.png) and [October dispatch](../plots/economic_demand_v1/dispatch_2025-10-11.png). Figures show cumulative **net** interval reward; terminal adjustment appears only in the table. Five selected development windows, modeled household load, historical spot with illustrative household tariff and hypothetical hardware do not establish real household profit. No December 2025-February 2026 held-out data was read.
