# Forecast-driven MILP-MPC and optimisation audit

[Fixed design](FORECAST_MILP_MPC_SPEC.md). This is an **offline development diagnostic**. All prices settle from the historical AEMO-derived replay and the illustrative spot-linked household tariff. Solar and household demand are modeled from retrospective ERA5 weather and seeded household noise; they are not home telemetry. The combined price/solar/demand forecasts, battery, tariff, 12-hour horizon, $0.15/kWh internal terminal value, $0.20/kWh evaluator value and all earlier policy results remained frozen. The December 2025–February 2026 held-out period was not opened.

## Decision

**Retain the combined DP-MPC as the provisional simulation controller.** Continuous-action MILP improved the predicted objective on seven of nine distinct sampled decision states, but usually by less than one cent, and did not deliver a meaningful realised financial gain on five matched 48-hour windows. Across the three tuning windows it gained **$0.0076 net** and **$0.0610 terminal-adjusted** versus combined DP; across two reused development windows it lost **$0.0831 net**. The prespecified $1 tuning and nonnegative reused net gate failed, so the four 14-day continuous runs and 16-day equal-energy settlement were **not** run for this controller. This is a gate result, not a claim that MILP can never help on other periods.

## 1. Existing planner and mathematical formulation

The unchanged DP planner considers requests `0`, `solar − load`, `−5 kW` and `+5 kW` at each of 144 forecast intervals. The simulator clips requests to battery capacity/reserve, charge/discharge power and pre-action grid-export headroom. DP keeps the best path in each **0.25 kWh rounded stored-energy bin**, ranking intermediate paths by accumulated predicted reward plus `0.95 × 0.15 × stored kWh`. This reduces computation but discards other continuous energy states within a bin; the ranking is not an exact future value function. A finer grid or extra actions can change which path survives. The $0.15 terminal value is an explicit modeling choice shared with the MILP, not a proven economic value. The earlier [bounded numerical audit](MPC_NUMERICAL_AUDIT.md) demonstrated one-survivor pruning errors at some decisions; this audit tests the same issue with the frozen combined forecasts.

The new MILP uses continuous nonnegative AC charge `c_i`, discharge `d_i`, grid import `m_i`, export `x_i`, curtailment `u_i`, and stored energy `E_i`. Each five-minute step has `Δt = 1/12 h`:

```
E[i+1] = E[i] + 0.95 c[i] Δt − d[i] Δt / 0.95
solar[i] + m[i] + d[i] = load[i] + x[i] + c[i] + u[i]
6 <= E[i] <= 30 kWh; 0 <= c[i],d[i] <= 5 kW; 0 <= x[i] <= 5 kW
```

Three binary modes enforce one battery direction, one grid direction, and curtailment only at the export limit with no simultaneous import. Discharge also obeys the simulator's **pre-action** export headroom `d_i <= max(0, 5 − (solar_i − load_i))`. This unusual restriction is retained for simulator equivalence. Negative buy/sell prices are allowed. The same `battery_transition` and `BatteryEnv` replay check the solver trajectory; no simulator physics was changed.

The forecast-window objective is

```
max Σ Δt × (sell[i] x[i] − buy[i] m[i] − 0.05 d[i])
      + 0.95 × 0.15 × E[144].
```

The shared MILP routine reports this objective with the constant `0.95 × 0.15 × E[0]` subtracted; adding it back yields the directly comparable DP score. The evaluator separately reports `net + 0.95 × 0.20 × (E_final − E_initial)`. No fixed terminal SOC is imposed inside a planning window. Only the first MILP action is requested, then a new forecast is used five minutes later. The ordinary controller receives `DecisionView` plus a validated forecast provider, never future realised observations. The isolated oracle wrapper exists only in the diagnostic runner.

## 2. Identical-state numerical evidence

The fixed sample used saved combined-DP SOC paths and deterministic market/weather extrema. `first_spike` and `largest_spike` happened at the same timestamp, so the ten labels are **nine distinct states**. The table shows forecast-window objective gain over original DP and first **requested** powers; requested power can clip (for example, the 7.005 kW surplus request executes at 5 kW). Every sampled MILP trajectory replayed; its feasible upper bound was never materially below the replayed DP path. All ten returned `kOptimal` under a $0.001 absolute gap setting and a 10-second limit; `kOptimal` is subject to that monetary tolerance. Three of the seven positive, distinct-state feasible-score differences are below $0.001 and should be treated as effectively tied at this certificate precision.

| State | Original DP request kW | MILP request kW | Predicted MILP gain AUD | MILP total s |
| --- | ---: | ---: | ---: | ---: |
| Negative spot | +2.510 | +2.510 | +0.0003 | 0.391 |
| Ordinary price | −0.574 | −0.574 | +0.0102 | 0.250 |
| High solar | +2.394 | +2.394 | +0.0003 | 0.132 |
| High demand | 0 | 0 | +0.0009 | 0.115 |
| Expensive evening | −1.325 | −1.325 | +0.0074 | 0.121 |
| Near reserve | 0 | 0 | 0.0000 | 0.122 |
| Near full | 0 | 0 | 0.0000 | 0.045 |
| Export headroom | +7.005 (executes +5) | +5.000 | +0.0018 | 0.087 |
| November spike, first = largest | 0 | +1.195 | +0.0722 | 0.078 |

On the spike state, the forecast input for the current interval was **$0.591/kWh buy** while realised settlement was **$20.47/kWh buy**. The MILP's different first action gains only **$0.0065** in its *forecasted* action-value comparison against a MILP constrained to the DP's first executed action; most of its $0.0722 whole-plan gain occurs later in the forecast path. In a one-step same-SOC realised counterfactual, charging instead of holding loses **$1.045** net because it displaces valuable export. That is an immediate counterfactual, not a full episode return or proof that an agent could know the spike. The exact four-action six-step reference matched DP and MILP objectives on the two tested negative-price/high-solar prefixes; it cannot certify the 144-step DP.

### Small DP ablations

| Diagnostic planner | Median decision s, ten labels | Largest predicted gain over original DP | Largest predicted loss |
| --- | ---: | ---: | ---: |
| Original 0.25 kWh bins | 0.124 | reference | reference |
| 0.125 kWh bins | 0.254 | +$0.0061 | 0 |
| 0.05 kWh bins | 0.647 | +$0.0079 | 0 |
| Add ±2.5 kW requests, 0.25 kWh bins | 0.179 | +$0.0101 | −$0.0802 |
| Keep two exact-energy survivors/bin, 0.25 kWh | 0.356 | +$0.0070 | 0 |

Finer bins recover almost all of the ordinary-price and expensive-evening sample gains but cost roughly 2–5 times the original DP runtime. Extra actions can **lower** the predicted score because the one-survivor approximation changes which paths survive; this is direct evidence of action-space/pruning interaction. At the sampled November spike, finer bins recover nothing while ±2.5 kW recovers about $0.010 of the $0.072 MILP advantage. The remainder cannot be uniquely assigned to continuous actions versus long-horizon state merging from this small sample. Predicted gains do not justify promoting an ablated controller without matched financial evidence.

## 3. Solver budget and runtime

On this Windows Python 3.14.7 environment with HiGHS 1.16.0, the prespecified four-state single-thread benchmark tried 0.25, 0.5, 1 and 2 seconds, with a **$0.01 absolute MIP gap** and `1e-9` relative gap. At 0.25 seconds, 3/4 calls yielded a valid replayed ≤$0.01-gap action; at 0.5, 1 and 2 seconds, 4/4 did. The fixed rule selected **0.5 seconds** for the financial runs. No persistent-model update or warm start was introduced: rebuilding was about **7.04 s total** versus **325.45 s solver time** across 2,880 decisions, so the solver was the measured bottleneck. An unverified shifted action plan was not passed as a warm start.

Across all five 48-hour episodes, forecast cache lookup was **2.29 s total**, model building **7.04 s**, solving **325.45 s**, and episode wall time **341.83 s**. End-to-end decision time, including cached forecast construction, was **0.107 s median, 0.213 s p95, 0.288 s p99, 0.415 s maximum**. All 2,880 calls returned a replayed `kOptimal` solution under the monetary tolerance, with **zero timeouts, missing incumbents or DP fallbacks**; maximum recorded bound gap was **$0.009997**. Six requested actions clipped during actual February 10 settlement because realised solar/load differed from predictions; physical clipping is enforced by the unchanged simulator. Cached forecasts had already been generated by frozen models: preparing all original response dependencies took **215.9 s**, while assembling the six cached forecast cases took about **6.5 s**. The measured per-decision latency therefore excludes live model inference, data publication and actuator response. It establishes offline computational feasibility, not live deployment feasibility.

If HiGHS has no replayable incumbent, exceeds the $0.01 gap or returns an invalid physical plan, the controller logs the reason and falls back to the unchanged combined DP on the same validated forecast. If the **forecast itself** is missing or corrupt, the DP cannot safely plan either, so the agent logs an `invalid_forecast_hold` and requests zero power. This refines the fixed design's blanket DP-fallback wording for an input that DP cannot consume. No invalid forecasts occurred in the financial runs. A 0.25-second budget benchmark exercised a real solver fallback; unit tests cover no-incumbent and invalid-input paths.

## 4. Matched 48-hour realised financial comparison

Each controller starts at **15 kWh** on each two-day episode, with continuous SOC across the midnight. These are development windows, not fresh independent tests. `Original` is the saved earlier price-hybrid/solar-and-demand-persistence MPC; `Combined DP` is the current provisional simulation controller. Cash is receipts minus import expenditure. Net subtracts modeled discharge wear. Adjusted adds the *secondary* $0.20/kWh evaluation ending-energy adjustment. Negative net means a modeled net electricity cost under this tariff.

| Window and status | Policy | Cash AUD | Net AUD | Adjusted AUD |
| --- | --- | ---: | ---: | ---: |
| Feb 10 tuning | Self / threshold / original / combined DP / MILP | 0.609 / 1.782 / 2.508 / 2.589 / **2.611** | −0.598 / 0.516 / 1.163 / 1.193 / **1.232** | 1.053 / 2.168 / 2.271 / 2.252 / **2.291** |
| Feb 20 tuning | Self / threshold / original / combined DP / MILP | −0.617 / −0.617 / −1.068 / −0.960 / **−0.788** | −1.953 / −1.953 / −2.302 / −2.222 / **−2.131** | −0.568 / −0.568 / −0.692 / −0.670 / **−0.631** |
| May 21 tuning | Self / threshold / original / combined DP / MILP | −8.637 / −8.637 / −8.422 / −8.423 / **−8.414** | −9.136 / −9.136 / −8.958 / **−9.177** / −9.300 | −10.846 / −10.846 / −10.668 / **−10.887** / −10.903 |
| Aug 8 reused | Self / threshold / original / combined DP / MILP | −1.063 / −1.063 / −1.233 / **−0.912** / −0.992 | −2.478 / −2.478 / −2.616 / **−2.327** / −2.385 | −3.948 / −3.948 / −3.992 / −3.809 / **−3.784** |
| Oct 11 reused | Self / threshold / original / combined DP / MILP | −1.146 / −1.146 / −1.192 / **−0.487** / −0.502 | −2.447 / −2.447 / −2.477 / **−2.304** / −2.330 | −1.212 / −1.212 / −1.242 / **−1.771** / −2.248 |

The bold values show the better of combined DP and forecast MILP only. Their five-window total cash is **−$8.193 DP / −$8.084 MILP**; total net **−$14.837 / −$14.913**; total adjusted **−$14.884 / −$15.275**. The small aggregate cash gain does not survive wear and ending-energy accounting. February 20 MILP saves import expense but cycles more; May's **+$0.009 cash** is outweighed by **+$0.132 wear**, producing **−$0.123 net** versus combined DP. October MILP ends **2.377 kWh lower** than combined DP and loses **$0.477 adjusted** even though its natural net loss is only $0.026. All five windows have **zero** original-spot >$1.10/kWh spike-tagged intervals, so the displayed differences are entirely ordinary-market outcomes.

| Window | MILP receipts AUD | MILP import expense AUD | Imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear AUD | End SOC | Min SOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feb 10 | 4.174 | 1.562 | 6.850 | 28.450 | 0.067 | 64.006 | 1.379 | 0.686 | 0.203 |
| Feb 20 | 0.080 | 0.868 | 5.390 | 4.765 | 0 | 64.903 | 1.342 | 0.763 | 0.272 |
| May 21 | 0.522 | 8.935 | 30.684 | 2.598 | 0 | 28.456 | 0.886 | 0.219 | 0.200 |
| Aug 8 | 0.286 | 1.278 | 5.122 | 2.676 | 0 | 50.957 | 1.393 | 0.254 | 0.200 |
| Oct 11 | −0.045 | 0.457 | 1.926 | 46.522 | 0.963 | 77.546 | 1.828 | 0.514 | 0.203 |

| Window | Imports at buy ≥$0.30/kWh, kWh | Exports during negative spot, kWh | Receipts during negative spot, AUD |
| --- | ---: | ---: | ---: |
| Feb 10 | 0.089 | 0.160 | −0.009 |
| Feb 20 | 0.060 | 1.810 | −0.067 |
| May 21 | 12.194 | 0 | 0 |
| Aug 8 | 0.265 | 0 | 0 |
| Oct 11 | 0.102 | 31.699 | −0.894 |

The [25-row policy comparison CSV](derived/forecast_milp_mpc_v1/financial_all_policies.csv) gives all baseline and MILP import/export/curtailment/throughput/wear/SOC and price-conditional metrics side by side. The [machine-readable checkpoint](derived/forecast_milp_mpc_v1/financial_48h.json) also contains per-case runtimes and source hashes. The exact [decision logs](derived/forecast_milp_mpc_v1/) and [comparison figures](derived/forecast_milp_mpc_v1/plots/) are saved separately. October's negative export receipts reflect genuine negative sell prices under the illustrative tariff. Imports above a realised buy tariff of $0.30/kWh and negative-spot exports are reported as quantities, not assigned to specific charging provenance.

## 5. Forecast versus optimiser: isolated 2×2

Only this offline runner substitutes realised price, solar and load **inside** the 48-hour episode. Beyond the episode edge, both oracle planners use the same ordinary combined forecasts; each 576-decision case contains **10,296** such out-of-episode target-step uses. The prior DP oracle trace was replay-verified before comparison. The whole-episode MILP below has full future truth and the same 48-hour adjusted objective; unlike receding MPC, it has no beyond-edge plan.

| Window | Combined DP net / adjusted | Combined MILP net / adjusted | Oracle DP net / adjusted | Oracle MILP net / adjusted | Whole-episode MILP adjusted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Feb 10 | 1.193 / 2.252 | 1.232 / 2.291 | 1.999 / 3.098 | 2.202 / 3.301 | 3.420 |
| Aug 8 | −2.327 / −3.809 | −2.385 / −3.784 | −1.959 / −3.438 | −2.030 / −3.439 | −3.369 |

February's oracle substitution gains about **$0.806 net for DP** and **$0.970 for MILP** compared with ordinary inputs; under oracle inputs MILP exceeds DP by **$0.203 net**. In August, oracle inputs improve both controllers, but DP's oracle net is **$0.071 better** than MILP's; their adjusted values differ by less than **$0.002**. Forecast and optimiser effects interact with SOC paths, terminal value and the practical tail forecasts; these differences are not an additive attribution. Over all five matched 48-hour windows, the certified whole-episode adjusted bound exceeds forecast-driven MILP by **$5.981**. This bound uses perfect future information and whole-episode planning, so the gap includes forecasting, receding horizon, terminal incentives and other effects. The earlier **16-day equal-energy $83.91 net / $99.58 cash** opportunity relative to combined DP remains a separate saved result; no new 16-day MILP-controller gap was calculated because this controller failed the 48-hour gate.

## 6. Interpretation, limits and next step

The observed same-state numerical gains are real but small and often occur later in the predicted path rather than at the next action. Continuous power is useful for exact physics and occasionally recovers a few cents of predicted value; this sample does **not** establish that the original four actions materially suppress realised return. Finer SOC resolution costs much more CPU for sub-cent sampled improvements. A future numerical method might preserve more within-bin states or improve DP pruning, but it should be justified by matched realised financial evidence rather than by a better predicted score alone.

The bounded MILP is computationally practical in this offline cache-based test, with no fallbacks at the selected limit. It has not demonstrated live feasibility or an adequate financial advantage to replace combined DP. More informative decision-time forecasts and realistic household tariff/telemetry validation are the more useful next research directions than another broad optimiser, horizon or terminal-value sweep. The two-window oracle result supports investigating forecast quality, while the selected sample and hypothetical equipment/tariff limit generalisation. A later reviewed milestone could test additional decision-time-safe market information or forecast uncertainty before revisiting controller complexity. **No new controller is promoted here.**

Reproduce the bounded stages from the project root with `.venv/Scripts/python.exe -m solaralpha.forecast_milp_experiment prepare`, then `sample`, `solaralpha.forecast_milp_audit audit`, `budget`, `solaralpha.forecast_milp_financial windows`, `gate`, `oracle`, `solaralpha.forecast_milp_report`, and `solaralpha.forecast_milp_plots`. The forecast cache and result sources are fingerprinted; expensive stages checkpoint by window. The pinned optional solver remains `highspy==1.16.0` in `requirements-optimizer.txt`; no new dependency or interpreter change was made. All **209 tests pass** with `python -m unittest discover -s tests -q`; the final invalid-forecast hold assertion also passes in the focused MILP suite.
