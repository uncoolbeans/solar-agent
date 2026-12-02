# Bounded MPC numerical audit

This is a **same-state, predicted-objective diagnostic**, not a financial episode backtest or controller retuning. The six states are the saved July/September/November observed and capped decisions from the prior [dynamic-value study](DYNAMIC_TERMINAL_RESULTS.md). Main and tail forecasts, battery configuration, candidate requests and $0.15/kWh far-end value are identical within each comparison. [Prespecified audit design](SOLAR_FORECAST_EXPERIMENT_SPEC.md).

## Objective normalization

The direct 18-hour planner scores `sum_216 predicted interval rewards + 0.95 × 0.15 × E_216`. The 12-hour continuation planner scores `sum_144 predicted interval rewards + V(E_144)`, where `V(E)=J_tail(E)−J_tail(E_min)`. For a comparable number, every direct score below also subtracts the **same** `J_tail(E_min)` constant. This does not change its action. The direct terminal SOC is at 18 hours; the continuation terminal SOC is at 12 hours and must not be read as the same physical instant. The instrumented recurrence checks its first request against the untouched `forecast_action` at each resolution.

## Actions, scores and runtime by energy resolution

Requests/executed actions are kW; scores and direct-minus-continuation differences are predicted AUD after the common constant subtraction. Runtime is seconds per single same-state planning call, not controller episode runtime. Collisions count candidate arrivals at already occupied battery-energy bins during each forward search.

| Scenario:date | Bin kWh | Direct request/executed | Continuation request/executed | Direct objective AUD | Continuation objective AUD | Direct − continuation AUD | Terminal SOC 18h/12h | Runtime direct/continuation s | Within-bin collisions direct/continuation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| capped:2025-07-04 | 0.25 | 0.000/0.000 | 0.204/0.204 | 1.45049 | 1.46289 | -0.01241 | 20.0%/34.4% | 0.133/0.125 | 54351/34221 |
| capped:2025-07-04 | 0.125 | 0.000/0.000 | 0.204/0.204 | 1.45019 | 1.47698 | -0.02680 | 20.0%/34.7% | 0.277/0.257 | 104103/66060 |
| capped:2025-07-04 | 0.05 | 0.000/0.000 | 0.204/0.204 | 1.45301 | 1.48293 | -0.02992 | 20.0%/34.5% | 0.644/0.596 | 260217/162585 |
| capped:2025-09-20 | 0.25 | -1.760/-1.760 | -1.760/-1.760 | -0.94991 | -0.95075 | 0.00084 | 93.2%/22.4% | 0.134/0.122 | 55362/34410 |
| capped:2025-09-20 | 0.125 | -1.760/-1.760 | -1.760/-1.760 | -0.95002 | -0.95002 | 0.00000 | 93.2%/22.4% | 0.281/0.286 | 109821/68133 |
| capped:2025-09-20 | 0.05 | -1.760/-1.760 | -1.760/-1.760 | -0.95002 | -0.95002 | 0.00000 | 93.2%/22.4% | 0.739/0.774 | 271083/167187 |
| capped:2025-11-26 | 0.25 | 0.000/0.000 | -1.788/-1.788 | -0.87867 | -0.89566 | 0.01699 | 82.1%/24.1% | 0.144/0.128 | 54819/33867 |
| capped:2025-11-26 | 0.125 | 0.000/0.000 | 0.000/0.000 | -0.87867 | -0.87867 | -0.00000 | 82.1%/25.7% | 0.265/0.240 | 108750/67062 |
| capped:2025-11-26 | 0.05 | 0.000/0.000 | 0.000/0.000 | -0.87867 | -0.87867 | 0.00000 | 82.1%/25.7% | 0.724/0.640 | 268299/164403 |
| observed:2025-07-04 | 0.25 | 0.000/0.000 | 0.204/0.204 | 1.45049 | 1.46289 | -0.01241 | 20.0%/34.4% | 0.148/0.122 | 54351/34221 |
| observed:2025-07-04 | 0.125 | 0.000/0.000 | 0.204/0.204 | 1.45019 | 1.47698 | -0.02680 | 20.0%/34.7% | 0.258/0.236 | 104103/66060 |
| observed:2025-07-04 | 0.05 | 0.000/0.000 | 0.204/0.204 | 1.45301 | 1.48293 | -0.02992 | 20.0%/34.5% | 0.715/0.629 | 260217/162585 |
| observed:2025-09-20 | 0.25 | -1.760/-1.760 | -1.760/-1.760 | -0.94991 | -0.95075 | 0.00084 | 93.2%/22.4% | 0.132/0.120 | 55362/34410 |
| observed:2025-09-20 | 0.125 | -1.760/-1.760 | -1.760/-1.760 | -0.95002 | -0.95002 | 0.00000 | 93.2%/22.4% | 0.457/0.265 | 109821/68133 |
| observed:2025-09-20 | 0.05 | -1.760/-1.760 | -1.760/-1.760 | -0.95002 | -0.95002 | 0.00000 | 93.2%/22.4% | 0.694/0.670 | 271083/167187 |
| observed:2025-11-26 | 0.25 | 0.000/0.000 | 0.000/0.000 | -0.90747 | -0.90747 | 0.00000 | 81.4%/25.0% | 0.132/0.120 | 54951/33999 |
| observed:2025-11-26 | 0.125 | 0.000/0.000 | 0.000/0.000 | -0.90747 | -0.90747 | -0.00000 | 81.4%/25.0% | 0.267/0.248 | 109005/67317 |
| observed:2025-11-26 | 0.05 | 0.000/0.000 | 0.000/0.000 | -0.90747 | -0.90747 | -0.00000 | 81.4%/25.0% | 0.712/0.621 | 268605/164713 |


## Within-bin survivor and forced-first diagnostics

The selected-versus-next-first score is computed by rerunning the same search with each possible first request fixed. A **negative** value means the original one-survivor pruning lost a better plan even under its own predicted objective. `Reward-only` removes the intermediate terminal term from the survivor ranking; `two per bin` retains two distinct exact-energy survivors. Both are diagnostic variants only. Objective deltas below are relative to the original one-survivor score.

| Scenario:date | Method | Original first kW | Selected − next forced AUD | Reward-only first kW | Reward-only Δ AUD | Two/bin first kW | Two/bin Δ AUD | Replacements | Discarded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| capped:2025-07-04 | direct_18h | 0.000 | 0.03125 | 0.000 | -0.33862 | 0.000 | 0.00482 | 15851 | 38500 |
| capped:2025-07-04 | continuation_12h | 0.204 | 0.00067 | 0.000 | -0.23548 | 0.204 | 0.00000 | 8361 | 25860 |
| capped:2025-09-20 | direct_18h | -1.760 | 0.00724 | -1.760 | 0.00000 | -1.760 | 0.00000 | 24382 | 30980 |
| capped:2025-09-20 | continuation_12h | -1.760 | 0.00777 | -1.760 | 0.00000 | -1.760 | 0.00000 | 16944 | 17466 |
| capped:2025-11-26 | direct_18h | 0.000 | 0.00461 | -1.788 | -0.08648 | 0.000 | 0.00000 | 22351 | 32468 |
| capped:2025-11-26 | continuation_12h | -1.788 | -0.00566 | -1.788 | 0.00000 | 0.000 | 0.01699 | 15652 | 18215 |
| observed:2025-07-04 | direct_18h | 0.000 | 0.03125 | 0.000 | -0.33862 | 0.000 | 0.00482 | 15851 | 38500 |
| observed:2025-07-04 | continuation_12h | 0.204 | 0.00067 | 0.000 | -0.23548 | 0.204 | 0.00000 | 8361 | 25860 |
| observed:2025-09-20 | direct_18h | -1.760 | 0.00724 | -1.760 | 0.00000 | -1.760 | 0.00000 | 24382 | 30980 |
| observed:2025-09-20 | continuation_12h | -1.760 | 0.00777 | -1.760 | 0.00000 | -1.760 | 0.00000 | 16944 | 17466 |
| observed:2025-11-26 | direct_18h | 0.000 | 0.00566 | 0.000 | -0.07361 | 0.000 | 0.00000 | 22493 | 32458 |
| observed:2025-11-26 | continuation_12h | 0.000 | 0.01699 | 0.000 | -0.01591 | 0.000 | 0.00000 | 15444 | 18555 |


## Continuous-action offline reference

HiGHS solves the **same predicted 216 intervals**, physical limits and $0.15 far-end objective but permits any continuous charge/discharge power. Its first action and optimum are therefore a broader-action reference, not a numerical ground truth for the four-request MPC. Only certified, simulator-replayed results are interpreted.

| Scenario:date | Status | MIP gap | MILP objective AUD | Direct MPC AUD | MILP advantage AUD | MILP request/executed kW | 18h SOC | Runtime s | Replay agrees |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| capped:2025-11-26 | kOptimal | 0 | -0.86410 | -0.87867 | 0.01457 | 0.000/0.000 | 82.4% | 0.112 | True |
| observed:2025-09-20 | kOptimal | 0 | -0.94991 | -0.94991 | 0.00000 | -1.760/-1.760 | 93.2% | 0.141 | True |


## Interpretation and controller status

At 20 September 18:45, direct and continuation both request about −1.76 kW at every tested resolution. Their 0.25 kWh normalized objectives differ by under $0.001, and the certified continuous MILP matches the direct objective within solver/replay tolerance. This sample does not indicate a meaningful numerical problem.

At capped 26 November 19:00, the 0.25 kWh continuation chooses discharge while direct planning chooses hold. Holding the first request fixed in the continuation search actually scores about $0.0057 **better** than its chosen discharge; retaining two survivors per bin recovers about $0.0170 and the hold. At 0.125 and 0.05 kWh the two planners also hold. This is direct evidence of a bounded one-survivor bin-merging error, not evidence that a different economic terminal value is needed. The continuous MILP finds about $0.0146 above direct MPC using its broader power choices, with the same hold first action.

At 4 July 08:05, continuation requests a small solar-surplus charge while direct planning holds at all three resolutions. The continuation's predicted advantage over its forced hold is only about $0.0007 at 0.25 kWh, so its *action* is near a tie under its own approximation. Direct planning prefers hold by about $0.0313. Refining the grid does not remove this discrepancy; the backward interpolated tail approximation remains a plausible cause. It is not valid to infer realised episode profit from these predicted single-decision gaps.

The largest demonstrated first-action numerical gaps here are cents or fractions of a cent in the **predicted** objective. Repeated replanning could accumulate effects, and this audit does not measure that episode-level impact. The original 12-hour, 0.25 kWh, fixed $0.15 controller remains unchanged. The 0.25 kWh pruning weakness is documented for a separately reviewed algorithmic milestone, without relabeling dynamic valuation itself as inferior. Run `.venv\Scripts\python.exe -m solaralpha.mpc_numerical_audit` to reproduce the checkpoint; the full action paths and forced-first scores are in `data/derived/solar_forecast_v1/mpc_numerical_audit.json`.
