# SolarAlpha

Simulation-first solar and battery trading experiments for a Sydney household. The project currently uses a standard-library-only simulator and an offline historical replay; it does not control hardware.

## Layout

| Path | Purpose |
| --- | --- |
| `solaralpha/solar_sim.py` | Battery environment, synthetic observations, baseline policies, and evaluation |
| `solaralpha/tariffs.py` | Illustrative household tariff calculations |
| `solaralpha/historical_replay.py` | Offline AEMO price and weather replay |
| `solaralpha/plot_*.py` | SVG chart commands |
| `solaralpha/compare_scenarios.py`, `solaralpha/sensitivity_check.py` | Synthetic stress and sensitivity commands |
| `solaralpha/spike_sensitivity.py` | Counterfactual check of the historical price spike |
| `solaralpha/decision_time.py` | Filtered agent view and decision-time policy runner |
| `solaralpha/mpc_agent.py` | First simulation-only receding-horizon trading controller |
| `solaralpha/forecasting.py` | Forecast provider interface and persistence benchmark |
| `solaralpha/oracle_diagnostic.py` | Offline forecast-oracle comparison and private future-data provider |
| `solaralpha/horizon_sensitivity.py` | Offline all-oracle planning-horizon and runtime comparison |
| `solaralpha/terminal_sensitivity.py`, `solaralpha/inspect_terminal_holds.py` | Offline terminal-value sweep and interval diagnostics |
| `solaralpha/perfect_foresight.py`, `solaralpha/perfect_foresight_experiment.py` | Offline whole-episode MILP and six-policy comparison |
| `solaralpha/forecast_mpc_experiment.py`, `solaralpha/forecast_mpc_report.py`, `solaralpha/forecast_mpc_plots.py` | Offline 144-point forecast-to-MPC financial comparison, report and plots |
| `solaralpha/terminal_valuation.py`, `solaralpha/dynamic_terminal_experiment.py`, `solaralpha/dynamic_terminal_report.py` | Offline dynamic terminal valuation, matched policy comparison, and plots |
| `solaralpha/mpc_numerical_audit.py`, `solaralpha/mpc_numerical_report.py` | Bounded same-state forward/backward MPC resolution and MILP diagnostic |
| `solaralpha/forecast_milp_*.py` | Forecast-driven continuous MILP-MPC, fixed forecast cache, same-state audit, bounded 48-hour financial comparison and plots |
| `solaralpha/solar_forecasting/` | Offline 144-point modeled solar-proxy baselines, XGBoost V1, evaluation, plots and validated forecast interface |
| `solaralpha/solar_mpc_experiment.py`, `solaralpha/solar_mpc_report.py`, `solaralpha/solar_mpc_plots.py` | Matched offline solar-forecast-to-MPC financial comparison and figures |
| `solaralpha/combined_forecasting.py`, `solaralpha/combined_mpc_*.py` | Validated combined forecast input, offline MPC comparison, diagnostics, report and plots |
| `solaralpha/demand_forecasting/independent_noise.py`, `solaralpha/demand_noise_financial.py` | Separately versioned demand-noise robustness benchmark and matched financial paths |
| `solaralpha/historical_pipeline.py`, `solaralpha/pipeline_diagnostics.py` | Resumable historical ingestion, validation, and development-week diagnostics |
| `solaralpha/price_forecasting/` | Offline one-hour and ten-horizon price experiments, baselines, and plots |
| `solaralpha/price_forecasting/advanced_*.py`, `bayesian_price.py` | Bounded causal feature ablations, probabilistic XGBoost and Bayesian price diagnostics |
| `solaralpha/fetch_historical_sample.py` | Fetches the fixed historical input snapshots if absent |
| `tests/` | Standard-library unit tests |
| `data/`, `plots/` | Historical inputs and generated SVG charts |

## Run from the project root

Use Python 3.10 or newer. The `-m` flag runs a module inside the `solaralpha` package, so its imports resolve from the project root.

```powershell
python -m unittest -v
python -m solaralpha.solar_sim
python -m solaralpha.plot_day --day 1 --policy threshold
python -m solaralpha.historical_replay --plot-day 3
python -m solaralpha.plot_load_comparison
python -m solaralpha.spike_sensitivity
python -m solaralpha.decision_time
python -m solaralpha.mpc_agent --plot-day 3
python -m solaralpha.oracle_diagnostic --plot-day 3
python -m solaralpha.horizon_sensitivity --hours 1 3 6 12 --plot-day 3
python -m solaralpha.horizon_sensitivity --hours 24 --scenario observed --timing-samples 32
python -m solaralpha.terminal_sensitivity --scenario observed
python -m solaralpha.plot_terminal_sensitivity
python -m solaralpha.inspect_terminal_holds --hours 1 --value 0.40
python -m solaralpha.historical_pipeline --start-month 2023-01 --end-month 2025-11 --process-only
python -m solaralpha.price_forecasting.run
python -m solaralpha.price_forecasting.xgb_v1
python -m solaralpha.price_forecasting.xgb_plots
python -m solaralpha.price_forecasting.xgb_v2_diagnostics
python -m solaralpha.price_forecasting.xgb_v2
python -m solaralpha.price_forecasting.xgb_v2_plots
python -m solaralpha.price_forecasting.tabular_comparison
python -m solaralpha.price_forecasting.tabular_plots
python -m solaralpha.price_forecasting.sequence_experiment --benchmark
python -m solaralpha.price_forecasting.sequence_experiment --model all
python -m solaralpha.price_forecasting.sequence_plots
python -m solaralpha.price_forecasting.multi_horizon build
python -m solaralpha.price_forecasting.multi_horizon train
python -m solaralpha.price_forecasting.multi_horizon verify
python -m solaralpha.price_forecasting.multi_horizon baseline-times
python -m solaralpha.price_forecasting.multi_horizon_plots
python -m solaralpha.price_forecasting.multi_horizon_report
python -m solaralpha.price_forecasting.horizon_conditioned design
python -m solaralpha.price_forecasting.horizon_conditioned train
python -m solaralpha.price_forecasting.horizon_conditioned evaluate
python -m solaralpha.price_forecasting.horizon_conditioned_plots
python -m solaralpha.price_forecasting.horizon_conditioned_report
python -m solaralpha.price_forecasting.multi_output_experiment design
python -m solaralpha.price_forecasting.multi_output_experiment benchmark
python -m solaralpha.price_forecasting.multi_output_experiment train --model lstm
python -m solaralpha.price_forecasting.multi_output_experiment train --model gru
python -m solaralpha.price_forecasting.multi_output_experiment train --model tcn
python -m solaralpha.price_forecasting.multi_output_experiment evaluate
python -m solaralpha.price_forecasting.multi_output_plots
python -m solaralpha.price_forecasting.multi_output_report
python -c "from solaralpha.price_forecasting.full_horizon_dataset import build_targets; build_targets()"
python -m solaralpha.price_forecasting.full_horizon_tcn design
python -m solaralpha.price_forecasting.full_horizon_direct --start 0 --stop 48
python -m solaralpha.price_forecasting.full_horizon_direct --start 48 --stop 96
python -m solaralpha.price_forecasting.full_horizon_direct --start 96 --stop 144
python -m solaralpha.price_forecasting.full_horizon_tcn train
python -m solaralpha.price_forecasting.full_horizon_evaluation freeze
python -m solaralpha.price_forecasting.full_horizon_evaluation evaluate
python -m solaralpha.price_forecasting.full_horizon_plots
python -m solaralpha.price_forecasting.full_horizon_report
```

The forecasting command requires the expanded 2023–November 2025 historical cache and optional Matplotlib from `requirements-forecast.txt` (`python -m pip install -r requirements-forecast.txt`). It produces train/validation CSV.gz files and baseline metrics in `data/features/`, plus PNG plots in `plots/forecasting/`. It never reads the held-out December 2025–February 2026 dates. Feature timing and the publication-delay assumption are documented in [data/FEATURE_DICTIONARY.md](data/FEATURE_DICTIONARY.md), with results in [data/README.md](data/README.md). This offline package is not connected to MPC.

For the fixed XGBoost V1 experiment, install pinned binary dependencies into the **existing** project environment with `.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-ml.txt` on Windows. Then run the two XGBoost commands above. They fit on 2023–2024, use January–June 2025 only for early stopping, and evaluate July–November 2025. They save the model and audit metadata in `data/models/price_xgb_v1/` and PNGs in `plots/forecasting/xgb_v1/`. The December 2025–February 2026 held-out period remains untouched; XGBoost is not wired into the simulator or MPC. See [forecasting results](data/FORECASTING_RESULTS.md) for metrics and limitations.

The three V2 commands audit the **frozen V1**, fit four fixed loss/target variants, and generate comparison plots. V2 writes to `data/models/price_xgb_v2/` and `plots/forecasting/xgb_v2/`; it does not rewrite V1. January–June MAE selects the V2 candidate. July–November scores are labeled **reused development evaluation** because that partition was already inspected during V1 review. V2-A (direct absolute-error regression) has the lowest tuning MAE and lowers reused evaluation MAE from V1's $0.04324/kWh to $0.02947/kWh, while still missing every >=$1/kWh evaluation spike. Full diagnostics and event tradeoffs are in [forecasting results](data/FORECASTING_RESULTS.md). The held-out summer data remains untouched.

The two tabular comparison commands fit Ridge, Lasso, Random Forest, LightGBM and CatBoost on the same 41 features, then compare them with all nine frozen V1/V2/baseline forecasts on matched rows. Install `requirements-ml.txt` into the **existing** virtual environment first; it pins Python 3.14.7/Windows-compatible LightGBM 4.7.0 and CatBoost 1.2.10 plus their resolved dependencies. Results, individual model artifacts and metadata are in `data/models/price_tabular_comparison/`; the machine-readable [forecasting leaderboard](data/models/forecasting_leaderboard.json) covers all 14 models, with plots in `plots/forecasting/tabular_comparison/`. July–November is reused development evaluation, and the held-out summer data remains untouched. See [forecasting results](data/FORECASTING_RESULTS.md) for methodology, scores and limits.

For the first sequence experiment, install pinned PyTorch into the **existing** Python 3.14.7 virtual environment with `.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-neural.txt`. The installed `torch==2.15.0` wheel is CPU-only on this machine. The short benchmark command estimates runtime before full training. The second command trains fixed compact LSTM, GRU and causal TCN models on lazy 72-row windows, then compares their one-hour-ahead forecasts with the 14 preserved approaches on identical tuning and reused development evaluation origins. Individual `--model lstm`, `--model gru` or `--model tcn` runs can resume an interrupted training sequence; `--evaluate` uses saved models after all three are present. [The prespecified design](data/NEURAL_EXPERIMENT_SPEC.md) explains context windows, gates, receptive field, split rules and exact training settings. Saved results and checkpoints are in `data/models/price_sequence_comparison/`, with charts in `plots/forecasting/sequence_comparison/`. No model is connected to MPC.

The historical replay reads local files in `data/raw/`. If they are missing, run `python -m solaralpha.fetch_historical_sample` to download the pinned sample described in [data/README.md](data/README.md). Charts continue to be saved in `plots/`.

The replay compares self-consumption, a threshold rule using the previous completed price, and a price-blind evening export schedule (17:00–20:00 Sydney time). Its tariffs, solar generation, and household demand are still illustrative or modeled as described in [data/README.md](data/README.md).

`solaralpha.decision_time` demonstrates the agent-facing path: a policy receives current SOC and clock time plus only the previous completed interval's solar, load, and modeled prices. The original replay policies remain reference benchmarks; some use recorded current-interval solar/load. Future simulated trading agents should use the filtered runner.

## First independent multi-horizon price experiment

The four multi-horizon commands above build versioned labels, train ten independent direct XGBoost V2-A regressors, verify the frozen +60-minute V2-A result on its original eligible rows, and make plots. Use the existing pinned `requirements-ml.txt` environment. Each target is the NSW1 price for the **five-minute interval starting** at decision time plus 0, 5, 15, 30, 60, 120, 180, 360, 540 or 715 minutes. The +0-minute settlement price is unknown at decision time and is only a training/evaluation label. All models consume the same frozen 41 feature columns, which use completed observations strictly before the decision. Their two seasonal input columns remain anchored to the old +60-minute clock time; each horizon's previous-day baseline separately uses the observation 288 intervals before its own target, which is safely before the decision. That UTC 24-hour rule shifts relative to Sydney wall time on daylight-saving transition days.

The new labels and manifest are in `data/features/multi_horizon_v1/`; the models, metadata, predictions and scores are in `data/models/price_multi_horizon_v1/`; plots are in `plots/forecasting/multi_horizon_v1/`. The source feature files, original one-hour model and 17-model leaderboard are preserved. The source feature-origin universe already excludes the first training week without weekly history, 12 training origins whose old +60-minute label crossed into 2025, and the final 12 validation origins without an old +60-minute label. The new manifest reports horizon-specific eligibility and the intersection of all ten horizons. Training and January–June tuning use eligible rows for each horizon; comparative July–November plots and tables use the same common decision origins at all horizons. July–November remains reused development evaluation, and December 2025–February 2026 is untouched. These ten sparse forecasts are **not** a validated 144-point five-minute trajectory for MPC.

## Horizon-conditioned price comparison

The shared offline model learns `predicted_price = f(the same 41 historical features, forecast_horizon_minutes)` at the ten trained horizons only. Each common training decision contributes ten rows, one per horizon, in a single `float32` matrix. The current interval's settlement price and all other targets remain labels, never input columns. The original two seasonal feature columns retain their +60-minute clock alignment at every horizon. The `design` command records the exact V2-A tree settings, target/feature fingerprints and memory estimate before allocating the expanded matrix. The `train` command fits one absolute-error XGBoost ensemble using equal-horizon mean tuning MAE for checkpoint selection. The `evaluate` command checks frozen direct predictions, chooses a persistence/direct/shared hybrid using January–June tuning only, then scores the reused July–November development period. Plots and the detailed report compare only the ten trained, sparse offsets; this is not a validated 144-point MPC forecast.

Models, metadata, a frozen hybrid selection and per-horizon predictions are under `data/models/price_horizon_conditioned_v1/`. [Detailed comparison tables](data/HORIZON_CONDITIONED_RESULTS.md) and Matplotlib figures are generated separately. The original direct models, 17-model one-hour leaderboard, simulator and controller remain separate. The December 2025–February 2026 held-out period is untouched. No AEMO predispatch data enter the shared model. This experiment uses the already-pinned NumPy and XGBoost packages from `requirements-ml.txt`; no environment changes were needed.

## Ten-output sequence price experiment

The three offline sequence models reuse the frozen 41 decision-time-safe features and lazily slice 72-row historical windows. Each LSTM, GRU or causal TCN now emits ten unrestricted prices at the representative offsets +0 through +715 minutes. The unknown +0 settlement and all other future prices are labels only. The two historical seasonal input columns retain their original +60-minute alignment. The [fixed multi-output design](data/MULTI_OUTPUT_EXPERIMENT_SPEC.md) records mathematics, architecture sizes, chronological split checks, training-only scaling and CPU training settings. Its machine-readable `design.json` was saved before training.

Commands above fit and evaluate the models in a separate `data/models/price_multi_output_neural_v1/` directory, with [detailed results](data/MULTI_OUTPUT_RESULTS.md) and plots in `plots/forecasting/multi_output_neural_v1/`. A separate `data/models/multi_horizon_leaderboard.json` compares ten-horizon approaches; the 17-model one-hour leaderboard and its checkpoints are unchanged. July–November 2025 remains reused development evaluation. The held-out summer period, MPC and hardware are not accessed. The ten outputs are sparse and do not validate a full 144-price trajectory.

On common origins, TCN is the strongest new neural model by the equal-horizon January–June tuning MAE (0.05442 AUD/kWh), nearly tied with the frozen hybrid (0.05438). Direct XGBoost remains ahead on the reused July–November period (0.03087 versus TCN 0.03255). LSTM and GRU score 0.03142 and 0.03140 on that reused period. These scores do not establish a new independently tested model choice; details, including event detection and matched +60-minute single-output comparisons, are in the report.

## Complete 144-point price benchmark

The offline [fixed design](data/FULL_HORIZON_EXPERIMENT_SPEC.md) extends the exact five-minute interval-start target grid to all offsets from +0 through +715 minutes. The frozen 41 inputs and original +60-aligned seasonal columns are unchanged; +0 is a label only. Ten compatible direct XGBoost models are reused, while the other 134 train in resumable ranges with the same V2-A configuration. The compact causal TCN keeps its 72 × 41 input and uses a new unrestricted 144-price output head. A tuning-selected hybrid and a fixed +0/+5 persistence hybrid are scored on the same full-horizon common origins. The [detailed report](data/FULL_HORIZON_RESULTS.md), separate `data/models/full_horizon_leaderboard.json` and `data/models/price_full_horizon_v1/` hold metrics, trajectories, selections and source fingerprints. The forecasting interface in `solaralpha.price_forecasting.full_horizon_interface` validates ordered UTC timestamps and finite AUD/kWh outputs, and reports whether the latest completed reading is stale. A caller must inspect `input_valid` before using a forecast; this interface is not connected to MPC.

On 43,909 identical reused July–November origins, the equal-horizon mean MAE is **0.03804 direct XGBoost**, **0.03809 tuning-selected hybrid**, **0.03806 fixed hybrid** and **0.04080 TCN** AUD/kWh. The tuning-selected hybrid uses persistence at +0/+5/+10, but its small January–June tuning gain over direct reverses on reused evaluation. Both learned models compress realised 12-hour price ranges and miss new extreme spike onsets. The TCN is much smaller and faster for a prepared full trajectory, while direct has lower average price error. These remain offline development findings; the held-out summer period and MPC are untouched. All **127 tests pass**.

The full-horizon generated `.npy` arrays and comparison `.npz` archives are stored with Git LFS. On a fresh clone, run `git lfs install` and `git lfs pull` to retrieve their contents before reproducing the benchmark.

## First trading controller

`solaralpha.mpc_agent` runs a simple model predictive controller through the filtered decision-time path. Every five minutes it repeats the last completed solar, load, and tariff prices across a one-hour forecast, evaluates candidate actions (hold, balance predicted solar and load, maximum charge, maximum discharge), executes only the first request, and plans again at the next interval. It merges planned battery states into 0.25 kWh bins. The planner and environment use the same battery transition function, including the reserve, efficiency, power, and export limits.

The planner maximizes forecast export revenue minus import cost and battery wear, plus an assumed value for energy remaining after its horizon: `0.95 × $0.20 × ending battery kWh`. This matches the terminal-value assumption in the existing evaluation, but is not a calibrated value for the user's home. The forecast is deliberately basic; the current seven-day replay is an engineering check, not evidence that this controller saves money. The `--horizon` option changes the number of five-minute planning steps.

## Offline forecast diagnostic

`solaralpha.oracle_diagnostic` runs the original decision-time self-consumption and threshold rules, the unchanged persistence MPC, and three diagnostic MPC variants. The variants substitute recorded future household buy/sell prices, recorded future solar/load, or both into the same one-hour planner. Only the offline diagnostic modules supply those values; `mpc_action` still receives only the last completed readings. The run repeats on the observed seven-day sample and a counterfactual version whose three extreme spot-price intervals are capped at $1.10/kWh.

The console reports cash flow, net and terminal-adjusted reward, grid imports and exports, AC battery throughput (charge plus discharge), discharge wear cost, and final SOC. It also writes a policy comparison for the chosen `--plot-day` to `plots/oracle_comparison_YYYY-MM-DD_observed.svg` and `plots/oracle_comparison_YYYY-MM-DD_capped.svg`. These oracle cases are diagnostic forecasts within a finite planning horizon, not deployable agents or a whole-episode optimum.

## Planning-horizon diagnostic

`solaralpha.horizon_sensitivity` compares the decision-time rules with all-oracle MPC at selected horizons. One hour is 12 five-minute steps; the original one-hour default and planner search settings remain unchanged. It runs each requested horizon on both the recorded-price replay and the existing counterfactual capped-price replay, then writes `plots/horizon_sensitivity_YYYY-MM-DD_observed.svg` and its capped counterpart. The plots show one selected day's cumulative net reward, SOC, cumulative imports and exports, plus whole-week terminal-adjusted reward versus horizon.

The output includes mean and 95th-percentile wall-clock planning time per decision, whole-episode runtime, and an import breakdown. Imports during battery charging include both household demand and charging; the separate "charging increment" estimates the additional grid draw caused by charging. Imports while holding or discharging supply remaining household demand. At the end of the seven-day snapshot, oracle forecasts use recorded data only through the last interval and persistence beyond it. The `--timing-samples N` option times spread-out decisions at a fixed 50% SOC without running a financial backtest, useful for estimating the cost of longer horizons.

The default horizon comparison runs 1, 3, 6, and 12 hours. A full 24-hour run remains available with `--hours 24`, but was not run for this milestone because the unchanged dynamic program's timing sample suggests roughly six minutes per seven-day scenario, with substantial wall-clock variability. No 24-hour financial result is inferred from that sample; details are in [PROGRESS.md](PROGRESS.md).

## Internal terminal-value diagnostic

The planner's internal battery value can now vary independently of evaluation. The planner adds `0.95 × internal_value × ending stored kWh` to its forecast reward; the evaluation adjustment always uses `$0.20/kWh` and the change in stored energy over the whole episode. `mpc_agent` and `oracle_diagnostic` accept `--internal-terminal-value` while retaining the earlier `$0.20/kWh` default. This changes decisions, not the physical transition or evaluation formula.

`solaralpha.terminal_sensitivity` runs all-oracle MPC at 1, 6, and 12 hours for six internal values from `$0.00` to `$0.40/kWh`. It writes each result and a selected-day trace to `data/derived/terminal_sensitivity_results.json` as it completes, so an interrupted sweep resumes without rerunning completed settings. Identical `$0.20` cases reuse the rounded, input-hash-checked results in `data/derived/horizon_reference.json`. Use `--no-reference --pairs 1:0.20` to recompute a reference case when an exact trace is needed. The plots include reward and import heatmaps, SOC/action comparisons, and adjusted reward versus battery throughput. These are diagnostics on the same seven-day replay, not a separate validation set for choosing a final controller.

## Whole-episode perfect-foresight benchmark

This offline experiment uses HiGHS through `highspy` (an optional pinned dependency; it brings NumPy). Create a local virtual environment and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-optimizer.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m solaralpha.perfect_foresight
```

The runner solves a mixed-integer linear program over all 2,016 recorded five-minute intervals for observed and capped prices. It allows continuous battery power, enforces the simulator's energy balance, efficiencies, limits, exclusive battery and grid directions, and forced-only solar curtailment. It includes discharge wear and the same **single** $0.20/kWh final-minus-initial battery energy adjustment used by evaluation. It replays the proposed actions through `BatteryEnv`, reports solver status, objective bound, gap, runtime, and replay error, and compares the six policies. Exact prior 12-hour $0.10 MPC results are reused only after input hashes are checked; they are recomputed if that optional checkpoint is absent. The rounded $0.20 reference is always recomputed. Results are saved to `data/derived/perfect_foresight_results.json`, with selected-day SVGs in `plots/`.

The optimiser reads the complete replay and is not a deployable agent. These seven days are a development diagnostic, and the solar proxy, load, tariff, wear, and terminal value remain illustrative.

## First forecast-driven MPC financial comparison

The offline [fixed design](data/FORECAST_MPC_EXPERIMENT_SPEC.md) connects the saved 144-point forecasts to the unchanged 12-hour MPC. It evaluates three previously inspected July, September and November 2025 development days with ordinary, negative and spike price conditions. All five MPC price inputs use the same previous-completed-interval solar/load persistence, battery, illustrative spot-linked tariff, 0.25 kWh state bins and $0.20/kWh internal terminal value. Forecasts determine actions; only recorded interval conditions determine settlement. The 17-model and full-horizon forecasting leaderboards are unchanged. Run in the existing environment:

```powershell
.\.venv\Scripts\python.exe -m solaralpha.forecast_mpc_experiment --smoke-only
.\.venv\Scripts\python.exe -m solaralpha.forecast_mpc_experiment
.\.venv\Scripts\python.exe -m solaralpha.forecast_mpc_report
.\.venv\Scripts\python.exe -m solaralpha.forecast_mpc_plots
```

The full run checkpoints each day/scenario in `data/derived/forecast_mpc_v1/results.json`; rerunning resumes completed entries with the same fixed design. It also runs a genuine $1.10/kWh capped-price counterfactual with rebuilt historical price features and replanned actions. The [financial report](data/FORECAST_MPC_RESULTS.md) gives gross revenue, import expense, wear, net and terminal-adjusted profit, baseline differences, cycling, solar use, forecast errors, runtime and solver status. Six Matplotlib figures are in `plots/forecasting/forecast_mpc_v1/`.

Across the three separate daily episodes, the tuning-selected hybrid earns **$30.64 adjusted** at recorded prices, below the decision-time threshold's **$33.11**. After capping the four extreme 26 November intervals and replanning, the threshold earns **$1.11 adjusted** while the best MPC price input, TCN, earns **−$0.10** in the three-day sum. On the ordinary and negative-price days, no forecast-driven MPC beats decision-time self-consumption. The spike-day revenues therefore cannot establish ordinary-market profitability. These figures are modeled cash flows and terminal adjustments, not the user's electricity bill or independent test results. No held-out summer data, AEMO predispatch, reactive override or hardware was used.

## Dynamic MPC terminal value diagnostic

The offline [prespecified design](data/DYNAMIC_TERMINAL_SPEC.md) compares the unchanged 12-hour MPC with fixed $0.20 and $0.15 internal energy values, a forecast-derived linear value, and a six-hour seasonal continuation value. The continuation calculation uses the previous day's completed observations for the six hours beyond the main horizon, then solves the existing battery economics backward on a 0.25 kWh energy grid. A tail-derived linear secant separates the effect of additional seasonal information from the shape of the continuation value. The evaluator always retains its separate $0.20/kWh final-energy adjustment. Run with the existing NumPy and Matplotlib environment:

```powershell
.\.venv\Scripts\python.exe -m solaralpha.dynamic_terminal_experiment --smoke-decisions 12
.\.venv\Scripts\python.exe -m solaralpha.dynamic_terminal_experiment --stage all
.\.venv\Scripts\python.exe -m solaralpha.dynamic_terminal_report
```

The full run checkpoints new policies in `data/derived/dynamic_terminal_v1/results.json` and reuses fingerprint-checked fixed controls. It compares the original three development days under observed and capped prices and five prespecified 48-hour development windows. The [results report](data/DYNAMIC_TERMINAL_RESULTS.md) records financial, physical and runtime metrics, same-state decisions and approximation limits. Plots are in `plots/dynamic_terminal_v1/`. The experiment does not train forecasts or use the held-out summer period.

## MPC numerical audit and first solar forecast

The offline [fixed design](data/SOLAR_FORECAST_EXPERIMENT_SPEC.md) first audits six saved same-state MPC decisions at 0.25, 0.125 and 0.05 kWh state resolution. It normalizes the direct 18-hour objective and the 12-hour continuation objective by the same reserve-state tail constant, checks alternative within-bin pruning, and solves two small continuous-action HiGHS references. The [audit report](data/MPC_NUMERICAL_AUDIT.md) documents predicted objective gaps and solver limits. The original 12-hour controller and provisional fixed $0.15/kWh internal terminal value remain unchanged.

The solar experiment reads the existing January 2023–November 2025 processed history. Its target is the **modeled AC solar proxy** derived from retrospective ERA5 irradiance, not measured home-panel production or a genuinely issued weather forecast. Four decision-time baselines and one compact horizon-conditioned XGBoost model each issue 144 five-minute-start forecasts over 12 hours. The [feature dictionary](data/SOLAR_FEATURE_DICTIONARY.md) spells out the timestamp and availability assumptions; no target-time weather appears in inputs. Run with the existing pinned XGBoost, NumPy, Matplotlib and optional HiGHS dependencies:

```powershell
.\.venv\Scripts\python.exe -m solaralpha.mpc_numerical_audit
.\.venv\Scripts\python.exe -m solaralpha.mpc_numerical_report
.\.venv\Scripts\python.exe -m solaralpha.solar_forecasting.experiment design
.\.venv\Scripts\python.exe -m solaralpha.solar_forecasting.experiment train
.\.venv\Scripts\python.exe -m solaralpha.solar_forecasting.evaluation
```

The [solar results](data/SOLAR_FORECAST_RESULTS.md) include aggregate, daylight, 144-horizon, cloudy/clear, ramp, sunrise/sunset and daily-energy diagnostics. The tuning-selected solar XGBoost reaches **0.288 kW MAE** versus **0.307 kW** for the strongest baseline; reused July–November development MAE is **0.299 versus 0.320 kW**. The baseline has slightly lower daily-energy error. Saved design, model, selection, scores and profile are under `data/models/solar_forecast_v1/`; plots are under `plots/forecasting/solar_v1/`. The validated interface returns ordered timestamps, bounded kW, model identity and freshness status. The held-out summer data and earlier price models/financial results were untouched.

## Solar forecasts in offline MPC

The [fixed financial design](data/SOLAR_MPC_EXPERIMENT_SPEC.md) feeds the saved solar XGBoost model, clear-sky-adjusted persistence, a tuning-selected single-crossover hybrid and a separate night-masked persistence control into the unchanged 12-hour MPC. Original unmasked solar persistence remains the primary control. All use the same frozen price hybrid, load persistence, battery settings and hypothetical tariff. Only the offline runner can substitute future solar for an oracle diagnostic. Solar source values are still the modeled ERA5 proxy, not panel telemetry. An invalid or stale solar response explicitly falls back to the original completed-reading persistence input.

```powershell
.\.venv\Scripts\python.exe -m solaralpha.solar_mpc_experiment --stage smoke
.\.venv\Scripts\python.exe -m solaralpha.solar_mpc_experiment --stage all
.\.venv\Scripts\python.exe -m solaralpha.solar_mpc_experiment --finalize
.\.venv\Scripts\python.exe -m solaralpha.solar_mpc_plots
.\.venv\Scripts\python.exe -m solaralpha.solar_mpc_report
```

The run saves a resumable, input-fingerprinted checkpoint under `data/derived/solar_mpc_v1/`. The [financial report](data/SOLAR_MPC_RESULTS.md) distinguishes cash, operating reward and evaluator-adjusted reward on the original observed/capped days and five existing contiguous 48-hour development windows. No price/solar model is retrained and no hardware is connected.

## Five-window economic opportunity and demand-forecast benchmark

The offline [fixed design](data/ECONOMIC_DEMAND_EXPERIMENT_SPEC.md) uses the existing certified perfect-foresight MILP on the five previously specified contiguous 48-hour development windows. It verifies and reuses the saved self-consumption, threshold and solar-MPC actions, and adds a no-battery reference. The [economic report](data/ECONOMIC_OPPORTUNITY_RESULTS.md) separates the whole-episode optimum from finite-horizon oracle MPC and explains tariff break-even spreads, negative-price/low-solar opportunities, grid charging, wear and terminal energy. The provisional controller remains the original solar-persistence 12-hour MPC with fixed $0.15/kWh internal value, 0.25 kWh energy bins and frozen price hybrid.

The [demand report](data/DEMAND_FORECAST_RESULTS.md) audits the **modeled** household demand in historical preprocessing and compares four decision-time baselines with one compact 144-point horizon-conditioned XGBoost model. It includes full per-horizon scores, daily energy and peak errors, conditional low/high-load scores and plots. The model was initially benchmarked separately, then connected only in the later offline combined-MPC experiment below. The monthly generator seed makes the simulated noise pattern repeat across years; these scores do not estimate accuracy on the user's actual household telemetry.

Run the two reproducible offline experiments in the existing pinned environment:

```powershell
.\.venv\Scripts\python.exe -m solaralpha.economic_opportunity
.\.venv\Scripts\python.exe -m solaralpha.demand_forecasting.experiment design
.\.venv\Scripts\python.exe -m solaralpha.demand_forecasting.experiment train
.\.venv\Scripts\python.exe -m solaralpha.demand_forecasting.experiment evaluate
.\.venv\Scripts\python.exe -m solaralpha.economic_demand_report
.\.venv\Scripts\python.exe -m solaralpha.economic_demand_plots
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

The economic audit checkpoints proof and replay metadata under `data/derived/economic_opportunity_v1/`; the demand design, model, training-only profile and scores are under `data/models/demand_forecast_v1/`. Matplotlib figures are in `plots/economic_demand_v1/`. Only January 2023–November 2025 development history was read; the held-out summer period remains untouched.

## Combined forecasts and demand-noise robustness in offline MPC

The [combined-MPC fixed design](data/COMBINED_MPC_EXPERIMENT_SPEC.md) compares original solar/demand persistence, frozen solar hybrid alone, saved demand XGBoost alone and both together under the same frozen price forecast and unchanged 12-hour MPC. It also includes a training-calendar demand baseline, matched rules, five-window oracle diagnostics and the existing certified whole-episode MILP. The [combined report](data/COMBINED_MPC_RESULTS.md) separates forecast quality from realised financial performance and records physical flows, battery wear, SOC and runtime. Future observations are accessible only in the offline oracle runner. The saved demand forecast changes the MPC plan; physical transitions and settlement always use the realised modeled load.

The [independent-noise design](data/DEMAND_NOISE_ROBUSTNESS_SPEC.md) creates a separately versioned demand path with the same deterministic formula and independent timestamp-keyed Gaussian noise. It trains a separate demand XGBoost artifact with the same architecture and chronological partitions, then compares matched policies and a new certified MILP on selected alternative paths. The [noise report](data/DEMAND_NOISE_ROBUSTNESS_RESULTS.md) describes its limits. Neither experiment measures actual household load or touches the held-out summer period.

The four-way tuning comparison retains original solar and demand persistence as the provisional control. Combined inputs substantially improve net-demand MAE but do not improve adjusted reward across the five selected 48-hour windows. An all-oracle 12-hour MPC remains below the certified continuous-action whole-episode MILP, so forecast quality is only one part of the remaining gap.

Run from the project root in the existing pinned environment:

```powershell
.\.venv\Scripts\python.exe -m solaralpha.combined_mpc_experiment --stage smoke
.\.venv\Scripts\python.exe -m solaralpha.combined_mpc_experiment --stage all
.\.venv\Scripts\python.exe -m solaralpha.combined_mpc_experiment --stage oracles
.\.venv\Scripts\python.exe -m solaralpha.combined_mpc_diagnostics
.\.venv\Scripts\python.exe -m solaralpha.demand_forecasting.independent_noise build
.\.venv\Scripts\python.exe -m solaralpha.demand_forecasting.independent_noise train
.\.venv\Scripts\python.exe -m solaralpha.demand_forecasting.independent_noise evaluate
.\.venv\Scripts\python.exe -m solaralpha.demand_noise_financial
.\.venv\Scripts\python.exe -m solaralpha.combined_mpc_report
.\.venv\Scripts\python.exe -m solaralpha.combined_mpc_plots
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

The combined checkpoint and diagnostics are under `data/derived/combined_mpc_v1/`; the independent-noise data and financial results are under `data/derived/demand_noise_v1/`, with its model saved separately. Matplotlib figures are under `plots/combined_mpc_v1/`. The original price, solar, demand and financial artifacts remain frozen.

## Continuous financial development backtest

The [fixed design](data/CONTINUOUS_FINANCIAL_EXPERIMENT_SPEC.md) compares nine matched policies over four 14-day continuous Sydney episodes in February, May, August and November 2025. Battery energy carries across midnight. The same frozen price, solar and demand models, original MPC settings, hypothetical tariff and simulator physics remain in place. The [financial report](data/CONTINUOUS_FINANCIAL_RESULTS.md) puts export receipts, import expense, cash and return after wear ahead of the secondary terminal-adjusted comparison. It also reports a separate causal 48-hour closing extension to equalise stored battery energy. The [starting-energy sensitivity](data/START_ENERGY_SENSITIVITY_SPEC.md) is restricted to two matched 48-hour segments.

Combined solar-hybrid/demand-XGBoost MPC improved net return over the original persistence MPC by **$3.87** across the two separately started tuning episodes and **$8.49** across the two reused development episodes. With every battery policy physically returned to 15 kWh in the common extension, the corresponding differences were **$3.61** and **$8.54**. The user approved promoting the **combined MPC as the provisional simulation controller**; the original remains a frozen benchmark. These are modeled development outcomes under an illustrative tariff, without independent held-out testing. The 14-day November equal-energy MILPs exceeded the solver time budget, while all 12 first-48-hour MILPs certified. See the report for cash, wear, ordinary/spike separation, full solver status, energy and runtime.

The earlier combined-report prose omitted discharge efficiency. The implemented evaluator uses `net + 0.95 × $0.20/kWh × (final − initial stored kWh)`; MPC uses `0.95 × $0.15/kWh × planned ending stored kWh`. The documentation has been corrected without changing earlier numbers. The offline MILP can now also maximise cash or net return subject to final energy equalling initial energy. Those additional objectives do not change its prior default behavior.

Run in the existing pinned environment; the long MPC policies checkpoint independently by episode, and the saved 144-point price forecasts are reused:

```powershell
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial prepare
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial benchmark
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial run --episode feb
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial run --episode may
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial run --episode aug
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial run --episode nov
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial close
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial merge
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial_milp
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial_milp --short-only
.\.venv\Scripts\python.exe -m solaralpha.continuous_start_sensitivity
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial_report
.\.venv\Scripts\python.exe -m solaralpha.continuous_financial_plots
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

Forecast caches, episode checkpoints, compressed traces, solver proofs and daily financial CSV are under `data/derived/continuous_financial_v1/`; Matplotlib figures are in `plots/continuous_financial_v1/`. HiGHS uses the already pinned optional `requirements-optimizer.txt`. These remain development diagnostics using modeled household demand and solar proxy; no held-out summer data or hardware is accessed.
The MILP runner resumes certified checkpoints. `--short-only` produces certified matching 48-hour opportunity cases; `--retry-uncertified` retries only uncertified cases, retaining their prior attempts.

## Causal reactive trading diagnostic

The [fixed design](data/REACTIVE_TRADING_EXPERIMENT_SPEC.md) compares a small optional reactive layer with the frozen combined MPC on the same four 14-day development episodes. It evaluates physically feasible charge/discharge alternatives using completed household price, solar and load readings; the hidden current interval still determines settlement. Additional price-signal delays of five and ten minutes test stale information. The original persistence MPC, decision-time threshold and self-consumption policies remain matched benchmarks. The [reactive results](data/REACTIVE_TRADING_RESULTS.md) include equal-energy closing, fixed-action wear sensitivity, the previously studied 26 November observed/capped day and full-16-day offline MILP bounds. The reactive layer is experimental; the combined MPC remains provisional unless the prespecified tuning gate supports promotion.

```powershell
.\.venv\Scripts\python.exe -m solaralpha.reactive_experiment tuning
.\.venv\Scripts\python.exe -m solaralpha.reactive_experiment select
.\.venv\Scripts\python.exe -m solaralpha.reactive_experiment selected
.\.venv\Scripts\python.exe -m solaralpha.reactive_experiment day
.\.venv\Scripts\python.exe -m solaralpha.reactive_experiment milp
.\.venv\Scripts\python.exe -m solaralpha.reactive_report
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

The scripts checkpoint independently under `data/derived/reactive_trading_v1/`. Matplotlib figures are saved in `plots/reactive_trading_v1/`. The day counterfactual uses re-inferred forecasts from capped historical price features and capped settlement; the full four-episode capped forecast rebuild is deferred.

## Forecast-driven MILP-MPC audit

The [fixed design](data/FORECAST_MILP_MPC_SPEC.md) and [results](data/FORECAST_MILP_MPC_RESULTS.md) compare the unchanged combined DP-MPC with a continuous-action HiGHS controller using exactly the same frozen 144-step price, solar and demand forecasts. The MILP controller acts on only the first planned step and replans from the next decision view; future realised observations enter only the isolated oracle diagnostic. A verified solver failure falls back to the original DP; corrupt forecasts trigger a logged hold. The five-window development financial gate failed, so the combined DP remains provisional and the longer 14-day MILP-controller runs were not launched.

```powershell
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_experiment prepare
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_experiment sample
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_audit audit
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_audit budget
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_financial windows
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_financial gate
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_financial oracle
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_report
.\.venv\Scripts\python.exe -m solaralpha.forecast_milp_plots
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

The cache, source hashes, decision logs, result JSON and PNG figures are under `data/derived/forecast_milp_mpc_v1/`. HiGHS is already pinned in `requirements-optimizer.txt`; no new dependency or interpreter change is required. Cached forecast lookups exclude live model inference and market publication delay, so measured decision time is an offline benchmark.

## Advanced price forecasting: four-horizon diagnostic

The [fixed design](data/ADVANCED_PRICE_FORECAST_SPEC.md), [six-feature dictionary](data/ADVANCED_PRICE_FEATURE_DICTIONARY.md) and [results](data/ADVANCED_PRICE_FORECAST_RESULTS.md) document a causal feature ablation, conditional-mean and five-quantile XGBoost, and a conjugate Bayesian price-residual model. They compare four exact offsets (+15, +60, +360 and +715 minutes) with the frozen direct model and simple baselines on matched January–June tuning and reused July–November development decisions. The six new columns live in separately fingerprinted arrays; the original 41-feature files and all financial policies remain intact.

The best new feature set improved four-horizon mean tuning MAE by just **0.062%**. The fixed expansion gate failed, so no new 144-point price model or financial controller comparison was run. The existing combined DP-MPC remains provisional, and financial benefit from these candidate forecasts is **not measured**. The 10–90% quantile intervals undercovered longer-horizon and expensive-price outcomes. All financial returns elsewhere in this repository remain modeled development results under an illustrative tariff, with modeled household demand and solar.

```powershell
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_features
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment train
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment tune
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment evaluate
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment baselines
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_plots
```

The commands verify and reuse saved models and fingerprinted inputs. Result JSON is in `data/models/advanced_price_v1/` and figures are in `plots/forecasting/advanced_price_v1/`. The held-out December 2025–February 2026 dataset is untouched.

## Historical data pipeline (earlier January 2025 smoke test)

The default downloader fetches and processes **only Sydney-local January 2025**. It uses AEMO's December 2024 boundary file and January 2025 NSW1 monthly price/demand file, plus one explicitly pinned Open-Meteo ERA5 hourly response. Existing raw bytes are never overwritten; `data/raw/source_manifest.json` records source URLs, SHA-256 checksums, sizes, and download metadata. Repeated runs verify cached bytes and make no network requests. It uses the standard library plus `tzdata` on Windows for `zoneinfo` daylight-saving rules; install the pinned package with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
.\.venv\Scripts\python.exe -m solaralpha.historical_pipeline --plan
.\.venv\Scripts\python.exe -m solaralpha.historical_pipeline
.\.venv\Scripts\python.exe -m solaralpha.historical_pipeline --process-only
.\.venv\Scripts\python.exe -m solaralpha.pipeline_diagnostics
```

The processed UTC-ordered five-minute CSV, quality report, summary statistics and old-replay comparison are in `data/processed/`. The two diagnostic SVGs are in `plots/`. See [data/DATA_DICTIONARY.md](data/DATA_DICTIONARY.md) for units, availability and chronological train/validation/test boundaries, and [data/SOURCE_RESEARCH.md](data/SOURCE_RESEARCH.md) for possible future renewable and issued-forecast feeds. This section documents the earlier smoke test; the train/validation expansion and first baselines are described above and in [data/FORECASTING_RESULTS.md](data/FORECASTING_RESULTS.md).

## AEMO forecast archive feasibility

The offline [AEMO forecast feasibility report](data/AEMO_FORECAST_FEASIBILITY.md) documents official P5MIN and 30-minute predispatch archives, a January 2025 raw-file smoke test, timestamp and publication limitations, and proposed future features. It finds that P5MIN has no forecast for the existing exact five-minute target starting at `t+60` on the sampled decisions. The ordinary `DATA/` monthly 30-minute tables do not preserve issued vintages. No forecast model, MPC agent or 17-model leaderboard entry was changed.

The follow-up [matched horizon report](data/AEMO_HORIZON_RESULTS.md) identifies a separate complete predispatch archive that *does* preserve half-hour forecast vintages. It scores exact P5MIN targets from 0 to 60 minutes and complete predispatch against explicit realised half-hour averages for 1, 3, 6 and 12 hours. All scores are exploratory and conditional on assumed publication delays; neither the exact +60-minute P5MIN gap nor the 17-model leaderboard changed.

To reproduce the bounded smoke test with the existing Python environment (standard library only):

```powershell
.\.venv\Scripts\python.exe -c "from solaralpha.aemo_forecast_archive import fetch_tables; fetch_tables()"
.\.venv\Scripts\python.exe -m solaralpha.aemo_forecast_coverage
.\.venv\Scripts\python.exe -m solaralpha.aemo_forecast_diagnostic
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```
