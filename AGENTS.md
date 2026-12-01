# SolarAlpha — project context and working instructions

## Goal
Build an autonomous residential solar/battery electricity trading agent for a home in Sydney, NSW, Australia. The eventual goal is to maximize net financial benefit in the Australian electricity market (especially summer), using battery storage, solar generation, household demand, time of day, and electricity prices. The user has solar and enough battery storage for roughly a day of household consumption, but actual hardware specifications are not yet known.

## Scope and teaching style
- Simulation first. Do not connect to actual batteries, inverters, retailer accounts, or live trading/control APIs until explicitly requested in a later phase.
- Act as a step-by-step ML engineering mentor. Explain concepts, equations, design choices and code changes; keep milestones small and runnable. Do not silently build the entire project at once. Ask the user to review each milestone before moving on.
- Use Python 3.10+ initially; start simple, add dependencies only when useful. Use reproducible seeds and tests; keep experiments and assumptions documented. Inspect existing files before editing, and preserve working behavior unless a change is justified.

## Current phase: offline forecasting within the simulated environment
The initial `solaralpha/solar_sim.py` is a standard-library-only simulator supplied in a previous ChatGPT conversation. It includes Config, Observation, synthetic data generation, BatteryEnv, baseline self-consumption and threshold trading, and evaluation. The project now also has historical AEMO/Open-Meteo preprocessing, 17 one-hour NSW wholesale-price forecasting approaches, ten-horizon direct and horizon-conditioned XGBoost experiments, ten-output LSTM/GRU/TCN experiments, a complete 144-point direct XGBoost/TCN price benchmark, offline forecast-driven MPC financial and bottleneck comparisons, a dynamic terminal-value diagnostic, and offline AEMO predispatch archive and horizon diagnostics. The financial runners connect frozen forecasts to MPC only for historical simulation; no model or controller controls hardware. See `PROGRESS.md`, `data/DYNAMIC_TERMINAL_RESULTS.md`, `data/MPC_BOTTLENECK_RESULTS.md`, `data/FORECAST_MPC_RESULTS.md`, `data/FORECASTING_RESULTS.md`, `data/FULL_HORIZON_RESULTS.md`, `data/MULTI_HORIZON_RESULTS.md`, `data/HORIZON_CONDITIONED_RESULTS.md`, `data/MULTI_OUTPUT_RESULTS.md` and `data/AEMO_HORIZON_RESULTS.md` for results and limits.

Hypothetical initial configuration (not actual equipment specifications):
- Sydney summer; 10 kW solar, 30 kWh usable battery, 5 kW max AC charge/discharge, 5 kW grid export limit.
- 20% minimum battery reserve, 50% initial SOC, 95% charge and discharge efficiency (90.25% round-trip), 5-minute intervals (288 per day).
- Approx. 25 kWh daily household demand, variable morning/evening loads and heat-related cooling; variable solar/clouds; synthetic wholesale-linked retail buy/sell prices, negative midday export prices and occasional evening spikes.
- Positive action = charging power (kW); negative = discharging; zero = hold. Distinguish kW from kWh. Battery energy update: E_next = E + eta_charge * charge_kw * dt - discharge_kw * dt / eta_discharge.
- Enforce physical constraints independently of agent reward: capacity, reserve, charge/discharge limits, grid export limit, energy conservation, and solar curtailment when necessary. No simultaneous charging/discharging or artificial simultaneous import/export. Verify actual executed action, not just requested action.
- Net objective = export revenue minus import cost minus modeled battery wear; track cash flow separately from degradation and value of terminal stored energy. Compare policies fairly on the same data and initial SOC, with consistent terminal SOC or adjustment. Prices in AUD/kWh; energy in kWh. Synthetic prices are not retailer quotes or actual historical market data.

## Roadmap (incremental)
1. Validate simulator, add tests and visualise individual days (solar, demand, prices, SOC, grid flow, actions and reward). Establish simple baseline policies.
2. Add historical NSW1 AEMO prices, weather and realistic consumption/solar data; handle timestamps, units, local retail tariffs and daylight saving. Synthetic data remains useful for controlled testing.
3. Improve rule-based and fixed-schedule benchmarks.
4. Develop forecasts using only decision-time-available information and chronological train/validation/test splits. The completed one-hour comparisons, ten-horizon experiments and first full 144-point price benchmark establish starting benchmarks. Additional market features, advanced architectures, probabilistic forecasts, ensembles and trading-controller integration require later, separately reviewed milestones. Household demand and solar forecasting remain later work. Keep AEMO predispatch optional under the architecture principle below.
5. Implement model predictive control (MPC) with constrained optimization (e.g. CVXPY/HiGHS), using rolling forecasts. Use a perfect-foresight optimizer as a non-deployable upper benchmark.
6. Wrap simulator in Gymnasium, experiment with continuous-action RL (PPO/SAC via Stable-Baselines3), and compare with MPC; do not assume RL wins. Train only in simulation, enforce hard constraints, and evaluate across unseen seeds and market regimes.
7. Backtest with identical scenarios; report total electricity cost/revenue, net benefit vs self-consumption, battery wear/throughput, reserve compliance, and robustness to negative prices/spikes and imperfect forecasts.
8. Live paper trading (later), then hardware deployment (later, explicit approval only). Future interfaces may include Amber pricing, inverter/Home Assistant control, Solcast/Open-Meteo forecasts. Hardware compatibility, tariff/retailer and supported control interfaces remain unresolved. Use manual override, fail-safe fallback and no competing battery controllers.

## Current review gate
The offline dynamic terminal-value diagnostic is complete. Stop for user review. The tuning-selected fixed $0.15/kWh internal value remains a provisional control: the new six-hour seasonal continuation and final-hour linear heuristic did not improve the reused development adjusted-reward total, and the backward/forward planning approximations can disagree on same-state first actions. Do not retune the MPC, retrain forecasts, add market features or architectures, implement reactive spike trading, perform RL or connect to hardware without a later reviewed milestone. Continue to defer the full 35-month predispatch archive download and expanded predispatch feature experiment. Preserve all completed AEMO research, parsers, January archives, diagnostics and tests, all 17 one-hour forecasting approaches, sparse-horizon models and leaderboards, full-horizon artifacts and leaderboard, the frozen earlier financial benchmarks, and the December 2025-February 2026 held-out summer data. See `data/DYNAMIC_TERMINAL_SPEC.md` and `data/DYNAMIC_TERMINAL_RESULTS.md` for this development-only financial diagnostic.

### Forecast-source architecture

SolarAlpha's primary forecasting system must operate independently of AEMO predispatch forecasts. January development diagnostics found standalone AEMO forecast MAE above matched persistence at every scored horizon; AEMO does not guarantee continuous availability or accuracy; and P5MIN does not cover the existing exact +60-minute five-minute target under tested decision-time assumptions or a 12-hour MPC horizon. These findings reduce predispatch priority without invalidating the preserved source research.

Predispatch may later provide optional predictive information only if matched experiments demonstrate a benefit. Retain a separate independent forecasting model whenever testing a predispatch-enhanced model. Explicitly represent missing and stale forecasts, and test simulated outages, publication delays and fallback behavior before any operational use. Do not make the primary prediction or a safe fallback depend on receipt of a predispatch feed.

### Trading design principles

Prioritise measured financial benefit from ordinary electricity price movements. The trading agent must not depend on rare extreme spikes for its value, and dedicated spike prediction is not a prerequisite for completing it. A later, separately reviewed reactive mechanism may exploit an unexpected opportunity once its price is observable, provided battery availability and physical constraints permit. Do not implement a reactive override during the first forecast-driven MPC financial comparison. AEMO predispatch remains optional under the independent forecast-source principle above.

### Forecasting model comparison

The project has compared Ridge/Lasso regression, Random Forest, LightGBM, CatBoost, LSTM, GRU and TCN with the XGBoost and simple baselines. XGBoost V2-A remains the provisional one-hour tuning-MAE leader, with LightGBM and CatBoost competitive boosting alternatives and GRU the leading initial single-output neural network. The ten-horizon direct/shared XGBoost and ten-output neural studies remain separately recorded. In the first complete 144-point study, the tuning-selected hybrid has the lowest common-origin tuning mean MAE by a small margin, while direct XGBoost has the lowest mean on reused July-November evaluation. The 144-output TCN is substantially smaller and faster at prepared-input inference but has worse mean MAE; it shows stronger negative-price F1 at some longer horizons. N-HiTS, Temporal Fusion Transformer, PatchTST, additional market features, probabilistic and Bayesian forecasts, and ensembles remain later, separately reviewed research directions. No such model or feature was added to the first financial comparison.

Evaluate models fairly using consistent chronological data partitions, decision-time information boundaries, forecast horizons and evaluation metrics.

Compare both statistical forecasting accuracy and downstream financial performance when integrated with MPC. Include computational efficiency, battery degradation and robustness.

Do not assume more complex models are necessarily better. Introduce each architecture incrementally, explaining its mathematics, training process, advantages and limitations before moving to the next experiment.

Preserve the held-out summer dataset until model and controller selection is complete.
