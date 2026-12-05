# Advanced price forecasting: bounded development experiment

The [fixed experiment design](ADVANCED_PRICE_FORECAST_SPEC.md) was recorded before training or inspecting the new results. The original 41-feature and 144-horizon direct models, simulator, solar/demand forecasts, and combined DP-MPC were unchanged. This is a **four-horizon diagnostic**, not a new 144-step controller or an independent test. The selection was frozen from January–June 2025 tuning before July–November reused-development evaluation. The held-out December 2025–February 2026 period was not loaded.

## Inputs, targets, and safeguards

The four exact target interval starts are **+15, +60, +360, and +715 minutes** from decision time. At each decision, only completed prices and NSW1 regional demand through `[t−5,t)` enter the new features. The target is the realised five-minute NSW1 wholesale price at `t+h`, in AUD/kWh. Full-trajectory common-origin matching leaves **49,838 tuning** and **43,909 reused-evaluation** decisions at every reported horizon. Training remains January 2023–December 2024, with targets required to stay inside their chronological split; January 13–19 development-week origins and targets are excluded. The [six-column dictionary](ADVANCED_PRICE_FEATURE_DICTIONARY.md) and checksummed `data/features/advanced_price_v1/` arrays record the new input contract. The frozen 41 columns still include the two originally **+60-minute-aligned previous-day/week** price features. They remain unchanged, so they are historical information but are not realigned to each new horizon.

The original 41 already include lagged prices, trailing price standard deviation and range, recent price changes, demand lags, demand changes, and calendar/season indicators. The new price ablation adds negative-price frequencies/duration and mean absolute five-minute movement; the demand ablation adds one-hour demand level and one-day change. This tests additions to an already informative baseline, rather than comparing against an empty feature set. No retrospective solar proxy, weather reanalysis, revised later price, current settlement price, or label is a predictor. The latest-completed AEMO observation is assumed available with zero extra delay, as in the existing pipeline; the historical monthly files do not prove first-publication timing.

The 47-column `float32` training design matrix is approximately **39.3 MB** for 208,800 origins; the six-column extension alone is approximately **5.0 MB**. Existing large target matrices remain memory mapped, and the feature extension is stored separately from the frozen 41-column files. Feature ablations construct only the chosen columns for one fit at a time. No simple ensemble was selected because the sparse tuning comparisons did not justify a new combined point forecast under the prespecified expansion gate.

Official AEMO [dispatch data documentation](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/market-management-system-mms-data/dispatch), [DISPATCHREGIONSUM model](https://visualisations.aemo.com.au/aemo/di-help/Content/Data_Model/MMS_Data_Model_Upgrade_Report_53.pdf), and [unit SCADA table](https://visualisations.aemo.com.au/aemo/nemweb/MMSDataModelReport/Electricity/MMS%20Data%20Model%20Report_files/MMS_123.htm) identify candidate renewable, unit-availability and interconnector fields for a later feature milestone. The [dispatch timing fact sheet](https://www.aemo.com.au/-/media/files/electricity/nem/market-operations/dispatch-timing---fact-sheet.pdf?rev=db60f6eaf19c436d97cc349ed941694a&sc_lang=en) describes operational publication timing, but does not certify the first availability of every archived value in our 2023–2025 period. These fields were therefore not downloaded or joined here. The independent price model does not require predispatch.

## Methods and mathematics

**Median, mean and quantile XGBoost.** A tree ensemble adds a fitted tree to its current prediction at each boosting round. The existing direct model and the price/demand/full feature ablations minimise absolute error, which targets a conditional median. The new mean model minimises squared error, which targets a conditional mean and gives an error of magnitude `e` weight proportional to `e²`. The five-output quantile model minimises pinball loss for `τ ∈ {.10,.25,.50,.75,.90}`:

`Lτ(y,q) = max(τ(y−q), (τ−1)(y−q))`.

Its `τ=.50` output is a candidate point forecast. These are **marginal** horizon-specific quantiles, not a joint 144-step price scenario. All new XGBoost fits retain the frozen V2-A tree depth, learning rate, subsampling, regularisation, 1,000-round budget, seed 42 and tuning-only early stopping where compatible. The mean model uses `reg:squarederror`/RMSE, the median models `reg:absoluteerror`/MAE, and the five-output model `reg:quantileerror`/quantile loss. No target was clipped, spike removed or sample weighted. Five quantiles have more output capacity and cost than a single direct median model.

**Bayesian residual model.** For each horizon and cell indexed by Sydney season, four-hour clock block, latest completed price regime and recent demand direction, define `r = future price − latest completed price`. The likelihood is `r | μ,σ² ~ Normal(μ,σ²)`. A fixed training-independent prior is `μ | σ² ~ Normal(0,σ²/κ₀)` with `κ₀=10`, and `σ² ~ InvGamma(α₀,β₀)` with `α₀=2`, `β₀=0.01` in squared price units. For `n` residuals, sample mean `r̄` and within-cell sum of squares `S`:

`κₙ=κ₀+n`, `μₙ=n r̄/κₙ`, `αₙ=α₀+n/2`, and `βₙ=β₀+S/2+κ₀ n r̄²/(2κₙ)`.

The posterior predictive residual follows Student-t with `2αₙ` degrees of freedom, location `μₙ`, and scale `sqrt[βₙ(κₙ+1)/(αₙκₙ)]`. Add the latest completed price to obtain price forecasts. This distribution can predict negative values and has an unbounded upper tail. The **posterior mean/median point** is `latest price+μₙ`. The **credible interval** describes uncertainty about this conditional mean; the wider **predictive interval** includes the noise of a future outcome. The model genuinely updates a posterior: training targets initialise sufficient statistics, and the online version adds a later outcome only after its target five-minute interval ends. Excluded development-week labels never enter those updates. A Gaussian within-cell likelihood and fixed coarse cells are simplifying assumptions, even though integrating over variance yields Student-t predictive tails.

## Matched point accuracy

Mean across the four horizons, AUD/kWh. Smaller is better. July–November was already examined in earlier project milestones, so its column is **reused development evaluation**, not fresh validation.

| Forecast | Tuning MAE | Reused evaluation MAE | Tuning RMSE | Reused evaluation RMSE |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0.09888 | 0.06264 | 0.74452 | 0.38685 |
| Daily seasonal | 0.09798 | 0.05292 | 0.82041 | 0.38688 |
| Training median | 0.08305 | 0.06060 | 0.61704 | 0.27782 |
| Frozen direct XGBoost median, 41 features | **0.05840** | 0.03356 | 0.59808 | 0.27120 |
| Price-state features, 45 total | 0.05839 | **0.03340** | 0.59812 | 0.27119 |
| Demand-state features, 43 total | 0.05843 | 0.03350 | 0.59804 | 0.27118 |
| All six features, 47 total | **0.05837** | 0.03341 | 0.59819 | **0.27115** |
| Conditional-mean XGBoost, 41 features | 0.07150 | 0.05133 | **0.58736** | 0.28452 |
| XGBoost 50th quantile, 41 features | 0.05882 | 0.03383 | 0.60087 | 0.27130 |
| Bayesian, training posterior frozen | 0.09729 | 0.05574 | 0.73655 | 0.38372 |
| Bayesian, causal online posterior | 0.09712 | 0.05626 | 0.73531 | 0.38318 |

The full six-feature model improves mean tuning MAE by **0.0000363 AUD/kWh (0.062%)** relative to frozen direct. Price-only adds **0.0000194**; demand-only is slightly worse. At +60 minutes, frozen direct/full tuning MAE is **0.05502/0.05498**, and reused-evaluation MAE is **0.02950/0.02943**. The gain is small enough that this experiment does not establish an economically meaningful or reliable improvement. No causality can be inferred from tree ablations. The mean model improves average tuning RMSE by **1.79%**, but increases tuning MAE by **22.4%**; on reused evaluation its RMSE is worse than direct. Extreme errors are a plausible reason squared-error fitting behaves differently, but this experiment does not isolate a cause. The Bayesian online update modestly improves tuning MAE over its frozen version, while worsening reused-evaluation MAE; it is not competitive with direct XGBoost.

For +60-minute tuning, direct/full/mean/online-Bayesian negative-price F1 is **0.572/0.567/0/0.515**, while ≥$0.30/kWh F1 is **0.543/0.522/0.420/0.424**. On reused evaluation, direct/full negative F1 is **0.611/0.642**, and ≥$0.30 F1 is **0.289/0.310**. At +60, direct detects **71 of 1,588** tuning negative-price onsets with **76 false onset signals**; full detects **53** with **47 false signals**. Direct detects **87 of 398** tuning expensive-price onsets; full detects **93**. The 14 ≥$1/kWh reused-evaluation spike observations yield zero spike F1 for all compared point variants. These sparse events do not demonstrate reliable spike anticipation. Full counts, bias, ordinary versus ≥$1 spike errors, conditional errors, monthly errors and onset metrics are in the checksummed [tuning](models/advanced_price_v1/tune_scores.json) and [reused-evaluation](models/advanced_price_v1/evaluate_scores.json) JSON files; [matched simple baselines](models/advanced_price_v1/matched_baseline_scores.json) use the same origins.

## Predictive distributions and calibration

The 10th–90th quantile pair nominally covers 80% of outcomes; the 25th–75th pair nominally covers 50%. Measured XGBoost quantile coverage/mean 10–90 width by horizon:

| Target offset | Tuning coverage | Tuning width | Reused coverage | Reused width |
| --- | ---: | ---: | ---: | ---: |
| +15 min | 83.7% | 0.0990 | 82.2% | 0.0670 |
| +60 min | 81.4% | 0.0882 | 77.8% | 0.0787 |
| +360 min | 71.2% | 0.0895 | 68.5% | 0.0971 |
| +715 min | 73.3% | 0.0936 | 70.0% | 0.0994 |

Widths are AUD/kWh. The tuning 25th–75th coverage declines from **52.8%** at +15 to **41.5%** at +360; reused evaluation declines from **49.8%** to **40.2%**. Quantile crossing was **zero on scored rows**, although that is not a general guarantee for future inputs. Mean five-quantile tuning pinball loss is **0.02476** versus **0.06503** for the online Bayesian model. The Bayesian online 10–90 coverage is 93.8%, 93.6%, 90.1%, 91.8% across tuning horizons, with much wider 0.482–1.034 AUD/kWh mean intervals. High coverage from wide intervals does not make them useful trading scenarios.

Calibration is much worse for economically relevant tails. On reused evaluation, XGBoost 10–90 coverage for actual ≥$0.30/kWh is **24.5% at +60**, **12.0% at +360**, and **13.3% at +715**; there are 400 such observations on each matched horizon. Coverage for the 14 actual ≥$1/kWh spikes is **0%** at those three horizons. These are conditional diagnostics on small tail samples, not evidence of stable tail probabilities. We did not feed any quantile as a risk-adjusted price into the existing deterministic DP-MPC.

## Training cost, reproducibility, and gate outcome

The four new full-feature median models took **68.1 s** total to train and occupy **12.2 MB** together; matched tuning inference took **0.67 s** total across their four 49,838-row predictions. The four mean models took **7.3 s**, **1.2 MB**, and **0.08 s** inference, with selected boosting iterations **16–60**. Four five-quantile models took **333.4 s**, occupy **71.9 MB**, and took **3.86 s** matched tuning inference; three ran to or near the 1,000-round budget. A local +60-minute Bayesian benchmark took **0.029 s** to form training posterior statistics and **0.949 s** to issue/update 49,838 tuning forecasts after inputs were loaded; this is a batch diagnostic, not a measured deployable decision deadline. The frozen-posterior predictive batch took approximately **0.173 s** including row/timestamp preparation. Its mean 10–90 credible interval for the conditional mean was **0.0154 AUD/kWh** wide, versus **0.7217 AUD/kWh** for the outcome's predictive interval. These are machine-specific offline times and exclude loading source arrays and operational publication delay. The installed Python 3.14.7 environment was preserved; already pinned NumPy, SciPy, XGBoost and Matplotlib were reused without installing a dependency. Model metadata record parameters, source fingerprints, output hashes, best iteration, fit time and inference time.

The prespecified tune-only expansion gate required either ≥2% mean MAE improvement without a >5% loss at any horizon, or ≥5% mean RMSE improvement with MAE within 5%. [The frozen selection record](models/advanced_price_v1/selection.json) lists **no eligible model**. Accordingly, we did **not** train 144 new horizon models, fabricate intermediate forecasts, run a 48-hour DP-MPC financial comparison, or run the 14-day/16-day follow-up. **Financial improvement is unmeasured in this milestone.** We cannot conclude whether a conditional-mean forecast would improve trading returns from RMSE alone. The existing combined DP-MPC and its price forecast remain the provisional simulation controller. The five-window financial gate specified in the design was not reached.

The data are historical NSW1 wholesale prices and regional demand, but household demand and solar in the financial simulator remain modeled, and the tariff is illustrative. Later work should revisit decision-time market data publication, tail calibration and conditional forecast use with a separately reviewed design. Neither low average error nor a wide Bayesian interval proves real household profitability.

## Reproduce and inspect

```powershell
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_features
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment train
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment tune
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment evaluate
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_experiment baselines
.\.venv\Scripts\python.exe -m solaralpha.price_forecasting.advanced_price_plots
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

Training resumes from verified saved models. Prediction arrays and scores are under `data/models/advanced_price_v1/`; [plots](../plots/forecasting/advanced_price_v1/) show matched MAE by horizon, interval calibration, and representative +60-minute days. The selected ordinary/spike days are descriptive plots, not model-selection samples.
