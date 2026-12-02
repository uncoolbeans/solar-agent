"""Rebuild opportunity and demand Markdown/CSV reports from saved artifacts."""

import csv
import json

import numpy as np

from solaralpha.historical_pipeline import ROOT


def f(x,n=3):
    return f"{x:.{n}f}"


def economic_report():
    record=json.loads((ROOT/"data/derived/economic_opportunity_v1/results.json").read_text(encoding="utf-8"))
    windows=record["windows"]
    names=("decision_self","decision_threshold","solar_persistence_original",
           "solar_clear_adjusted","solar_xgb_v1","solar_hybrid_tuned",
           "solar_oracle_offline")
    labels=("Self-consumption","Threshold","Provisional original-solar MPC",
            "Clear-sky solar MPC","Solar XGBoost MPC","Solar hybrid MPC",
            "Solar oracle MPC")
    lines=["# Whole-episode economic opportunity audit",
           "", "Five **development** windows of 48 consecutive hours each. All battery-equipped policies have the same initial SOC, illustrative spot-linked tariff, physical limits and $0.20/kWh evaluation terminal adjustment. The provisional controller remains original solar persistence, 12-hour frozen hybrid price MPC, fixed $0.15/kWh internal terminal value and 0.25 kWh bins. This audit did not change it. [Fixed design](ECONOMIC_DEMAND_EXPERIMENT_SPEC.md).",
           "", "## Certified opportunity versus existing policies", "",
           "Whole-episode MILP sees every future price, load and solar value, chooses continuous actions for the full 48 hours, and optimizes the same adjusted reward evaluated through `BatteryEnv`. Solar-oracle MPC sees only perfect solar within a finite 12-hour horizon, keeps imperfect frozen price and persisted load, and uses discrete actions/energy bins. Therefore the MILP gap includes **price/load forecast error, horizon, action/state approximation and planning objective differences**; it is not a solar-forecast-error estimate.",
           "", "| Sydney window | Price/solar labels | No battery | Self | Threshold | Provisional | Clear | XGB | Hybrid | Solar oracle | Certified MILP | Above threshold | Above provisional |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for day,w in windows.items():
        label=("negative" if w["labels"]["negative_price"] else "nonnegative ordinary") + (", low solar" if w["labels"]["low_solar"] else "")
        values=[w["policies"][n]["adjusted_reward"] for n in names]
        lines.append("| "+day+" | "+label+" | "+" | ".join(f(v) for v in
                     [w["no_battery"]["adjusted_reward"],*values,
                      w["milp"]["metrics"]["adjusted_reward"],
                      w["opportunity_above_threshold_aud"],
                      w["opportunity_above_provisional_aud"]])+" |")
    lines += ["", "### Five-window sums (independent 48-hour episodes)", "",
              "| Policy | Cash AUD | Net AUD | Adjusted AUD | Grid imports kWh | Exports kWh | Wear AUD | Throughput kWh | Mean final SOC |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,label in (("no_battery","No battery"),*zip(names,labels),("milp","Whole-episode MILP")):
        ms=[w["milp"]["metrics"] if name=="milp" else
            w["no_battery"] if name=="no_battery" else w["policies"][name]
            for w in windows.values()]
        values=[sum(m[key] for m in ms) for key in ("cash_flow","reward","adjusted_reward",
                                                 "import_kwh","export_kwh","wear","throughput_kwh")]
        mean_soc="—" if name=="no_battery" else f(sum(m["final_soc"] for m in ms)/len(ms),3)
        lines.append("| "+label+" | "+" | ".join(f(v) for v in values)+" | "+mean_soc+" |")
    lines += ["", "The negative-price and low-solar groups do not overlap here. Every window has maximum wholesale spot below $1/kWh, so these are ordinary-market opportunities without extreme spikes. Low solar means 48-hour modeled solar energy below modeled demand. The no-battery reference directly exports surplus up to the same 5 kW cap, including at negative sell prices, and curtails the remainder. It changes the equipment and has no terminal-energy adjustment; its difference from a battery policy indicates battery ownership plus control value, not a like-for-like controller uplift.",
              "", "| Group (development) | Windows | MILP above threshold AUD | MILP above provisional AUD | MILP above no battery AUD |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for group,subset in (("Negative-price",[w for w in windows.values() if w["labels"]["negative_price"]]),
                         ("No-negative ordinary",[w for w in windows.values() if w["labels"]["ordinary_nonnegative"]]),
                         ("Low solar",[w for w in windows.values() if w["labels"]["low_solar"]]),
                         ("All five",list(windows.values()))):
        lines.append(f"| {group} | {len(subset)} | {f(sum(w['opportunity_above_threshold_aud'] for w in subset))} | {f(sum(w['opportunity_above_provisional_aud'] for w in subset))} | {f(sum(w['opportunity_above_no_battery_aud'] for w in subset))} |")
    lines += ["", "### Solver certification and replay", "",
              "| Window | Status | Relative gap | Objective bound AUD | Replay max discrepancy | Solver seconds |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for day,w in windows.items():
        m=w["milp"]
        lines.append(f"| {day} | {m['status']} | {m['relative_gap']:.2g} | {f(m['objective_bound'],6)} | {m['max_replay_error']:.2g} | {f(m['solver_runtime_s'],2)} |")
    lines += ["", "Each saved historical policy action trace was also replayed with the same simulator and matched its stored cash, wear, energy and adjusted reward to 2e-5. The MILP actions and proof metadata are in [`results.json`](derived/economic_opportunity_v1/results.json); source policy traces remain in the fingerprinted solar-MPC checkpoint. No solver result is used by an ordinary agent.",
              "", "## Trading economics under current assumptions", "",
              "For one AC kWh charged now and later discharged, round-trip delivery is $0.95\\times0.95=0.9025$ kWh: **9.75% energy loss**. Wear is **$0.05 per discharged AC kWh**, or $0.045125 per input AC kWh for a full cycle. If charging from the grid at buy price $b$ and selling later at $s$, ex-post gross margin per input kWh is $0.9025(s-0.05)-b$; break-even is $s>b/0.9025+0.05$. If discharge avoids an import instead, substitute the later household buy price for $s$. For storing otherwise exportable solar, substitute current sell price for $b$; if the solar would have been curtailed, its immediate sale opportunity cost is zero. Negative sell prices and export-cap saturation change that opportunity cost, subject to the simulator's forced curtailment rule. These are marginal calculations before power, SOC, timing and export constraints.",
              "", "The illustrative tariff is `buy = spot + $0.17/kWh`, `sell = spot - $0.01/kWh`; the $0.18/kWh buy/sell wedge matters even without an extreme event. Examples at the median observed buy/sell price of each window follow. The screen counts five-minute origins with a positive ex-post margin to the best **later** sell price, or to the highest later buy price at an actual household net-deficit interval, within 12 hours. It ignores battery and grid constraints, forecast availability and competition among trades; it is deliberately an upper screen, not a tradable schedule.",
              "", "| Window | Median buy | Grid resale break-even sell | Median sell | Solar resale break-even sell | Grid resale intervals | Grid import-avoidance intervals | Solar resale intervals | Solar import-avoidance intervals | Export-cap surplus intervals / kWh (no battery) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for day,w in windows.items():
        s=w["economic_screen"]
        lines.append(f"| {day} | {f(s['buy_price_quantiles'][2])} | {f(s['grid_resale_break_even_future_sell_at_median_buy'])} | {f(s['sell_price_quantiles'][2])} | {f(s['solar_resale_break_even_future_sell_at_median_sell'])} | {s['grid_charge_screen_intervals']} | {s['grid_import_avoidance_screen_intervals']} | {s['solar_store_screen_intervals']} | {s['solar_import_avoidance_screen_intervals']} | {s['export_saturation_without_battery_intervals']} / {f(s['export_saturation_without_battery_kwh'])} |")
    lines += ["", "### Why solar XGBoost drew more grid energy on reused windows", "",
              "Only the solar forecast input differs between the provisional and XGBoost MPC; their subsequent SOC paths also diverge, so a later action difference is not a same-state causal comparison. The following measured accounting compares actual executed outcomes. Terminal contribution is `adjusted - net`, with net equal to cash less wear.",
              "", "| Window | Extra grid import kWh | Extra grid draw caused by charging kWh | Cash change AUD | Wear change AUD | Terminal contribution change AUD | Adjusted change AUD |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for day in ("2025-08-08","2025-10-11"):
        a=windows[day]["policies"]["solar_persistence_original"]
        b=windows[day]["policies"]["solar_xgb_v1"]
        delta=lambda key:b[key]-a[key]
        lines.append(f"| {day} | {f(delta('import_kwh'))} | {f(delta('import_due_to_charging_kwh'))} | {f(delta('cash_flow'))} | {f(delta('wear'))} | {f(delta('adjusted_reward')-delta('reward'))} | {f(delta('adjusted_reward'))} |")
    lines += ["", "On 2025-10-12 at 14:00 Sydney time, the XGBoost policy charged 4.55 kW while solar minus load was 1.82 kW, so about 2.73 kW crossed from grid into the battery; the original policy held at a much higher SOC. This illustrates the *mechanism* behind extra import. Changed solar trajectories and accumulated SOC jointly affect the later decision; these traces alone do not prove that a particular predicted solar error caused it. Better solar MAE or less curtailment alone is not a financial benefit. The two reused windows have no extreme positive price spike, and XGBoost's combined adjusted reward was lower despite some favorable cash changes on individual windows.",
              "", "## Figures and limits", "",
              "See [window rewards](../plots/economic_demand_v1/opportunity_by_window.png), [August dispatch](../plots/economic_demand_v1/dispatch_2025-08-08.png) and [October dispatch](../plots/economic_demand_v1/dispatch_2025-10-11.png). Figures show cumulative **net** interval reward; terminal adjustment appears only in the table. Five selected development windows, modeled household load, historical spot with illustrative household tariff and hypothetical hardware do not establish real household profit. No December 2025-February 2026 held-out data was read.", ""]
    (ROOT/"data/ECONOMIC_OPPORTUNITY_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


def demand_report():
    directory=ROOT/"data/models/demand_forecast_v1"
    design=json.loads((directory/"design.json").read_text(encoding="utf-8"))
    meta=json.loads((directory/"model_metadata.json").read_text(encoding="utf-8"))
    record=json.loads((directory/"results.json").read_text(encoding="utf-8"))
    names=("latest_persistence","previous_local_day","previous_local_week",
           "training_calendar_profile","demand_xgb_v1")
    labels=("Latest completed","Previous local day","Previous local week",
            "Training calendar median","Horizon-conditioned XGBoost")
    with (directory/"per_horizon_metrics.csv").open("w",encoding="utf-8",newline="") as stream:
        fields=["partition","horizon_minutes"]+[f"{m}_{metric}" for m in names
                       for metric in ("mae_kw","rmse_kw","bias_kw")]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for part in ("tune","evaluate"):
            for h in range(144):
                row={"partition":part,"horizon_minutes":h*5}
                for name in names:
                    row.update({f"{name}_{metric}":record[part]["methods"][name]["per_horizon"][h][metric]
                                for metric in ("mae_kw","rmse_kw","bias_kw")})
                writer.writerow(row)
    lines=["# Initial modeled-household-demand 144-point forecast benchmark", "",
           "This is an **offline simulator-proxy benchmark**, not home telemetry or a bill forecast. The provisional trading controller is unchanged and does not consume these demand forecasts. [Fixed design](ECONOMIC_DEMAND_EXPERIMENT_SPEC.md).",
           "", "## Source and availability audit", "",
           "The processed five-minute `realised_modeled_household_load_kw` is generated as `max(0.15, 0.60 + morning_bump + 1.05×evening_bump + cooling_bump + Gaussian_noise)` in kW. The morning bump is centered at 07:30 local (1 kW, width 1.15 h); evening at 19:00 (1.05 kW, width 1.8 h). Cooling is `max(0, ERA5_temperature_c − 24) × 0.25 × bump(hour, 16, 4)`. Hourly ERA5 reanalysis temperature is repeated within each hour. There is no explicit weekday or weekend effect and no real household occupancy or appliances. Seasonal variation enters through historical reanalysis temperature; the fixed clock pattern is the same throughout the year. This is modeled **power**, not measured home load. Multiply a five-minute kW value by 1/12 h for kWh.",
           "", "The historical pipeline restarts `Random(42)` for each local month and draws independent Gaussian noise with standard deviation 0.10 kW per five-minute interval. The resulting stochastic sequence **repeats exactly at matching January monthly positions in 2023, 2024 and 2025** (residual maximum difference below 5e-16 kW after subtracting the deterministic formula). This is a significant artifact: even though no seed, RNG state, future temperature or future load is passed as a predictor, a model might indirectly learn repeated temporal detail. The scores cannot establish generalisation to genuinely independent home noise. The source series and frozen replay were not modified.",
           "", "Loaded January 2023–November 2025 only: 306,720 contiguous UTC interval-start rows, with Australia/Sydney local calendar features and explicit DST folds. Targets are exact interval starts t+0 through t+715 minutes; the latest available demand interval ends at t. Previous-day/week baselines match Sydney wall-clock time, using exact UTC-day/week fallback when local DST times are invalid/ambiguous; every source is checked strictly earlier than t. Training contains 208,357 eligible origins, tuning 49,838 and reused July–November evaluation 43,909. A 7-day-plus-1-hour warm-up and 12-hour target boundary remove other origins, and January 13–19 2025 development-week origins/targets are excluded. Earlier partition history may supply context but no training target crosses a partition.",
           "", "## Methods and training", "",
           "The four baselines use latest completed demand, target-clock previous local day, target-clock previous local week, and a **training-only** median for each local weekday/five-minute slot. The XGBoost model shares one function across horizons: `predicted load = f(completed-load lags, trailing statistics, target-aligned completed day/week values, training profile, known calendar, horizon minutes)`. It has 22 predictors and a free scalar output clipped to [0,20] kW at inference. The target is modeled demand kW. No future realised temperature is used; including it would leak reanalysis. No generator seed or deterministic load formula is used as a feature.",
           "", "ERA5 is a retrospective reconstruction whose publication/revision timing is not established for five-minute decisions. Even historical ERA5 temperature was omitted as an input rather than treating its reconstructed value as a live reading. A later experiment could add timestamped home or issued-weather observations after validating their availability.",
           "", "Training used one rotating five-minute phase per local day (17,363 origins × 144 = 2,500,272 rows), tuning early stopping used 4,153 origins × 144 = 598,032 rows. The float32 feature matrices were estimated before construction at " + f(design["training_array_estimate"]["train"]["feature_matrix_mib"],1) + " MiB train and " + f(design["training_array_estimate"]["tune"]["feature_matrix_mib"],1) + " MiB tuning, plus labels and XGBoost overhead. Direct MAE objective, histogram trees, 250-tree budget, depth 5, learning rate 0.05, 0.8 row/column subsampling, child weight 10, alpha 0.1, lambda 1, seed 42, 8 threads, and 20-round tuning-MAE patience were fixed before fit. The selected iteration was " + str(meta["best_iteration"]) + " (the final budget iteration, so early stopping did not trigger). Training fit took " + f(meta["fit_runtime_s"],2) + " s; saved model size " + f(meta["model_bytes"]/2**20,2) + " MiB. XGBoost and NumPy/Matplotlib are existing pinned project dependencies; no interpreter change.",
           "", "The provisional method was selected on the **all-origin January–June mean of 144 equal-horizon MAEs** only: **" + record["tuning_selection_method"] + "**. July–November is previously reused development evaluation, not independent test. All five methods are scored on identical origins/targets and genuine modeled-load values. No summer holdout was read.",
           "", "## Matched forecast scores", "",
           "| Period | Method | MAE kW | RMSE kW | Bias kW | Daily energy MAE kWh | Morning peak MAE kW | Evening peak MAE kW |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for part in ("tune","evaluate"):
        for name,label in zip(names,labels):
            m=record[part]["methods"][name];daily=m["daily"]
            lines.append(f"| {part} | {label} | {f(m['mae_kw'],4)} | {f(m['rmse_kw'],4)} | {f(m['bias_kw'],4)} | {f(daily['daily_energy_kwh']['mae'],3)} | {f(daily['morning_peak_kw']['mae'],3)} | {f(daily['evening_peak_kw']['mae'],3)} |")
    lines += ["", "Daily energy and peak metrics use two consecutive 12-hour forecasts issued at local 00:00 and 12:00 on complete 24-hour Sydney days (173 tuning, 152 reused evaluation); DST-length days are excluded. Morning peak means maximum demand during 06:00–09:55, evening during 17:00–21:55. Mean prediction bias is predicted minus actual. The full **per-horizon MAE, RMSE and bias for all five methods** is in [`per_horizon_metrics.csv`](models/demand_forecast_v1/per_horizon_metrics.csv). Selected checkpoints:",
              "", "| Period | Horizon | Latest MAE | Previous day MAE | Calendar MAE | XGB MAE | XGB RMSE |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for part in ("tune","evaluate"):
        for h in (0,12,72,143):
            m=record[part]["methods"]
            lines.append(f"| {part} | +{h*5} min | {f(m['latest_persistence']['per_horizon'][h]['mae_kw'],4)} | {f(m['previous_local_day']['per_horizon'][h]['mae_kw'],4)} | {f(m['training_calendar_profile']['per_horizon'][h]['mae_kw'],4)} | {f(m['demand_xgb_v1']['per_horizon'][h]['mae_kw'],4)} | {f(m['demand_xgb_v1']['per_horizon'][h]['rmse_kw'],4)} |")
    q=record["train_load_quantiles_kw"]
    lines += ["", f"Low/high load use **training-only** p10={f(q['p10'],3)} kW and p90={f(q['p90'],3)} kW. Conditional MAEs below are matched target-pair scores; overlapping predictions from nearby origins are intentionally included, so confidence intervals must respect time dependence.",
              "", "| Period | Method | Low-load MAE | High-load MAE | Weekday MAE | Weekend MAE |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for part in ("tune","evaluate"):
        for name in names:
            c=record[part]["methods"][name]["conditional"]
            lines.append(f"| {part} | {name} | {f(c['low_load_train_p10']['mae_kw'],3)} | {f(c['high_load_train_p90']['mae_kw'],3)} | {f(c['weekday']['mae_kw'],3)} | {f(c['weekend']['mae_kw'],3)} |")
    lines += ["", "## Interpretation and reproducibility", "",
              "The XGBoost model improves mean interval and daily-energy MAE over the calendar profile on both periods. This supports learning some recurring load shape and temperature-season proxies from past load/calendar. If the stated 0.10 kW Gaussian noise were genuinely independent of every available predictor, even its exact conditional mean would have expected noise-only MAE `0.10 × sqrt(2/pi) ≈ 0.080 kW`. The repeated monthly sequence weakens that irreducible-error argument here. These results do **not** prove a real-home gain: the target is generated from a fixed Gaussian-bump formula. The model remains biased low (reused evaluation −0.034 kW), and its reused morning/evening peak MAEs (0.151/0.302 kW) are worse than previous-day morning (0.053 kW) and calendar-profile evening (0.285 kW). High-load errors remain much larger than low-load errors. A lower pointwise MAE may therefore miss the demand hours of greatest import-avoidance value.",
              "", f"Batched XGBoost prediction alone took {f(record['evaluate']['model_inference_ms_per_144_point_decision'],3)} ms per prepared 144-point origin on reused evaluation; Python feature assembly is excluded. {record['evaluate']['model_clipped_target_pairs']} of {record['evaluate']['target_pairs']} XGBoost outputs required [0,20] clipping. Model JSON, feature ordering, source checksums, training profile, learning curve, exact configuration and metrics are saved in [`data/models/demand_forecast_v1`](models/demand_forecast_v1/design.json). Results can vary slightly across XGBoost/platform versions and threading; saved-model inference and feature parity are tested. The interface rejects future/stale/missing input and falls back to the training-only calendar profile. Nothing is integrated with MPC.",
              "", "See [learning curves](../plots/economic_demand_v1/demand_learning.png), [MAE by horizon](../plots/economic_demand_v1/demand_horizon_mae.png) and [sample 1](../plots/economic_demand_v1/demand_trajectory_1.png), [sample 2](../plots/economic_demand_v1/demand_trajectory_2.png), [sample 3](../plots/economic_demand_v1/demand_trajectory_3.png). Future reviewed work may compare decision-focused learning or economically weighted load objectives, but any such experiment needs leakage-safe demand/weather inputs and matched financial evaluation. No price/solar model or MPC parameter was changed.", ""]
    (ROOT/"data/DEMAND_FORECAST_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    economic_report();demand_report()
