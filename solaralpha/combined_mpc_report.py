"""Build the combined-MPC and independent-noise Markdown/CSV reports."""

import csv
import json

from solaralpha.combined_mpc_experiment import OUTPUT as COMBINED, PRACTICAL, ORACLES
from solaralpha.combined_mpc_diagnostics import RESULT as NET
from solaralpha.demand_forecasting.independent_noise import MODEL_DIR,OUTPUT as NOISE_DIR
from solaralpha.demand_noise_financial import OUTPUT as NOISE_FINANCIAL
from solaralpha.forecast_mpc_experiment import DAYS
from solaralpha.historical_pipeline import ROOT
from solaralpha.mpc_bottleneck import EVALUATE_WINDOWS,TUNE_WINDOWS


def f(value,digits=3):
    return f"{value:.{digits}f}"


def _group(episodes,keys,name):
    metrics=[episodes[k]["policies"][name]["metrics"] for k in keys]
    return {key:sum(m[key] for m in metrics) for key in
            ("cash_flow","reward","adjusted_reward","import_kwh",
             "import_due_to_charging_kwh","export_kwh","curtailed_kwh",
             "wear","throughput_kwh","ordinary_interval_net_profit_aud",
             "extreme_interval_net_profit_aud")}


def combined_report():
    result=json.loads(COMBINED.read_text(encoding="utf-8"))
    net=json.loads(NET.read_text(encoding="utf-8"))
    episodes=result["episodes"]
    policy_names=("decision_self","decision_threshold","original","solar_only",
                  "demand_only","combined","calendar_demand")
    labels={"decision_self":"Self-consumption","decision_threshold":"Threshold",
            "original":"Provisional: persistent solar+demand",
            "solar_only":"Hybrid solar+persisted demand",
            "demand_only":"Persistent solar+demand XGB",
            "combined":"Hybrid solar+demand XGB",
            "calendar_demand":"Persistent solar+calendar demand"}
    groups=(("Jan–Jun tuning windows",list(TUNE_WINDOWS)),
            ("Reused Jul–Nov windows",list(EVALUATE_WINDOWS)),
            ("Observed original days",[f"observed:{d}" for d in DAYS]),
            ("Capped original days",[f"capped:{d}" for d in DAYS]))
    lines=["# Combined price, solar and modeled-demand MPC: offline financial diagnostic", "",
           "All policies share the same illustrative tariff, battery physics, initial SOC and $0.20/kWh evaluator adjustment. The practical and oracle MPC variants share the frozen price hybrid unless explicitly marked price oracle, 12-hour horizon, four action candidates, 0.25 kWh SOC bins and $0.15/kWh planner terminal value; only their forecast information varies. Threshold and self-consumption are separate decision-time rules, and the MILP is a separate continuous-action whole-episode benchmark. The previously approved original unmasked solar and last-completed demand persistence remains the **provisional controller**. These are selected development episodes, not independent test or household bills. [Fixed design](COMBINED_MPC_EXPERIMENT_SPEC.md).",
           "", "## Practical two-by-two and controls", "",
           "The ordinary adapter checks the 144 UTC target starts, kW units, identifier, freshness and physical range for each saved solar or demand response. A bad field independently falls back to its last completed reading. The preparation and smoke checks found zero unexpected price/solar/demand fallbacks. Forecasts enter only MPC planning; realised observations alone drive `BatteryEnv` transitions and settlement. Existing original, solar-only, threshold and self traces were fingerprinted and replay-verified; only demand-using policies were newly simulated."]
    lines += ["", "For each five-minute interval, net operating reward is export revenue minus import cost minus modeled battery wear. Evaluator-adjusted reward adds `0.95 × 0.20 AUD/kWh × (final stored battery kWh − initial stored battery kWh)` once at episode end. The 0.95 is discharge efficiency: one stored kWh yields only 0.95 AC kWh. The unchanged MPC instead chooses the first action of the best predicted 144-step path using `0.95 × 0.15 AUD/kWh × planned ending stored battery kWh` as its internal terminal term, then replans after the next completed reading. Its omitted initial-energy constant does not affect action choice. These values are held fixed across all MPC comparisons; the report correction changes no numeric result."]
    for label,keys in groups:
        lines += ["",f"### {label}","",
                  "Sums are over independent episodes, each starting at 50% SOC. `Ordinary` and `spike-tagged` split **net interval reward** by whether the original spot exceeded $1.10/kWh; the terminal adjustment belongs only to the whole episode.",
                  "", "| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ threshold | Δ self | Δ provisional | Imports kWh | Charge-caused imports kWh | Exports kWh | Curtail kWh | Wear AUD | Throughput kWh | Ordinary net AUD | Spike-tagged net AUD |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        threshold=_group(episodes,keys,"decision_threshold")["adjusted_reward"]
        self_use=_group(episodes,keys,"decision_self")["adjusted_reward"]
        original=_group(episodes,keys,"original")["adjusted_reward"]
        for name in policy_names:
            m=_group(episodes,keys,name)
            values=[m["cash_flow"],m["reward"],m["adjusted_reward"],
                    m["adjusted_reward"]-threshold,m["adjusted_reward"]-self_use,
                    m["adjusted_reward"]-original,m["import_kwh"],
                    m["import_due_to_charging_kwh"],m["export_kwh"],m["curtailed_kwh"],
                    m["wear"],m["throughput_kwh"],
                    m["ordinary_interval_net_profit_aud"],m["extreme_interval_net_profit_aud"]]
            lines.append("| "+labels[name]+" | "+" | ".join(f(x) for x in values)+" |")
        lines += ["", "| Policy | Mean final SOC | Minimum SOC | Mean decision time ms | Summed simulation runtime s |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for name in policy_names:
            ms=[episodes[k]["policies"][name]["metrics"] for k in keys]
            lines.append(f"| {labels[name]} | {f(sum(m['final_soc'] for m in ms)/len(ms))} | {f(min(m['min_soc'] for m in ms))} | {f(sum(m['decision_mean_ms'] for m in ms)/len(ms),1)} | {f(sum(m['simulation_runtime_s'] for m in ms),1)} |")
        if all(k in episodes for k in keys):
            interaction=sum(episodes[k]["policies"]["combined"]["metrics"]["adjusted_reward"]-
                            episodes[k]["policies"]["solar_only"]["metrics"]["adjusted_reward"]-
                            episodes[k]["policies"]["demand_only"]["metrics"]["adjusted_reward"]+
                            episodes[k]["policies"]["original"]["metrics"]["adjusted_reward"]
                            for k in keys)
            lines.append(f"\nMatched solar-demand adjusted-reward interaction: **{f(interaction)} AUD** (`combined − solar-only − demand-only + original`). This is a nonadditive controller response on these episodes, not a forecast-error interaction.")
    lines += ["", "### Per-episode adjusted reward and combined deltas", "",
              "Each row uses one matched episode and initial SOC. Cash, net reward, physical flows and runtime for every case remain in the machine-readable checkpoint.",
              "", "| Case | Threshold | Self | Provisional | Solar only | Demand only | Combined | Calendar demand | Combined delta to threshold | Combined delta to self | Combined delta to provisional |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in [*TUNE_WINDOWS,*EVALUATE_WINDOWS,*[f"observed:{d}" for d in DAYS],
                *[f"capped:{d}" for d in DAYS]]:
        p=episodes[key]["policies"]
        value=lambda name:p[name]["metrics"]["adjusted_reward"]
        values=[value(n) for n in ("decision_threshold","decision_self","original",
                                   "solar_only","demand_only","combined","calendar_demand")]
        lines.append("| "+key+" | "+" | ".join(f(x) for x in
                     (*values,values[5]-values[0],values[5]-values[1],values[5]-values[2]))+" |")
    prep=result["preparation_runtime_s"]
    lines += ["", "Saved-response construction took "+f(prep["solar_s"],2)+
              " s for solar and "+f(prep["demand_s"],2)+
              " s for demand in the checkpointing run. Per-decision MPC timing above reads these prepared responses; it is not an end-to-end live inference latency measurement."]
    choice=result["tuning_selection"]
    lines += ["", "## Tuning-only descriptive selection", "",
              "The highest three-window January–June adjusted-reward sum among the four fixed practical combinations was **"+choice["selected"]+"**. Its frozen tuning scores in AUD were "+", ".join(f"{k}={f(v)}" for k,v in choice["scores_aud"].items())+". Reused July–November outcomes were not used to choose it. The original controller remains provisional pending review; a gain in demand MAE alone does not justify promotion.",
              "", "## Oracle information and certified opportunity", "",
              "Demand-only oracle sees true in-episode demand, with original solar and frozen price; beyond the episode it returns to demand XGBoost. Joint oracle sees true in-episode solar and demand, with frozen price; beyond the episode it returns to the practical combined input. All-oracle additionally sees in-episode true buy/sell prices; beyond the episode it also returns to the practical combined input. Each matching practical control is reported below. All oracles retain the same $0.15/kWh internal terminal value, 12-hour horizon and action/state approximation. The separate certified MILP sees the entire 48-hour episode, uses continuous actions and maximises the evaluator-adjusted objective directly. Its gap from all-oracle includes horizon, terminal-incentive and action/bin approximations as well as episode-edge effects; it is not solely numerical error.",
              "", "| Window | Demand practical | Demand oracle | Joint practical | Joint oracle | All-oracle | Certified MILP | MILP − combined | MILP − all-oracle |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for day in (*TUNE_WINDOWS,*EVALUATE_WINDOWS):
        entry=episodes[day];p=entry["policies"]
        value=lambda name:p[name]["metrics"]["adjusted_reward"]
        milp=entry["certified_milp"]["metrics"]["adjusted_reward"]
        lines.append("| "+day+" | "+" | ".join(f(x) for x in (
            value("demand_only"),value("demand_oracle"),value("combined"),
            value("joint_solar_demand_oracle"),value("all_oracle"),milp,
            milp-value("combined"),milp-value("all_oracle")))+" |")
    lines += ["", "### Five-window financial and physical totals", "",
              "| Policy | Cash AUD | Net AUD | Adjusted AUD | Imports kWh | Charge-caused imports kWh | Exports kWh | Curtail kWh | Wear AUD | Throughput kWh | Min SOC | Mean final SOC | Mean decision ms / solver s |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in ("decision_self","decision_threshold","original","solar_only",
                 "demand_only","combined",*ORACLES,"milp"):
        ms=[episodes[d]["certified_milp"]["metrics"] if name=="milp" else
            episodes[d]["policies"][name]["metrics"]
            for d in (*TUNE_WINDOWS,*EVALUATE_WINDOWS)]
        values=[sum(m[k] for m in ms) for k in ("cash_flow","reward","adjusted_reward",
                                                "import_kwh","import_due_to_charging_kwh",
                                                "export_kwh","curtailed_kwh","wear","throughput_kwh")]
        timing=(f(sum(episodes[d]["certified_milp"]["solver_runtime_s"]
                  for d in (*TUNE_WINDOWS,*EVALUATE_WINDOWS)),2)+" s"
                if name=="milp" else
                f(sum(m["decision_mean_ms"] for m in ms)/len(ms),1)+" ms")
        lines.append("| "+name+" | "+" | ".join(f(v) for v in values)+
                     f" | {f(min(m['min_soc'] for m in ms))} | {f(sum(m['final_soc'] for m in ms)/len(ms))} | {timing} |")
    edge={name:sum(episodes[d]["policies"][name]["oracle_edge_practical_target_steps"]
                   for d in (*TUNE_WINDOWS,*EVALUATE_WINDOWS)) for name in ORACLES}
    lines += ["", "Oracle padding uses the **matching practical** forecast for every target beyond the last recorded interval. Across five windows, beyond-edge target-step uses were "+", ".join(f"{k}={v}" for k,v in edge.items())+"; the count is identical by design, but practical fallback content differs for demand-only versus joint/all. No opportunity-capture ratios are reported where a small denominator could mislead. Individual case cash/net/adjusted, imports, exports, curtailment, wear, SOC and runtime remain in the [machine-readable checkpoint](derived/combined_mpc_v1/results.json).", "",
              "## Net-demand diagnostic", "",
              "Net demand is household load minus solar kW. These matched target pairs are restricted to intervals inside each episode; realised prices only select retrospective expensive-import groups. The full 144-horizon MAE/RMSE/bias for every method and group is in [CSV](derived/combined_mpc_v1/net_demand_per_horizon.csv). Net surplus is net demand <0; expensive import means realised buy >=$0.30/kWh and net demand >0; near export saturation means actual net demand <=−4.5 kW. Forecast residual correlation is Pearson correlation between solar and demand errors on the same target pairs.",
              "", "| Group | Forecast inputs | Net MAE kW | RMSE kW | Bias kW | Surplus F1 | Expensive-import MAE kW | Near-cap MAE kW | Morning peak MAE kW | Evening peak MAE kW | Solar-demand residual corr. |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group,label in (("tuning","Jan–Jun windows"),("reused_evaluation","Reused windows/days")):
        for name in ("original","solar_only","demand_only","combined","calendar_demand"):
            m=net["groups"][group][name]
            nullable=lambda value:"—" if value is None else f(value)
            lines.append(f"| {label} | {name} | {f(m['mae_kw'])} | {f(m['rmse_kw'])} | {f(m['bias_kw'])} | {nullable(m['surplus_classification']['f1'])} | {nullable(m['expensive_import']['mae_kw'])} | {nullable(m['near_export_saturation']['mae_kw'])} | {nullable(m['morning_peak_mae_kw'])} | {nullable(m['evening_peak_mae_kw'])} | {nullable(m['solar_demand_residual_correlation'])} |")
    lines += ["", "Classification counts, per-horizon metrics, matching sample trajectories and group sizes are in [`net_demand.json`](derived/combined_mpc_v1/net_demand.json). Better separate solar and demand MAE need not improve their difference or battery dispatch: `net error = demand error − solar error`, so `Var(net error) = Var(demand error)+Var(solar error)−2 Cov(demand error, solar error)`. The covariance is measured, not an assumption.",
              "", "### Representative same-state first actions", "",
              "These dates were chosen **after** seeing the trace as the largest realised-action difference between original and combined MPC. Each comparison resets to the original policy's starting SOC at that decision and holds the last completed observation and frozen price forecast fixed. Only practical solar/demand forecasts change. Positive action charges; negative action discharges. The immediate reward omits future SOC opportunity cost.",
              "", "| Decision Sydney | Fixed SOC | Original request/executed kW | Solar-only kW | Demand-only kW | Combined kW | Original 12h mean solar/load kW | Combined 12h mean solar/load kW |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for case in net["same_state"]:
        p=case["policies"]
        a=p["original"];b=p["combined"]
        action=lambda x:f(x['requested_kw'])+"/"+f(x['executed_kw'])
        lines.append(f"| {case['time_local']} | {f(case['fixed_start_soc'])} | {action(a)} | {action(p['solar_only'])} | {action(p['demand_only'])} | {action(b)} | {f(a['forecast_mean_solar_kw'])}/{f(a['forecast_mean_demand_kw'])} | {f(b['forecast_mean_solar_kw'])}/{f(b['forecast_mean_demand_kw'])} |")
    reused_net=net["groups"]["reused_evaluation"]
    reused_delta=(_group(episodes,EVALUATE_WINDOWS,"combined")["adjusted_reward"]-
                  _group(episodes,EVALUATE_WINDOWS,"original")["adjusted_reward"])
    lines += ["", "On reused development episodes, the combined inputs reduce matched net-demand MAE from "+
              f(reused_net["original"]["mae_kw"])+" to "+f(reused_net["combined"]["mae_kw"])+
              " kW, while the combined MPC changes adjusted reward by "+f(reused_delta)+
              " AUD on the two reused 48-hour windows. The forecast-error score covers those windows plus the three original observed days, so the subsets differ; this is a directional diagnostic, not a paired forecast-score/financial causal estimate.",
              "", "The full same-state record includes realised first-interval flows and immediate reward. It illustrates action sensitivity, not a causal attribution of episode-level financial differences.",
              "", "## Figures and limits", "",
              "See [adjusted reward by case](../plots/combined_mpc_v1/reward_by_case.png), [SOC/actions](../plots/combined_mpc_v1/dispatch_2025-08-08.png), [net-demand error by horizon](../plots/combined_mpc_v1/net_horizon_mae.png) and [net-demand trajectories](../plots/combined_mpc_v1/net_trajectories.png). Runtime comparisons include different cached-source and model-preparation paths; per-decision planner time is more comparable than entire process wall time. The household demand and solar are modeled proxies, the tariff/hardware are hypothetical, the dates were previously inspected, and no held-out summer, live feed or hardware was used.", ""]
    (ROOT/"data/COMBINED_MPC_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    with (ROOT/"data/derived/combined_mpc_v1/net_demand_per_horizon.csv").open("w",encoding="utf-8",newline="") as stream:
        fields=("group","method","horizon_minutes","n","mae_kw","rmse_kw","bias_kw")
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for group,methods in net["groups"].items():
            for name,m in methods.items():
                for row in m["per_horizon"]:
                    writer.writerow({"group":group,"method":name,**row})


def noise_report():
    manifest=json.loads((NOISE_DIR/"manifest.json").read_text(encoding="utf-8"))
    original=json.loads((ROOT/"data/models/demand_forecast_v1/results.json").read_text(encoding="utf-8"))
    alt=json.loads((MODEL_DIR/"results.json").read_text(encoding="utf-8"))
    metadata=json.loads((MODEL_DIR/"model_metadata.json").read_text(encoding="utf-8"))
    financial=json.loads(NOISE_FINANCIAL.read_text(encoding="utf-8"))
    combined=json.loads(COMBINED.read_text(encoding="utf-8"))
    lines=["# Independent-noise modeled-demand robustness diagnostic", "",
           "This is a separately versioned **development-only synthetic data** sensitivity, not real household telemetry or an independent summer test. The existing processed series, seven-day frozen replay, original demand model and all prior financial artifacts remain unchanged. [Fixed design](DEMAND_NOISE_ROBUSTNESS_SPEC.md).",
           "", "## Source change and verification", "",
           "The alternative target keeps the original deterministic daily morning/evening and ERA5-temperature cooling formula, 0.15 kW floor, five-minute UTC/Sydney timestamps, and Gaussian 0.10 kW noise scale. A UTC timestamp-keyed SHA-256 seed produces one reproducible pseudorandom Gaussian draw per interval; the generator state/seed is never a model input. Unlike the frozen pipeline, the draw does not restart at each month. `manifest.json` records the original processed-source checksums and new array checksum. Matching January residual correlations were:",
           "", "| Years | Frozen repeated noise corr. | Independent-noise corr. |",
           "| --- | ---: | ---: |"]
    for years,value in manifest["january_residual_correlations"].items():
        lines.append(f"| {years.replace('_',' / ')} | {f(manifest['frozen_january_residual_correlations'][years],4)} | {f(value,4)} |")
    lines += ["", "The alternate array contains "+str(manifest["rows"])+" intervals, with residual standard deviation "+f(manifest["residual_std_kw"],4)+" kW. This removes the diagnosed *cross-year repetition*; it cannot make the fixed load-shape formula realistic.",
              "", "## Matched forecasting benchmark on the alternative path", "",
              "The same eligible origins, 22 feature definitions, rotating-hour training sample, four baselines, 250-tree XGBoost architecture and training-only selection rule were used. The calendar median was refit on alternative 2023–2024 training rows, and the model was saved separately. No generator state, future realised demand or weather was supplied to predictors. Scores for each path compare methods **within that path**; direct old-versus-new score changes reflect a changed target distribution.",
              "", "| Path | Period | Latest MAE | Previous day MAE | Previous week MAE | Calendar MAE | XGBoost MAE | XGBoost RMSE | XGBoost bias |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for path,result in (("Frozen repeated noise",original),("Independent noise",alt)):
        for part in ("tune","evaluate"):
            m=result[part]["methods"]
            lines.append(f"| {path} | {part} | {f(m['latest_persistence']['mae_kw'],4)} | {f(m['previous_local_day']['mae_kw'],4)} | {f(m['previous_local_week']['mae_kw'],4)} | {f(m['training_calendar_profile']['mae_kw'],4)} | {f(m['demand_xgb_v1']['mae_kw'],4)} | {f(m['demand_xgb_v1']['rmse_kw'],4)} | {f(m['demand_xgb_v1']['bias_kw'],4)} |")
    lines += ["", "The independent-noise model's selected boosting iteration was "+str(metadata["best_iteration"])+", fit runtime "+f(metadata["fit_runtime_s"],2)+" s, size "+f(metadata["model_bytes"]/2**20,2)+" MiB; its tuning-selected method was **"+alt["tuning_selection_method"]+"**. Full 144-horizon and conditional metrics, training curve and source fingerprints are in [`data/models/demand_forecast_independent_noise_v1`](models/demand_forecast_independent_noise_v1/results.json).",
              "", "## Matched financial robustness on alternative demand", "",
              "The two prespecified 48-hour windows are 20 February (negative-price tuning) and 8 August (low-solar reused development). Every listed policy and the certified MILP was **recomputed** against the same alternative realised demand path, including settlement, wear and terminal adjustment. Frozen price/solar response sources do not use modeled household load; the demand model and completed histories use the alternative path. The original-path gains are shown only as within-path differences, never as matched dollar-level comparisons across different loads.",
              "", "| Demand path | Window | Threshold adjusted AUD | Original MPC adjusted AUD | Combined adjusted AUD | Certified MILP adjusted AUD | Combined − original AUD | MILP − combined AUD |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for day in ("2025-02-20","2025-08-08"):
        for path,case in (("Frozen repeated noise",combined["episodes"][day]),
                          ("Independent noise",financial["episodes"][day])):
            p=case["policies"]
            metric=lambda key:p[key]["metrics"]["adjusted_reward"]
            milp=(case["certified_milp"]["metrics"]["adjusted_reward"]
                  if path.startswith("Frozen") else metric("milp"))
            lines.append("| "+path+" | "+day+" | "+" | ".join(f(x) for x in
                         (metric("decision_threshold"),metric("original"),metric("combined"),
                          milp,metric("combined")-metric("original"),milp-metric("combined")))+" |")
    lines += ["", "The alternative financial checkpoint also saves self-consumption, cash/net/adjusted reward, imports including charging-caused imports, exports, curtailment, wear, throughput, SOC, solver status/bound/gap and replay discrepancy. The small two-window check diagnoses sensitivity to one synthetic noise defect. It cannot establish field demand behaviour, actual battery economics, or a robust controller change. The original persistence controller remains provisional.",
              "", "See [forecast MAE comparison](../plots/combined_mpc_v1/noise_forecast_comparison.png) and [matched path control gains](../plots/combined_mpc_v1/noise_financial_comparison.png). No held-out summer or hardware was used.", ""]
    (ROOT/"data/DEMAND_NOISE_ROBUSTNESS_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    combined_report();noise_report()
