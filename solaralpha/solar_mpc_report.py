"""Render the separate offline solar-forecast/MPC financial report."""

import json

from solaralpha.historical_pipeline import ROOT
from solaralpha.solar_mpc_experiment import RESULT, SOLAR_RESULTS


REPORT = ROOT / "data/SOLAR_MPC_RESULTS.md"
LABEL = {"solar_persistence_original": "Original solar persistence MPC",
         "solar_persistence_masked": "Night-masked solar persistence MPC",
         "solar_clear_adjusted": "Clear-sky-adjusted MPC",
         "solar_xgb_v1": "Solar XGBoost MPC",
         "solar_hybrid_tuned": "Tuning-selected solar hybrid MPC",
         "solar_oracle_offline": "Offline solar oracle MPC",
         "decision_threshold": "Decision-time threshold",
         "decision_self": "Decision-time self-consumption"}


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def aggregate(cases, policies):
    additive = ("cash_flow", "reward", "adjusted_reward", "import_kwh", "export_kwh",
                "curtailed_kwh", "solar_self_consumed_kwh", "wear", "throughput_kwh",
                "import_due_to_charging_kwh",
                "import_holding_above_reserve_kwh", "physically_displaceable_hold_import_kwh",
                "zero_solar_grid_charge_kwh", "ordinary_interval_net_profit_aud",
                "extreme_interval_net_profit_aud", "simulation_runtime_s")
    result = {}
    for name in policies:
        entries = [case["policies"][name]["metrics"] for case in cases]
        totals = {key: sum(e.get(key, 0.0) for e in entries) for key in additive}
        totals["min_soc"] = min(e["min_soc"] for e in entries)
        totals["max_soc"] = max(e["max_soc"] for e in entries)
        totals["mean_final_soc"] = sum(e["final_soc"] for e in entries)/len(entries)
        morning = [e["morning_06_capacity_headroom_kwh"] for e in entries
                   if e["morning_06_capacity_headroom_kwh"] is not None]
        totals["mean_morning_headroom_kwh"] = sum(morning)/len(morning) if morning else None
        totals["decision_mean_ms_weighted"] = sum(
            e["decision_mean_ms"]*len(case["policies"][name]["trace"])
            for e, case in zip(entries, cases))/sum(
                len(case["policies"][name]["trace"]) for case in cases)
        result[name] = totals
    return result


def group_table(lines, name, cases, policies):
    if not cases:
        return
    scores = aggregate(cases, policies)
    base = scores["solar_persistence_original"]["adjusted_reward"]
    threshold = scores["decision_threshold"]["adjusted_reward"]
    self_use = scores["decision_self"]["adjusted_reward"]
    oracle = scores["solar_oracle_offline"]["adjusted_reward"]
    gap = oracle-base
    lines.extend((f"### {name}", "", f"{len(cases)} matched episodes; "
                  "adjusted sums include one final-minus-initial energy adjustment per episode.", "",
                  "| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ original | Δ threshold | Δ self | Ordinary net | Spike-tagged net | Oracle capture |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
    for policy in policies:
        m = scores[policy]
        capture = ((m["adjusted_reward"]-base)/gap if gap > .10 else None)
        lines.append("| " + " | ".join((LABEL[policy], number(m["cash_flow"]),
            number(m["reward"]), number(m["adjusted_reward"]),
            number(m["adjusted_reward"]-base), number(m["adjusted_reward"]-threshold),
            number(m["adjusted_reward"]-self_use),
            number(m["ordinary_interval_net_profit_aud"]),
            number(m["extreme_interval_net_profit_aud"]),
            number(capture, 2))) + " |")
    lines.extend(("", "| Policy | Import kWh | Import due to charging kWh | Export kWh | Solar self-use kWh | Curtail kWh | Wear AUD | Throughput kWh | Held import above reserve kWh | Physically displaceable held import kWh | Zero-solar grid charge kWh | Mean 06:00 free battery kWh | Min/Max SOC | Mean final SOC | Mean decision ms | Sim runtime s |",
                  "| --- " + "| ---: " * 15 + "|"))
    for policy in policies:
        m = scores[policy]
        lines.append("| " + " | ".join((LABEL[policy], number(m["import_kwh"]),
            number(m["import_due_to_charging_kwh"]),
            number(m["export_kwh"]), number(m["solar_self_consumed_kwh"]),
            number(m["curtailed_kwh"]), number(m["wear"]),
            number(m["throughput_kwh"]),
            number(m["import_holding_above_reserve_kwh"]),
            number(m["physically_displaceable_hold_import_kwh"]),
            number(m["zero_solar_grid_charge_kwh"]),
            number(m["mean_morning_headroom_kwh"]),
            f"{m['min_soc']*100:.1f}%/{m['max_soc']*100:.1f}%",
            f"{m['mean_final_soc']*100:.1f}%",
            number(m["decision_mean_ms_weighted"], 1),
            number(m["simulation_runtime_s"], 1))) + " |")
    lines.append("")


def accuracy_finance_table(lines, title, keys, payload):
    practical = [name for name in payload["metadata"]["policies"]
                 if name.startswith("solar_") and name != "solar_oracle_offline"]
    rows = []
    for name in practical:
        errors = payload["solar_accuracy"]
        count = sum(errors[key][name]["available_pairs"] for key in keys)
        mae = sum(errors[key][name]["mae_kw"]*errors[key][name]["available_pairs"]
                  for key in keys)/count
        adjusted = sum(payload["episodes"][key]["policies"][name]["metrics"]["adjusted_reward"]
                       for key in keys)
        rows.append((name, mae, adjusted))
    error_rank = {name: i+1 for i, (name, _, _) in enumerate(sorted(rows, key=lambda x:x[1]))}
    finance_rank = {name: i+1 for i, (name, _, _) in enumerate(sorted(rows, key=lambda x:-x[2]))}
    lines.extend((f"### Solar error versus adjusted reward: {title}", "",
                  "Errors use only matched targets inside the episodes; ranks include the "
                  "original and masked persistence controls.", "",
                  "| Practical solar input | MAE kW | MAE rank | Adjusted AUD | Reward rank |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    for name, mae, adjusted in rows:
        lines.append(f"| {LABEL[name]} | {mae:.4f} | {error_rank[name]} | "
                     f"{adjusted:.3f} | {finance_rank[name]} |")
    lines.append("")


def render(results_path=RESULT, output=REPORT):
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    policies = payload["metadata"]["policies"]
    selection = payload["selection"]["decision"]
    solar_benchmark = json.loads(SOLAR_RESULTS.read_text(encoding="utf-8"))
    evaluation = solar_benchmark["reused_evaluation"]["metrics"]
    k = selection["crossover_steps"]
    clear_h = evaluation["clear_adjusted_persistence"]["per_horizon_mae_kw"]
    xgb_h = evaluation["solar_xgb_v1"]["per_horizon_mae_kw"]
    hybrid_eval_mae = (sum(clear_h[:k])+sum(xgb_h[k:]))/144
    episodes = payload["episodes"]
    lines = ["# Solar forecast inputs to fixed MPC: development financial comparison", "",
             "This is an **offline diagnostic with modeled solar**, hypothetical battery/tariff and "
             "previously examined development dates. It is not a household bill forecast or an "
             "independent test. The December 2025–February 2026 held-out period was untouched. "
             "[Fixed design](SOLAR_MPC_EXPERIMENT_SPEC.md).", "",
             "## Fixed comparison and solar forecast selection", "",
             "Each five-minute decision uses the same frozen tuning-selected 144-point wholesale "
             "price hybrid, latest-completed household load, 12-hour MPC, 0.25 kWh bins, "
             "$0.15/kWh internal terminal value and $0.20/kWh evaluation adjustment. "
             "Only the 144-point solar trajectory changes between MPC policies. "
             "The original last-reading persistence is retained unmasked. The offline oracle "
             "alone sees future episode solar; beyond the episode edge it returns to original "
             "persistence solar. All policies settle against the same actual episode observations.", "",
             f"The tuning-only single-crossover rule selected **{selection['crossover_minutes']} minutes** "
             f"of clear-sky adjustment, followed by solar XGBoost. Its saved tuning MAE is "
             f"**{selection['selected_mae_kw']:.4f} kW**, versus "
             f"{selection['all_clear_mae_kw']:.4f} all-clear and "
             f"{selection['all_xgb_mae_kw']:.4f} all-XGBoost. "
             f"Hybrid constructed: **{selection['constructed']}**. This choice was frozen before "
             "the financial backtest or reused evaluation scores. Its frozen crossover "
             f"has **{hybrid_eval_mae:.4f} kW** mean MAE on reused July–November evaluation, "
             f"versus {evaluation['clear_adjusted_persistence']['mae_kw']:.4f} clear and "
             f"{evaluation['solar_xgb_v1']['mae_kw']:.4f} XGBoost; this period is not an "
             "independent test.", "",
             f"Night masking differs from raw original persistence at "
             f"**{payload['metadata']['solar_response']['masked_differs_from_original_pairs']:,}** "
             "origin/horizon pairs across the prepared decisions, and is kept as its own control. "
             f"The 12-decision smoke check used "
             f"**{payload['smoke']['masked_fallbacks']}** masked-solar fallbacks. "
             "The model and source response checksums are stored in the result JSON. "
             f"Preparing all {payload['metadata']['solar_response']['decision_count']:,} "
             "unique solar decision responses took "
             f"**{payload['solar_preparation_runtime_s']:.1f} s** on this machine, before "
             f"MPC simulation time; the checkpointed policy/episode loop took "
             f"**{payload['runtime_s']:.1f} s**. Frozen price-input verification and source "
             "loading occur before these two timers. The saved XGBoost model is about "
             "1.01 MB.", "",
             "## Financial outcomes", "",
             "`Cash = export receipts − import expense`; `net = cash − battery wear`; "
             "`adjusted = net + 0.95 × $0.20 × (final − initial battery kWh)`. "
             "Deltas and opportunity capture use **adjusted** reward. Capture is shown only "
             "when the oracle beats original persistence by more than $0.10 in that group; "
             "negative or above-one values are possible because oracle MPC is approximate. "
             "Runtime values for the original persistence and rule controls come from the "
             "previous fingerprint-verified run; new solar variants were timed in this run, "
             "so small timing differences are not a controlled speed benchmark. "
             "Ordinary/spike columns split net interval rewards by whether the **original** "
             "wholesale price exceeded $1.10/kWh, including under the price-cap counterfactual. "
             "This does not attribute terminal energy value to an interval.", ""]
    original_observed = [episodes[f"observed:{day}"] for day in
                         ("2025-07-04", "2025-09-20", "2025-11-26")]
    original_capped = [episodes[f"capped:{day}"] for day in
                       ("2025-07-04", "2025-09-20", "2025-11-26")]
    tune = [episodes[day] for day in ("2025-02-10", "2025-02-20", "2025-05-21")]
    evaluate = [episodes[day] for day in ("2025-08-08", "2025-10-11")]
    grouped = (("Three observed original days", original_observed,
                ("observed:2025-07-04", "observed:2025-09-20", "observed:2025-11-26")),
               ("Three capped original days", original_capped,
                ("capped:2025-07-04", "capped:2025-09-20", "capped:2025-11-26")),
               ("Three January–June 48-hour windows", tune,
                ("2025-02-10", "2025-02-20", "2025-05-21")),
               ("Two reused July–November 48-hour windows", evaluate,
                ("2025-08-08", "2025-10-11")))
    for title, subset, keys in grouped:
        group_table(lines, title, subset, policies)
        accuracy_finance_table(lines, title, keys, payload)
    lines += ["## Episode-level comparison", "",
              "| Episode | Policy | Cash AUD | Net AUD | Adjusted AUD | Δ original | "
              "Import kWh | Export kWh | Curtail kWh | Final SOC | Oracle capture |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, case in episodes.items():
        for policy in policies:
            m = case["policies"][policy]["metrics"]
            lines.append("| " + " | ".join((key, LABEL[policy], number(m["cash_flow"]),
                number(m["reward"]), number(m["adjusted_reward"]),
                number(m["adjusted_delta_vs_original_aud"]), number(m["import_kwh"]),
                number(m["export_kwh"]), number(m["curtailed_kwh"]),
                f"{m['final_soc']*100:.1f}%", number(m["oracle_opportunity_capture"], 2))) + " |")
    lines += ["", "## Matched solar forecast errors inside each episode", "",
              "Only targets **inside** each episode are scored; near the end the available "
              "forecast window shortens. These rows are not directly comparable with the "
              "full-horizon 2025 solar leaderboard. The 48-hour windows and three days have "
              "overlapping forecast targets, so pair counts are not independent samples.", "",
              "| Episode | Solar input | Available pairs | MAE kW | First hour MAE | Later hours MAE |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for key, values in payload["solar_accuracy"].items():
        for method, metric in values.items():
            lines.append("| " + " | ".join((key, LABEL[method],
                f"{metric['available_pairs']:,}", number(metric["mae_kw"]),
                number(metric["first_hour_mae_kw"]),
                number(metric["later_hours_mae_kw"]))) + " |")
    lines += ["", "## Same-state first-action checks", "",
              "All rows at a given decision start from the **original persistence MPC's SOC**. "
              "That is the current fixed-$0.15 controller path, so it can differ from the "
              "older $0.20 bottleneck example's SOC and immediate opportunity. "
              "Price and load predictions and current-interval settlement are held fixed; "
              "only the solar trajectory changes. Immediate reward changes are physical "
              "one-step counterfactuals, not the full-episode gain.", "",
              "| Decision | Before SOC | Solar input | Predicted +0 / actual kW | "
              "Requested / executed kW | Immediate net AUD | Import / export / curtail kWh | "
              "Available-horizon solar MAE kW |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, clocks in payload["same_state"].items():
        for clock, item in clocks.items():
            for method, choice in item["choices"].items():
                lines.append("| " + " | ".join((f"{key} {clock}",
                    f"{item['soc_before']*100:.1f}%", LABEL[method],
                    f"{choice['forecast_solar_h0_kw']:.2f}/{item['realised_solar_h0_kw']:.2f}",
                    f"{choice['requested_kw']:.2f}/{choice['executed_kw']:.2f}",
                    number(choice["immediate_net_aud"], 4),
                    f"{choice['immediate_import_kwh']:.3f}/"
                    f"{choice['immediate_export_kwh']:.3f}/"
                    f"{choice['immediate_curtailed_kwh']:.3f}",
                    number(choice["forecast_solar_available_mae_kw"]))) + " |")
    lines += ["", "## One-step missed export headroom in November's spike intervals", "",
              "For each original-wholesale >$1.10/kWh interval, this holds the policy's "
              "starting battery energy fixed and tries its maximum discharge request. "
              "It counts only extra export with positive **immediate** net reward. "
              "It does not subtract the future value of depleted battery energy, so it is "
              "an opportunity diagnostic rather than achievable episode profit.", "",
              "| Scenario | Policy | Intervals with profitable extra export | Extra export kWh | "
              "One-step net gain AUD |",
              "| --- | --- | ---: | ---: | ---: |"]
    for scenario in ("observed", "capped"):
        case = episodes[f"{scenario}:2025-11-26"]
        for method in policies:
            m = case["policies"][method]["metrics"]
            lines.append(f"| {scenario} | {LABEL[method]} | "
                         f"{m['spike_headroom_intervals']} | "
                         f"{m['spike_export_headroom_kwh']:.3f} | "
                         f"{m['spike_one_step_gain_aud']:.3f} |")
    observed_totals = aggregate(original_observed, policies)
    capped_totals = aggregate(original_capped, policies)
    reused_totals = aggregate(evaluate, policies)
    september = payload["same_state"]["observed:2025-09-20"]["18:45"]
    november = payload["same_state"]["observed:2025-11-26"]["12:00"]
    oct_case = episodes["2025-10-11"]["policies"]
    ordinary_base = observed_totals["solar_persistence_original"]
    ordinary_xgb = observed_totals["solar_xgb_v1"]
    reused_base = reused_totals["solar_persistence_original"]
    reused_xgb = reused_totals["solar_xgb_v1"]
    lines += ["", "### Measured mechanisms in this checkpoint", "",
              f"On the two reused 48-hour windows, original persistence earns "
              f"**${reused_base['adjusted_reward']:.3f} adjusted**, while clear-sky, "
              f"XGBoost and the frozen hybrid earn "
              f"**${reused_totals['solar_clear_adjusted']['adjusted_reward']:.3f} / "
              f"${reused_xgb['adjusted_reward']:.3f} / "
              f"${reused_totals['solar_hybrid_tuned']['adjusted_reward']:.3f}**. "
              f"The oracle is only **${reused_totals['solar_oracle_offline']['adjusted_reward']:.3f}**, "
              f"a ${reused_totals['solar_oracle_offline']['adjusted_reward']-reused_base['adjusted_reward']:.3f} "
              "difference; the prespecified $0.10 opportunity-capture denominator is not met. "
              f"XGBoost grid imports rise from {reused_base['import_kwh']:.3f} to "
              f"{reused_xgb['import_kwh']:.3f} kWh, including additional grid draw from "
              f"charging of {reused_xgb['import_due_to_charging_kwh']:.3f} versus "
              f"{reused_base['import_due_to_charging_kwh']:.3f} kWh. "
              "It also uses more battery throughput and wear. These are observed path "
              "differences, not a claim that one forecast error alone caused them.", "",
              f"In the October high-solar window, clear-sky/XGBoost/hybrid curtailment is "
              f"{oct_case['solar_clear_adjusted']['metrics']['curtailed_kwh']:.3f}/"
              f"{oct_case['solar_xgb_v1']['metrics']['curtailed_kwh']:.3f}/"
              f"{oct_case['solar_hybrid_tuned']['metrics']['curtailed_kwh']:.3f} kWh versus "
              f"{oct_case['solar_persistence_original']['metrics']['curtailed_kwh']:.3f} kWh "
              "for original persistence. Less curtailment and more 06:00 capacity headroom "
              "did not offset the import, wear and ending-energy effects on adjusted reward. "
              f"Across these groups, zero-solar incremental grid charging is "
              f"{reused_base['zero_solar_grid_charge_kwh']:.3f} kWh for original and "
              f"{reused_xgb['zero_solar_grid_charge_kwh']:.3f} kWh for XGBoost; this sample "
              "does not demonstrate extra overnight grid charging from the solar model.", "",
              f"At 20 September 18:45, the current fixed-$0.15 original controller starts "
              f"at {september['soc_before']*100:.1f}% SOC and every solar input requests "
              f"{september['choices']['solar_persistence_original']['requested_kw']:.2f} kW. "
              "Solar is zero then, so this is not the old fixed-$0.20 hold/import case. "
              f"At 26 November 12:00, realised proxy solar is "
              f"{november['realised_solar_h0_kw']:.2f} kW, versus original/clear/XGBoost "
              f"+0 forecasts of {november['choices']['solar_persistence_original']['forecast_solar_h0_kw']:.2f}/"
              f"{november['choices']['solar_clear_adjusted']['forecast_solar_h0_kw']:.2f}/"
              f"{november['choices']['solar_xgb_v1']['forecast_solar_h0_kw']:.2f} kW. "
              "All practical policies hold at the common starting SOC, while the solar "
              "oracle requests full discharge. Its immediate realised net is higher by "
              f"${november['choices']['solar_oracle_offline']['immediate_net_aud']-november['choices']['solar_persistence_original']['immediate_net_aud']:.3f}; "
              "this one-step gain excludes the later value of battery energy.", "",
              f"Across the original observed three days, the spike-tagged interval net is "
              f"${ordinary_base['extreme_interval_net_profit_aud']:.3f} for original and "
              f"${ordinary_xgb['extreme_interval_net_profit_aud']:.3f} for XGBoost. "
              f"XGBoost changes ordinary-interval net by "
              f"${ordinary_xgb['ordinary_interval_net_profit_aud']-ordinary_base['ordinary_interval_net_profit_aud']:.3f}, "
              "but its lower terminal-adjusted result shows that net interval cash alone "
              "does not settle the comparison. Under capped prices, XGBoost captures "
              f"{(capped_totals['solar_xgb_v1']['adjusted_reward']-capped_totals['solar_persistence_original']['adjusted_reward'])/(capped_totals['solar_oracle_offline']['adjusted_reward']-capped_totals['solar_persistence_original']['adjusted_reward']):.1%} "
              "of the positive oracle gain on the three original days. The capped episode "
              "is a counterfactual, not a retailer tariff estimate.", ""]
    lines += ["", "## Interpretation and limits", "",
              "The report's financial rankings are outcomes of the frozen controller on these "
              "development episodes, not proof of general improvement. Forecast MAE and "
              "battery reward weight errors differently: a solar error matters most when it "
              "changes an actionable import/export or charging decision at a relevant price. "
              "Same-state checks above isolate the first action, while episode traces include "
              "subsequent SOC feedback and replanning. The oracle knows future modeled solar "
              "inside the episode but retains the same finite-horizon, action-bin and terminal "
              "approximations as practical MPC. It is not a certified whole-episode optimum "
              "or a guaranteed reward upper bound. In the May low-solar window it earns "
              "−$10.690 adjusted versus −$10.668 for original persistence; thus the fixed "
              "design's phrase 'information bound' must be read as a non-deployable input "
              "diagnostic, not a formal mathematical bound.", "",
              "Zero-solar grid charging is incremental import caused by executed charging in "
              "intervals where the proxy solar output is ≤0.01 kW; it does not identify "
              "astronomical night exactly. Mean 06:00 free battery capacity shows whether a "
              "policy left physical space for later solar; it does not reveal the planner's "
              "intent. Physically displaceable held imports are immediate full-discharge "
              "counterfactuals, not proven net gains after wear and future energy value. "
              "Solar self-consumption is the simulator's one-bus "
              "attribution convention. The modeled output repeats each ERA5 hourly mean over "
              "twelve five-minute intervals. Thus these scores do not validate actual panel "
              "telemetry, five-minute cloud ramps, true retailer tariffs or household profit. "
              "The current controller's one-survivor-within-bin weakness remains open for "
              "future algorithmic research; no MPC optimizer setting was changed.", "",
              "Plots are saved under `plots/forecasting/solar_mpc_v1/`; the JSON checkpoint "
              "contains full policy traces, input hashes, fallback counts, forecast errors "
              "and per-policy runtime. No price or solar model was retrained.", ""]
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(render())
