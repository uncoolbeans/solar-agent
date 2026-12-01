"""Render the completed, offline MPC bottleneck experiment and trace diagnostics."""

from datetime import timezone
import json
import os
from pathlib import Path
from statistics import mean

_matplotlib_cache = Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.forecast_mpc_experiment import DAYS, HORIZON, PriceForecastProvider
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.mpc_bottleneck import (
    ABLATIONS, EVALUATE_WINDOWS, HORIZON_HOURS, ORIGINAL_RESULT, RESULT,
    TERMINAL_VALUES, TUNE_WINDOWS, _prepare,
)
from solaralpha.solar_sim import battery_transition


REPORT = ROOT / "data/MPC_BOTTLENECK_RESULTS.md"
PLOTS = ROOT / "plots/mpc_bottleneck_v1"
DIAGNOSTICS = RESULT.parent / "diagnostics.json"
SUM_KEYS = ("cash_flow", "reward", "adjusted_reward", "import_kwh", "export_kwh",
            "wear", "throughput_kwh", "import_due_to_charging_kwh",
            "import_while_holding_kwh", "curtailed_kwh")


def _sum(entries):
    return {key: sum(e["metrics"][key] for e in entries) for key in SUM_KEYS}


def _f(value, digits=3):
    return f"{value:+.{digits}f}" if value < 0 else f"{value:.{digits}f}"


def _table(headers, rows):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" + "\n".join(
        "| " + " | ".join(str(v) for v in row) + " |" for row in rows) + "\n"


def planning_value_example(config, previous, episode, lookup, trace, index):
    """Replay the unchanged DP score at one decision, then observe rolling execution."""
    start_energy = (config.initial_soc if index == 0 else trace[index-1]["soc"]) * config.capacity_kwh
    obs = episode[index]
    view = decision_view(obs.time, start_energy / config.capacity_kwh,
                         previous if index == 0 else episode[index-1], config)
    provider = PriceForecastProvider(lookup)
    forecast = provider.forecast(view, config, HORIZON)
    if provider.fallbacks:
        raise ValueError("The frozen planning example unexpectedly fell back")
    terminal_weight = config.eta_discharge * .20
    states = {round(start_energy / DEFAULT_ENERGY_BIN_KWH): (start_energy, 0.0, 0.0)}
    for step, predicted in enumerate(forecast):
        next_states = {}
        surplus = predicted.solar_kw - predicted.load_kw
        requests = tuple(dict.fromkeys((0.0, surplus, -config.discharge_kw, config.charge_kw)))
        for energy, earned, first_action in states.values():
            for request in requests:
                next_energy, info = battery_transition(config, energy, predicted, request)
                score = earned + info["reward"]
                first = request if step == 0 else first_action
                key = round(next_energy / DEFAULT_ENERGY_BIN_KWH)
                old = next_states.get(key)
                if (old is None or score + terminal_weight * next_energy >
                        old[1] + terminal_weight * old[0] + 1e-12):
                    next_states[key] = (next_energy, score, first)
        states = next_states
    end_energy, predicted_net, first_request = max(
        states.values(), key=lambda state: state[1] + terminal_weight * state[0])
    _, requested_info = battery_transition(config, start_energy, obs, first_request)
    if abs(requested_info["power_kw"] - trace[index]["action_kw"]) > 1e-7:
        raise ValueError("Diagnostic DP does not reproduce the saved first executed action")
    if index + HORIZON > len(episode):
        raise ValueError("Planning example needs a complete within-day realised window")
    realised_net = (trace[index + HORIZON - 1]["cumulative_net_aud"] -
                    (trace[index - 1]["cumulative_net_aud"] if index else 0.0))
    realised_end_energy = trace[index + HORIZON - 1]["soc"] * config.capacity_kwh
    return {"decision_local": obs.time.isoformat(), "first_request_kw": first_request,
            "predicted_12h_net_aud": predicted_net,
            "predicted_12h_terminal_adjusted_aud": predicted_net + terminal_weight *
            (end_energy - start_energy),
            "realised_receding_12h_net_aud": realised_net,
            "realised_receding_12h_terminal_adjusted_aud": realised_net + terminal_weight *
            (realised_end_energy - start_energy)}


def diagnose_saved_days(config, episodes, responses, original):
    """Compute retrospective errors and same-state action counterfactuals."""
    found = {}
    for scenario in ("observed", "capped"):
        for day in DAYS:
            previous, episode, spot = episodes[(scenario, day)]
            lookup = responses[(scenario, day)]
            entry = original["results"][scenario][day]["policies"]["hybrid_tuned"]
            trace = entry["trace"]
            actual_price, forecast_price, actual_solar, forecast_solar = [], [], [], []
            actual_load, forecast_load, price_spreads, observed_spreads = [], [], [], []
            for i in range(len(episode) - HORIZON + 1):
                prior = previous if i == 0 else episode[i - 1]
                future = episode[i:i + HORIZON]
                response = lookup[episode[i].time.astimezone(timezone.utc)]
                predicted = np.asarray(response.predicted_wholesale_aud_per_kwh)
                realised = np.asarray([obs.buy_price - 0.17 for obs in future])
                actual_price.extend(realised)
                forecast_price.extend(predicted)
                actual_solar.extend(obs.solar_kw for obs in future)
                actual_load.extend(obs.load_kw for obs in future)
                forecast_solar.extend([prior.solar_kw] * HORIZON)
                forecast_load.extend([prior.load_kw] * HORIZON)
                price_spreads.append(float(np.ptp(predicted)))
                observed_spreads.append(float(np.ptp(realised)))
            imported = {"charging": 0.0, "holding": 0.0, "discharging": 0.0}
            action_counts = {"charging": 0, "holding": 0, "discharging": 0}
            hourly_actions = {"charging": [0] * 24, "holding": [0] * 24,
                              "discharging": [0] * 24}
            profitable_unserved = []
            feasible_hold_imports = []
            first_step_errors = []
            for i, obs in enumerate(episode):
                action = trace[i]["action_kw"]
                category = "charging" if action > 1e-9 else "discharging" if action < -1e-9 else "holding"
                action_counts[category] += 1
                hourly_actions[category][obs.time.hour] += 1
                imported[category] += trace[i]["import_kw"] * config.dt
                energy = (config.initial_soc if i == 0 else trace[i-1]["soc"]) * config.capacity_kwh
                predicted_view = decision_view(obs.time, energy / config.capacity_kwh,
                                               previous if i == 0 else episode[i-1], config)
                predicted = PriceForecastProvider(lookup).forecast(predicted_view, config, 1)[0]
                _, planned_info = battery_transition(config, energy, predicted, action)
                _, realised_info = battery_transition(config, energy, obs, action)
                _, full_discharge_info = battery_transition(config, energy, obs,
                                                            -config.discharge_kw)
                if abs(action) < 1e-9 and realised_info["import_kwh"] > 1e-9:
                    discharged_energy, discharge_info = battery_transition(
                        config, energy, obs, -config.discharge_kw)
                    displaced = realised_info["import_kwh"] - discharge_info["import_kwh"]
                    if displaced > 1e-9:
                        feasible_hold_imports.append({
                            "index": i,
                            "local_time": obs.time.isoformat(),
                            "import_kwh": realised_info["import_kwh"],
                            "physically_displaceable_import_kwh": displaced,
                            "buy_aud_per_kwh": obs.buy_price,
                            "soc_before": energy / config.capacity_kwh,
                            "one_step_score_gain_aud_at_020":
                            discharge_info["reward"] - realised_info["reward"] +
                            config.eta_discharge * .20 * (discharged_energy - energy)})
                first_step_errors.append({
                    "index": i, "local_time": obs.time.isoformat(), "action_kw": action,
                    "predicted_immediate_net_aud": planned_info["reward"],
                    "realised_immediate_net_aud": realised_info["reward"],
                    "predicted_solar_kw": predicted.solar_kw, "realised_solar_kw": obs.solar_kw,
                    "predicted_load_kw": predicted.load_kw, "realised_load_kw": obs.load_kw,
                    "predicted_spot_aud_per_kwh": predicted.buy_price - 0.17,
                    "realised_spot_aud_per_kwh": obs.buy_price - 0.17,
                    "soc_before": energy / config.capacity_kwh,
                    "export_kw": realised_info["export_kwh"] / config.dt,
                    "extra_export_kw_if_full_discharge": max(
                        0.0, full_discharge_info["export_kwh"] - realised_info["export_kwh"])
                    / config.dt})
                if abs(action) < 1e-9 and obs.sell_price > 0:
                    _, discharge_info = battery_transition(config, energy, obs,
                                                            -config.discharge_kw)
                    incremental_export = discharge_info["export_kwh"] - realised_info["export_kwh"]
                    incremental_net = discharge_info["reward"] - realised_info["reward"]
                    if incremental_export > 1e-7 and incremental_net > 1e-7:
                        profitable_unserved.append({
                            "index": i, "local_time": obs.time.isoformat(),
                            "spot_aud_per_kwh": obs.buy_price - 0.17,
                            "soc_before": energy / config.capacity_kwh,
                            "possible_extra_export_kwh": incremental_export,
                            "immediate_net_gain_aud": incremental_net})
            p = np.asarray(forecast_price)
            a = np.asarray(actual_price)
            s = np.asarray(forecast_solar) - np.asarray(actual_solar)
            l = np.asarray(forecast_load) - np.asarray(actual_load)
            errors = sorted(first_step_errors, key=lambda item: abs(
                item["predicted_immediate_net_aud"] - item["realised_immediate_net_aud"]), reverse=True)
            same_state_value_switches = []
            for held in sorted(feasible_hold_imports, key=lambda item: item["import_kwh"],
                               reverse=True)[:30]:
                i = held["index"]
                obs = episode[i]
                energy = (config.initial_soc if i == 0 else trace[i-1]["soc"]) * config.capacity_kwh
                view = decision_view(obs.time, energy / config.capacity_kwh,
                                     previous if i == 0 else episode[i-1], config)
                actions = {}
                for terminal in (.05, .20):
                    request = forecast_action(view, config, PriceForecastProvider(lookup),
                                              HORIZON, DEFAULT_ENERGY_BIN_KWH, terminal)
                    _, info = battery_transition(config, energy, obs, request)
                    actions[str(terminal)] = info["power_kw"]
                if abs(actions["0.2"] - trace[i]["action_kw"]) > 1e-7:
                    raise ValueError("Same-state 0.20 diagnostic failed to reproduce saved action")
                if actions["0.05"] != actions["0.2"]:
                    same_state_value_switches.append({**held, "executed_action_kw": actions})
                    if len(same_state_value_switches) == 2:
                        break
            found[f"{scenario}:{day}"] = {
                "full_horizon_within_day_origins": len(price_spreads),
                "forecast_price_mae_aud_per_kwh": float(np.mean(np.abs(p - a))),
                "forecast_price_bias_aud_per_kwh": float(np.mean(p - a)),
                "forecast_solar_mae_kw": float(np.mean(np.abs(s))),
                "forecast_solar_bias_kw": float(np.mean(s)),
                "forecast_load_mae_kw": float(np.mean(np.abs(l))),
                "forecast_load_bias_kw": float(np.mean(l)),
                "mean_forecast_price_spread_aud_per_kwh": mean(price_spreads),
                "mean_realised_price_spread_aud_per_kwh": mean(observed_spreads),
                "action_interval_counts": action_counts, "imports_by_executed_action_kwh": imported,
                "hourly_action_interval_counts": hourly_actions,
                "import_due_to_charging_kwh": entry["metrics"]["import_due_to_charging_kwh"],
                "import_at_reserve_kwh": entry["metrics"]["import_at_reserve_kwh"],
                "import_when_discharge_clipped_kwh": entry["metrics"]["import_when_discharge_clipped_kwh"],
                "min_soc": entry["metrics"]["min_soc"],
                "max_soc": entry["metrics"]["max_soc"],
                "final_soc": entry["metrics"]["final_soc"],
                "curtailed_kwh": entry["metrics"]["curtailed_kwh"],
                "profitable_same_state_discharge_opportunities": len(profitable_unserved),
                "physically_displaceable_hold_import_kwh": sum(
                    e["physically_displaceable_import_kwh"] for e in feasible_hold_imports),
                "hold_import_examples": sorted(feasible_hold_imports,
                                               key=lambda item: item["import_kwh"], reverse=True)[:5],
                "same_state_terminal_value_switches": same_state_value_switches,
                "same_state_discharge_examples": sorted(
                    profitable_unserved, key=lambda item: item["immediate_net_gain_aud"],
                    reverse=True)[:5],
                "largest_first_step_planning_errors": errors[:5],
                "spike_interval_examples": [e for e in first_step_errors if day == "2025-11-26"
                                            and 143 <= e["index"] <= 146],
                "rolling_plan_examples": [planning_value_example(
                    config, previous, episode, lookup, trace, i)
                    for i in ((0, 143) if day == "2025-11-26" else (0,))],
            }
    return found


def _plot(checkpoint, original, episodes, responses):
    PLOTS.mkdir(parents=True, exist_ok=True)
    for scenario in ("observed", "capped"):
        fig, axes = plt.subplots(5, 3, figsize=(14, 13), sharex="col")
        for col, day in enumerate(DAYS):
            cases = {
                "ML MPC": checkpoint["ablation"][f"{scenario}:{day}"]["ml_all_persistence"],
                "all oracle": checkpoint["ablation"][f"{scenario}:{day}"]["oracle_all"],
                "threshold": original["results"][scenario][day]["policies"]["decision_threshold"],
            }
            for label, entry in cases.items():
                trace = entry["trace"]
                hours = np.arange(len(trace)) / 12
                axes[0, col].plot(hours, [v["soc"] * 100 for v in trace], label=label)
                axes[1, col].plot(hours, [v["action_kw"] for v in trace], label=label, alpha=.8)
                axes[2, col].plot(hours, [v["import_kw"] for v in trace], label=label, alpha=.8)
                axes[3, col].plot(hours, [v["export_kw"] for v in trace], label=label, alpha=.8)
                axes[4, col].plot(hours, [v["cumulative_net_aud"] for v in trace], label=label)
            axes[0, col].set_title(f"{day} ({scenario})")
            axes[4, col].set_xlabel("Hours from local midnight")
        for row, label in enumerate(("SOC (%)", "Executed battery kW", "Grid import kW",
                                     "Grid export kW", "Cumulative net AUD")):
            axes[row, 0].set_ylabel(label)
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(PLOTS / f"traces_{scenario}.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for col, day in enumerate(DAYS):
            entries = checkpoint["ablation"][f"{scenario}:{day}"]
            base = entries["ml_all_persistence"]["metrics"]["adjusted_reward"]
            names = list(ABLATIONS)
            gains = [entries[name]["metrics"]["adjusted_reward"] - base for name in names]
            axes[col].barh(range(len(names)), gains)
            axes[col].set_yticks(range(len(names)), names)
            axes[col].axvline(0, color="black", linewidth=.7)
            axes[col].set_title(day)
            axes[col].set_xlabel("Adjusted gain vs ML MPC (AUD)")
        fig.tight_layout()
        fig.savefig(PLOTS / f"ablation_{scenario}.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for day in DAYS:
            terminal = checkpoint["terminal_original"][f"{scenario}:{day}"]
            horizon = checkpoint["horizon_original"][f"{scenario}:{day}"]
            original_adjusted = terminal["0.20"]["metrics"]["adjusted_reward"]
            axes[0, 0].plot(TERMINAL_VALUES, [terminal[f"{v:.2f}"]["metrics"]["adjusted_reward"]
                                                    - original_adjusted
                                                    for v in TERMINAL_VALUES], marker="o", label=day)
            axes[1, 0].plot(TERMINAL_VALUES, [terminal[f"{v:.2f}"]["metrics"]["import_kwh"]
                                                    for v in TERMINAL_VALUES], marker="o", label=day)
            axes[0, 1].plot(HORIZON_HOURS, [horizon[str(h)]["metrics"]["adjusted_reward"]
                                                - original_adjusted
                                                for h in HORIZON_HOURS], marker="o", label=day)
            axes[1, 1].plot(HORIZON_HOURS, [horizon[str(h)]["metrics"]["decision_mean_ms"]
                                                for h in HORIZON_HOURS], marker="o", label=day)
        for ax, title, xlabel, ylabel in zip(
            axes.flat,
            ("Terminal value: adjusted gain", "Planning horizon: adjusted gain",
             "Terminal value: grid imports", "Planning horizon: mean decision runtime"),
            ("Internal AUD/kWh", "Hours", "Internal AUD/kWh", "Hours"),
            ("AUD vs original", "AUD vs original", "kWh", "ms")):
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=.25)
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(PLOTS / f"sensitivity_{scenario}.png", dpi=150)
        plt.close(fig)
    for day in DAYS:
        previous, episode, _ = episodes[("observed", day)]
        lookup = responses[("observed", day)]
        x = np.arange(len(episode)) / 12
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        axes[0].plot(x, [o.buy_price - .17 for o in episode], label="settled spot")
        axes[0].plot(x, [lookup[o.time.astimezone(timezone.utc)]
                              .predicted_wholesale_aud_per_kwh[0] for o in episode],
                     label="decision-time +0 forecast", alpha=.8)
        for row, name in ((1, "solar_kw"), (2, "load_kw")):
            axes[row].plot(x, [getattr(o, name) for o in episode], label="realised")
            axes[row].plot(x, [getattr(previous if i == 0 else episode[i-1], name)
                               for i in range(len(episode))], label="latest completed", alpha=.8)
            axes[row].legend()
        axes[0].legend()
        axes[0].set_ylabel("AUD/kWh")
        axes[1].set_ylabel("Solar kW")
        axes[2].set_ylabel("Load kW")
        axes[2].set_xlabel("Hours from local midnight")
        fig.suptitle(day)
        fig.tight_layout()
        fig.savefig(PLOTS / f"inputs_{day}.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for label in ("decision_self", "decision_threshold", "original_12h_020",
                  "selected_terminal_only", "selected_horizon_only"):
        axes[0].plot(EVALUATE_WINDOWS,
                     [checkpoint["evaluation"][w][label]["metrics"]["adjusted_reward"]
                      for w in EVALUATE_WINDOWS], marker="o", label=label)
        axes[1].plot(EVALUATE_WINDOWS,
                     [checkpoint["evaluation"][w][label]["metrics"]["import_kwh"]
                      for w in EVALUATE_WINDOWS], marker="o", label=label)
    axes[0].set_ylabel("Adjusted AUD / 48h")
    axes[1].set_ylabel("Imports kWh / 48h")
    axes[1].set_xlabel("Reused July–November window start")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "reused_development_windows.png", dpi=150)
    plt.close(fig)


def _summary_rows(entries, baseline, threshold, self_policy):
    rows = []
    for name, group in entries.items():
        m = _sum(group)
        rows.append((name, *(_f(m[k]) for k in ("cash_flow", "reward", "adjusted_reward")),
                     _f(m["reward"] - baseline["reward"]),
                     _f(m["adjusted_reward"] - baseline["adjusted_reward"]),
                     _f(m["reward"] - threshold["reward"]),
                     _f(m["adjusted_reward"] - threshold["adjusted_reward"]),
                     _f(m["reward"] - self_policy["reward"]),
                     _f(m["adjusted_reward"] - self_policy["adjusted_reward"]),
                     *(_f(m[k]) for k in ("import_kwh", "export_kwh", "wear", "throughput_kwh"))))
    return rows


SUMMARY_HEADERS = ("Input/setting", "Cash AUD", "Net AUD", "Adjusted AUD",
                   "Δ net vs ML", "Δ adj vs ML", "Δ net vs threshold", "Δ adj vs threshold",
                   "Δ net vs self", "Δ adj vs self", "Import kWh", "Export kWh",
                   "Wear AUD", "Throughput kWh")


def render(checkpoint, diagnostics, original):
    lines = ["# Offline MPC bottleneck diagnosis and sensitivity", "",
             "**Development diagnostic only.** The July–November windows have been examined before. "
             "The December 2025–February 2026 held-out period was untouched. All-oracle inputs "
             "exist only in the offline runner and are unavailable to an ordinary agent. "
             "The battery, tariff, degradation, state discretisation, action choices and "
             "evaluator terminal value ($0.20/kWh) were fixed. At a diagnostic episode edge, "
             "an oracle field has no observed future; price continues on the same frozen ML "
             "forecast and solar/load continue on persistence. This limits the oracle contrast "
             "near the edge.", "",
             "## Design and accounting", "",
             "[Fixed experiment specification](MPC_BOTTLENECK_SPEC.md). A 12-hour forecast has "
             "144 five-minute values. Shorter MPC horizons use exact 12/36/72-value prefixes "
             "without changing model forecasts. Each MPC replans every five minutes and executes "
             "only the first action. Internal terminal value changes the planner's preference "
             "for stored energy; the evaluator always adds "
             "`0.95 × 0.20 × (final energy − initial energy)` once per episode. "
             "Cash flow equals export receipts minus grid import expense; net subtracts modeled "
             "battery wear; adjusted adds the terminal energy correction. Three-day sums are "
             "independent daily resets, while each 48-hour window has one uninterrupted SOC path.", ""]
    lines += ["For a reconstructed decision, the MPC's internal score is the sum of predicted "
              "five-minute net rewards plus `0.95 × internal_value × predicted ending kWh`. "
              "The report subtracts the constant starting-energy term to compare its 12-hour "
              "projection with the next 12 hours of receding execution. Those paths can differ "
              "because the controller replans every interval. In a simple one-step interval "
              "where discharge offsets grid imports, the approximate score gain per AC kWh "
              "is `buy price − $0.05 wear − internal terminal value`. Thus a $0.20 value "
              "can rationally make the controller hold while buying below $0.25/kWh, "
              "even above reserve. Future opportunities and export constraints can alter this.", ""]
    for scenario in ("observed", "capped"):
        lines += [f"## {scenario.capitalize()} scenario", ""]
        if scenario == "capped":
            lines += ["The $1.10/kWh cap is applied to settlement and historic price features "
                      "before inference; it does not remove every high-price opportunity. "
                      "The capped run is an illustrative stress test, not a retailer quote.", ""]
        lines += ["### Forecast-input ablation, three-day sums", ""]
        keys = [f"{scenario}:{d}" for d in DAYS]
        base = _sum([checkpoint["ablation"][k]["ml_all_persistence"] for k in keys])
        threshold = _sum([original["results"][scenario][d]["policies"]["decision_threshold"] for d in DAYS])
        self_policy = _sum([original["results"][scenario][d]["policies"]["decision_self"] for d in DAYS])
        groups = {name: [checkpoint["ablation"][k][name] for k in keys] for name in ABLATIONS}
        lines += [_table(SUMMARY_HEADERS, _summary_rows(groups, base, threshold, self_policy)), ""]
        ablation_rows = []
        for day in DAYS:
            entries = checkpoint["ablation"][f"{scenario}:{day}"]
            base_m = entries["ml_all_persistence"]["metrics"]
            threshold_m = original["results"][scenario][day]["policies"]["decision_threshold"]["metrics"]
            for name in ABLATIONS:
                m = entries[name]["metrics"]
                ablation_rows.append((day, name, *(_f(m[k]) for k in
                                                    ("cash_flow", "reward", "adjusted_reward",
                                                     "import_kwh", "export_kwh")),
                                      _f(m["adjusted_reward"] - base_m["adjusted_reward"]),
                                      _f(m["adjusted_reward"] - threshold_m["adjusted_reward"]),
                                      f"{m['final_soc']:.1%}"))
        lines += [_table(("Day", "Input", "Cash AUD", "Net AUD", "Adjusted AUD",
                          "Import kWh", "Export kWh", "Δ adj vs ML", "Δ adj vs threshold",
                          "Final SOC"), ablation_rows), ""]
        optimum_rows = []
        for day in DAYS:
            oracle = checkpoint["ablation"][f"{scenario}:{day}"]["oracle_all"]["metrics"]["adjusted_reward"]
            optimum = original["results"][scenario][day]["policies"]["perfect_foresight"]["metrics"]["adjusted_reward"]
            optimum_rows.append((day, _f(oracle), _f(optimum), _f(optimum - oracle)))
        lines += [_table(("Day", "All-oracle 12h adjusted AUD", "Whole-episode MILP adjusted AUD",
                          "Remaining gap AUD"), optimum_rows),
                  "The previously certified whole-episode MILP has continuous actions and "
                  "full future knowledge; this gap combines forecast-edge, finite-horizon, "
                  "terminal and action-resolution differences.", ""]
        lines += ["Threshold/self adjusted totals: " + _f(threshold["adjusted_reward"]) + " / " +
                  _f(self_policy["adjusted_reward"]) + " AUD. The solar/load interaction "
                  "(`both − solar − load + base`) in adjusted AUD by day is " + ", ".join(
                      f"{day}: " + _f(
                          checkpoint["ablation"][f"{scenario}:{day}"]["oracle_solar_load"]["metrics"]["adjusted_reward"]
                          - checkpoint["ablation"][f"{scenario}:{day}"]["oracle_solar"]["metrics"]["adjusted_reward"]
                          - checkpoint["ablation"][f"{scenario}:{day}"]["oracle_load"]["metrics"]["adjusted_reward"]
                          + checkpoint["ablation"][f"{scenario}:{day}"]["ml_all_persistence"]["metrics"]["adjusted_reward"])
                      for day in DAYS) + ". The price versus joint solar/load interaction "
                  "(`all − price − solar_load + base`) is " + ", ".join(
                      f"{day}: " + _f(
                          checkpoint["ablation"][f"{scenario}:{day}"]["oracle_all"]["metrics"]["adjusted_reward"]
                          - checkpoint["ablation"][f"{scenario}:{day}"]["oracle_price"]["metrics"]["adjusted_reward"]
                          - checkpoint["ablation"][f"{scenario}:{day}"]["oracle_solar_load"]["metrics"]["adjusted_reward"]
                          + checkpoint["ablation"][f"{scenario}:{day}"]["ml_all_persistence"]["metrics"]["adjusted_reward"])
                      for day in DAYS) + ".", "",
                  "The interaction is zero only if solar and load oracle effects add exactly. "
                  "A nonzero value describes this finite sample; it does not isolate a universal "
                  "forecasting effect.", "",
                  "### Internal terminal value, three-day sums", ""]
        terminal_groups = {f"${v:.2f}": [checkpoint["terminal_original"][k][f"{v:.2f}"]
                                           for k in keys] for v in TERMINAL_VALUES}
        lines += [_table(SUMMARY_HEADERS, _summary_rows(terminal_groups, base, threshold, self_policy)), ""]
        lines += ["### Planning horizon, three-day sums", ""]
        horizon_groups = {f"{h}h": [checkpoint["horizon_original"][k][str(h)] for k in keys]
                          for h in HORIZON_HOURS}
        lines += [_table(SUMMARY_HEADERS, _summary_rows(horizon_groups, base, threshold, self_policy)), ""]
        lines += ["Mean decision "
                  "runtime by horizon (ms, three-day mean): " + ", ".join(
                      f"{h}h " + _f(mean(checkpoint["horizon_original"][k][str(h)]["metrics"]["decision_mean_ms"]
                                            for k in keys), 1) for h in HORIZON_HOURS) +
                  ". Three-day summed simulation runtimes (s): " + ", ".join(
                      f"{h}h " + _f(sum(checkpoint["horizon_original"][k][str(h)]["metrics"]["simulation_runtime_s"]
                                           for k in keys), 1) for h in HORIZON_HOURS) + ".", ""]
        for title, field, labels in (("Terminal value", "terminal_original",
                                      [f"{v:.2f}" for v in TERMINAL_VALUES]),
                                     ("Planning horizon", "horizon_original",
                                      [str(h) for h in HORIZON_HOURS])):
            lines += [f"### {title} by day: SOC and physical/economic effects", ""]
            rows = []
            for day in DAYS:
                for label in labels:
                    m = checkpoint[field][f"{scenario}:{day}"][label]["metrics"]
                    rows.append((day, label, *(_f(m[k]) for k in
                                               ("cash_flow", "reward", "adjusted_reward",
                                                "import_kwh", "export_kwh", "wear", "throughput_kwh")),
                                 f"{m['final_soc']:.1%}"))
            lines += [_table(("Day", "Setting", "Cash AUD", "Net AUD", "Adjusted AUD",
                              "Import kWh", "Export kWh", "Wear AUD", "Throughput kWh",
                              "Final SOC"), rows), ""]
    lines += ["## Decision-level diagnosis", "",
              "Forecast errors below use only decision origins whose full 12-hour target fits "
              "within the same day (145 origins per day). Solar/load are latest-completed-value "
              "persistence. Price spread is max minus min across each 144-point trajectory. "
              "The same-state export counterfactual compares holding with an immediate "
              "full-power discharge under actual prices and constraints. Its positive immediate "
              "gain is not proof that discharging was optimal over a 12-hour plan.", ""]
    diagnostic_rows = []
    for key, d in diagnostics.items():
        diagnostic_rows.append((key, _f(d["forecast_price_mae_aud_per_kwh"], 4),
                                _f(d["mean_forecast_price_spread_aud_per_kwh"], 3),
                                _f(d["mean_realised_price_spread_aud_per_kwh"], 3),
                                _f(d["forecast_solar_mae_kw"], 2),
                                _f(d["forecast_load_mae_kw"], 2),
                                _f(d["imports_by_executed_action_kwh"]["holding"], 2),
                                _f(d["physically_displaceable_hold_import_kwh"], 2),
                                d["profitable_same_state_discharge_opportunities"]))
    lines += [_table(("Scenario:day", "Price MAE", "Pred spread", "Real spread",
                      "Solar MAE kW", "Load MAE kW", "Hold imports kWh",
                      "Physically displaceable kWh", "Immediate export opportunities"), diagnostic_rows), ""]
    for key in ("observed:2025-07-04", "observed:2025-09-20", "observed:2025-11-26"):
        d = diagnostics[key]
        lines += [f"### {key}", "",
                  "Executed intervals: " + ", ".join(f"{k} {v}" for k, v in d["action_interval_counts"].items()) +
                  "; imports by action: " + ", ".join(f"{k} {_f(v, 2)} kWh" for k, v in
                                                    d["imports_by_executed_action_kwh"].items()) +
                  f". Additional grid draw from charging was {_f(d['import_due_to_charging_kwh'], 2)} "
                  f"kWh; imports at reserve {_f(d['import_at_reserve_kwh'], 2)} kWh; imports "
                  f"with a clipped discharge request {_f(d['import_when_discharge_clipped_kwh'], 2)} kWh.", ""]
        lines += [f"SOC minimum/maximum/final: {d['min_soc']:.1%}/{d['max_soc']:.1%}/"
                  f"{d['final_soc']:.1%}; solar curtailment {d['curtailed_kwh']:.2f} kWh.", ""]
        lines += ["Peak action hours (Sydney local; five-minute interval counts): " + "; ".join(
            f"{category} " + ", ".join(
                f"{hour:02d}:00 {count}" for hour, count in sorted(
                    ((hour, count) for hour, count in enumerate(counts) if count),
                    key=lambda pair: pair[1], reverse=True)[:3])
            for category, counts in d["hourly_action_interval_counts"].items()) + ".", ""]
        if d["hold_import_examples"]:
            held = d["hold_import_examples"][0]
            lines += [f"At {held['local_time']}, the battery held at {held['soc_before']:.1%} SOC "
                      f"and imported {held['import_kwh']:.3f} kWh; a feasible full-power discharge "
                      f"would have displaced {held['physically_displaceable_import_kwh']:.3f} kWh. "
                      f"At actual prices its immediate net plus $0.20/kWh stored-energy score "
                      f"would change by {_f(held['one_step_score_gain_aud_at_020'])} AUD. "
                      "A negative value explains a hold in a one-step calculation, while "
                      "a positive value still does not rule out future planning opportunities.", ""]
        if d["same_state_terminal_value_switches"]:
            switch = d["same_state_terminal_value_switches"][0]
            actions = switch["executed_action_kw"]
            lines += [f"Holding the *same* observed SOC and frozen price/solar/load forecast at "
                      f"{switch['local_time']}, the controller executes {actions['0.2']:.2f} kW "
                      f"with $0.20 internal value versus {actions['0.05']:.2f} kW with $0.05. "
                      "This isolates a terminal-value effect on the immediate action at that "
                      "decision; whole-episode trajectories also change subsequent SOC.", ""]
        if d["same_state_discharge_examples"]:
            e = d["same_state_discharge_examples"][0]
            lines += [f"At {e['local_time']}, the battery held at {e['soc_before']:.1%} SOC. "
                      f"A same-state full discharge could have added {e['possible_extra_export_kwh']:.3f} "
                      f"kWh of export and {_f(e['immediate_net_gain_aud'])} AUD immediate net. "
                      "This ignores the opportunity cost of energy later in the planning window.", ""]
        e = d["largest_first_step_planning_errors"][0]
        lines += [f"At {e['local_time']}, the selected {e['action_kw']:.2f} kW action had "
                  f"predicted immediate net {_f(e['predicted_immediate_net_aud'])} AUD versus "
                  f"realised {_f(e['realised_immediate_net_aud'])} AUD. Its price forecast was "
                  f"{_f(e['predicted_spot_aud_per_kwh'])} versus realised "
                  f"{_f(e['realised_spot_aud_per_kwh'])} AUD/kWh; forecast solar/load "
                  f"were {e['predicted_solar_kw']:.2f}/{e['predicted_load_kw']:.2f} kW "
                  f"versus realised {e['realised_solar_kw']:.2f}/{e['realised_load_kw']:.2f} kW. "
                  "This is the first-step planning reward, not a 12-hour open-loop outcome.", ""]
        for plan in d["rolling_plan_examples"]:
            lines += [f"At {plan['decision_local']}, the 12-hour plan predicted net "
                      f"{_f(plan['predicted_12h_net_aud'])} AUD and internally adjusted "
                      f"{_f(plan['predicted_12h_terminal_adjusted_aud'])} AUD. "
                      "The next 12 hours of realised **receding** execution earned net "
                      f"{_f(plan['realised_receding_12h_net_aud'])} AUD and similarly adjusted "
                      f"{_f(plan['realised_receding_12h_terminal_adjusted_aud'])} AUD. "
                      "The difference mixes forecast errors with five-minute replanning; "
                      "it is not a controlled open-loop forecast-error estimate.", ""]
        if key == "observed:2025-11-26":
            rows = [(e["local_time"], _f(e["realised_spot_aud_per_kwh"], 2),
                     _f(e["predicted_spot_aud_per_kwh"], 2),
                     _f(e["predicted_solar_kw"], 2), _f(e["realised_solar_kw"], 2),
                     _f(e["predicted_load_kw"], 2), _f(e["realised_load_kw"], 2),
                     _f(e["action_kw"], 2), _f(e["export_kw"], 2),
                     _f(e["extra_export_kw_if_full_discharge"], 2),
                     f"{e['soc_before']:.1%}") for e in d["spike_interval_examples"]]
            lines += ["The four original >$1.10/kWh intervals show both information and "
                      "physical limits. Extra export means the additional output available "
                      "from a same-state full discharge, after the 5 kW export cap:", "",
                      _table(("Local start", "Actual spot", "Predicted +0 spot",
                              "Pred solar kW", "Actual solar kW", "Pred load kW",
                              "Actual load kW", "Action kW", "Export kW",
                              "Extra export kW", "SOC before"), rows), ""]
    lines += ["## Contiguous 48-hour development windows", "",
              "The five windows and selection rule were fixed before their controller results. "
              "Three January–June windows select terminal-only and horizon-only alternatives "
              "independently. Two already-reused July–November windows report frozen settings "
              "without reselection. The original January 13–19 development week is excluded. "
              "Every 48-hour episode starts at 50% SOC once, with no midnight reset.", ""]
    for dimension, values, key in (("Terminal-only, 12h", TERMINAL_VALUES, "tuning_terminal"),
                                   ("Horizon-only, $0.20", HORIZON_HOURS, "tuning_horizon")):
        lines += [f"### {dimension} tuning", ""]
        rows = []
        for value in values:
            entries = [checkpoint[key][w][str(value)] for w in TUNE_WINDOWS]
            m = _sum(entries)
            rows.append((value, *(_f(m[k]) for k in ("cash_flow", "reward", "adjusted_reward",
                                                    "import_kwh", "export_kwh", "wear", "throughput_kwh"))))
        lines += [_table(("Setting", "Cash AUD", "Net AUD", "Adjusted AUD", "Import kWh",
                          "Export kWh", "Wear AUD", "Throughput kWh"), rows), ""]
    lines += ["Frozen tuning choice: terminal-only " + str(checkpoint["frozen_selection"]["terminal_only"]["selected"])
              + " AUD/kWh and horizon-only " + str(checkpoint["frozen_selection"]["horizon_only"]["selected"])
              + " hours. These are separate configurations; no combined setting was tested.", "",
              "### Reused July–November evaluation", ""]
    evaluation_rows = []
    for window in EVALUATE_WINDOWS:
        for name, entry in checkpoint["evaluation"][window].items():
            m = entry["metrics"]
            evaluation_rows.append((window, name,
                                    *(_f(m[k]) for k in ("cash_flow", "reward", "adjusted_reward",
                                                          "import_kwh", "export_kwh", "wear", "throughput_kwh")),
                                    f"{m['final_soc']:.1%}"))
    lines += [_table(("Window", "Policy", "Cash AUD", "Net AUD", "Adjusted AUD", "Import kWh",
                      "Export kWh", "Wear AUD", "Throughput kWh", "Final SOC"), evaluation_rows), ""]
    observed_base = _sum([checkpoint["ablation"][f"observed:{d}"]["ml_all_persistence"]
                          for d in DAYS])
    capped_base = _sum([checkpoint["ablation"][f"capped:{d}"]["ml_all_persistence"]
                        for d in DAYS])
    observed_all = _sum([checkpoint["ablation"][f"observed:{d}"]["oracle_all"] for d in DAYS])
    capped_all = _sum([checkpoint["ablation"][f"capped:{d}"]["oracle_all"] for d in DAYS])
    observed_threshold = _sum([original["results"]["observed"][d]["policies"]["decision_threshold"]
                               for d in DAYS])
    capped_threshold = _sum([original["results"]["capped"][d]["policies"]["decision_threshold"]
                             for d in DAYS])
    tune_original = checkpoint["frozen_selection"]["terminal_only"]["sum_adjusted_aud"]["0.2"]
    selected_terminal = checkpoint["frozen_selection"]["terminal_only"]["selected"]
    selected_horizon = checkpoint["frozen_selection"]["horizon_only"]["selected"]
    tune_selected = checkpoint["frozen_selection"]["terminal_only"]["sum_adjusted_aud"][
        str(selected_terminal)]
    evaluated = {name: sum(checkpoint["evaluation"][w][name]["metrics"]["adjusted_reward"]
                           for w in EVALUATE_WINDOWS)
                 for name in ("decision_threshold", "original_12h_020", "selected_terminal_only")}
    lines += ["## Findings and next research priority", "",
              "**Measured forecast and controller effects.** On the three independently reset "
              f"observed days, the fixed hybrid MPC earned {_f(observed_base['adjusted_reward'])} "
              f"AUD adjusted versus threshold {_f(observed_threshold['adjusted_reward'])}. "
              f"All-oracle input lifted MPC to {_f(observed_all['adjusted_reward'])}; under the "
              f"cap the corresponding figures were {_f(capped_base['adjusted_reward'])}, "
              f"{_f(capped_threshold['adjusted_reward'])}, and "
              f"{_f(capped_all['adjusted_reward'])} AUD. These sums are dominated by the "
              "26 November price event and must not be treated as an average earning rate.", "",
              "On 20 September the hybrid imported "
              f"{_f(diagnostics['observed:2025-09-20']['imports_by_executed_action_kwh']['holding'], 2)} "
              "kWh while holding above reserve. At the same 18:45 battery state and forecast, "
              "lowering internal value from $0.20 to $0.05 changes the chosen action from hold "
              "to discharge. The full-day $0.05 setting raises adjusted reward from "
              f"{_f(checkpoint['terminal_original']['observed:2025-09-20']['0.20']['metrics']['adjusted_reward'])} "
              "to "
              f"{_f(checkpoint['terminal_original']['observed:2025-09-20']['0.05']['metrics']['adjusted_reward'])} "
              "AUD. Perfect solar alone also improves this day; perfect price alone helps less. "
              "The mean forecast/realised price spreads here are close, so generalized spread "
              "underestimation does not explain this day by itself. The same-state switch "
              "demonstrates a terminal effect at one decision, while the whole-day effect "
              "also includes changed future SOC and replanning.", "",
              "On 26 November, the +0 price forecast misses the first $20.30/kWh interval, "
              "but existing solar already fills the 5 kW export limit then. At 12:00 the price "
              "forecast has caught up, while persisted solar is about 1 kW too high; the "
              "controller holds despite about 0.48 kW feasible extra export. The "
              "same-state immediate net opportunity is about $0.82. This links one missed "
              "sale to solar persistence plus the export constraint; it does not prove that "
              "every missed sale has the same cause. The November predicted 12-hour price "
              f"spread averages {_f(diagnostics['observed:2025-11-26']['mean_forecast_price_spread_aud_per_kwh'])} "
              "versus realised "
              f"{_f(diagnostics['observed:2025-11-26']['mean_realised_price_spread_aud_per_kwh'])} "
              "AUD/kWh, so the extreme event is not represented in most earlier trajectories.", "",
              f"**Robustness.** The prespecified tuning selection is ${selected_terminal:.2f} "
              f"internal and {selected_horizon} hours. "
              f"Its three-window adjusted total improves from {_f(tune_original)} to "
              f"{_f(tune_selected)} AUD. On the two reused July–November windows, the selected "
              f"terminal-only setting earns {_f(evaluated['selected_terminal_only'])} versus "
              f"{_f(evaluated['original_12h_020'])} for the original MPC and "
              f"{_f(evaluated['decision_threshold'])} for threshold. It improves the "
              "negative-price window but worsens the ordinary window. The result does not "
              f"justify calling ${selected_terminal:.2f} a final controller setting. "
              "Twelve hours also wins "
              "the tuning horizon comparison; shorter horizons reduce runtime but do not "
              "improve adjusted reward here.", "",
              "**Recommendation.** Prioritise MPC objective and terminal-energy valuation "
              "work before another price-model architecture. The large behavioral "
              "changes from terminal value, held imports and the mixed development-window "
              "outcomes warrant a separately reviewed, economically grounded controller "
              "milestone. Solar generation forecasting is the next predictive-data priority: "
              "its oracle ablation helps the negative-price day and the concrete 12:00 "
              "export-headroom miss. A household-demand forecast helps July but is mixed "
              "across regimes. Better spike price forecasts could help some events, yet "
              "ordinary-market value should not depend on them. Confirm the actual retailer "
              "tariff, battery wear and export terms before interpreting these simulated AUD "
              "as household savings. No reactive override is introduced here.", "",
              "**Limits.** Five selected 48-hour windows and three earlier days are development "
              "diagnostics, not an independent test. July–November has been reused; no "
              "December 2025–February 2026 data was read. Solar is a weather-based proxy, "
              "household demand is modeled, prices are historical and may be revised or "
              "published late, and the spot-linked retail tariff and battery wear are "
              "illustrative. Oracle benefits are upper diagnostic contrasts within episode "
              "coverage. Their interactions, forecast errors, finite horizon, candidate "
              "actions and 0.25 kWh state bins cannot be uniquely separated from these runs. "
              "The 12-hour baseline timing was reused from the earlier run, so wall-time "
              "comparisons across horizons include different machine loads. The oracle "
              "episode-edge padding error was corrected before the final ablation report; "
              "affected cases were rerun.", ""]
    lines += ["## Figures and reproducibility", "",
              "[Observed SOC, actions and cumulative net](../plots/mpc_bottleneck_v1/traces_observed.png); "
              "[capped traces](../plots/mpc_bottleneck_v1/traces_capped.png); "
              "[observed input ablation](../plots/mpc_bottleneck_v1/ablation_observed.png); "
              "[capped input ablation](../plots/mpc_bottleneck_v1/ablation_capped.png); "
              "[observed sensitivity](../plots/mpc_bottleneck_v1/sensitivity_observed.png); "
              "[capped sensitivity](../plots/mpc_bottleneck_v1/sensitivity_capped.png); "
              "[reused development windows](../plots/mpc_bottleneck_v1/reused_development_windows.png). "
              "Decision-input figures for the three original days are also in that plot directory.", "",
              "Run `.venv\\Scripts\\python.exe -m solaralpha.mpc_bottleneck --stage all` then "
              "`.venv\\Scripts\\python.exe -m solaralpha.mpc_bottleneck_report`. "
              "The checkpoint records original-result, saved-prediction, episode, response, "
              "selection and configuration SHA-256 fingerprints and resumes verified runs. "
              "`data/derived/mpc_bottleneck_v1/results.json` contains all per-policy metrics "
              "and five-minute traces; `diagnostics.json` records the retrospective error and "
              "counterfactual calculations. Model outputs were loaded from frozen archives or "
              "re-inferred with the same frozen model for capped feature histories. "
              "No price model was retrained.", ""]
    return "\n".join(lines)


def main():
    checkpoint = json.loads(RESULT.read_text(encoding="utf-8"))
    for scenario in ("observed", "capped"):
        for day in DAYS:
            key = f"{scenario}:{day}"
            for field, count in (("ablation", 6), ("terminal_original", 5), ("horizon_original", 4)):
                if len(checkpoint[field].get(key, {})) != count:
                    raise ValueError(f"Incomplete {field} at {key}")
    if len(checkpoint["evaluation"]) != 2 or not checkpoint["frozen_selection"]:
        raise ValueError("Incomplete development robustness study")
    config, _, episodes, responses, original, metadata = _prepare()
    if metadata != checkpoint["metadata"]:
        raise ValueError("Report inputs differ from financial checkpoint")
    def validate_entry(entry, length):
        m = entry["metrics"]
        if len(entry["trace"]) != length:
            raise ValueError("Incomplete saved battery trace")
        if (abs(m["cash_flow"] - m["export_revenue"] + m["import_cost"]) > 1e-7 or
                abs(m["reward"] - m["cash_flow"] + m["wear"]) > 1e-7 or
                abs(m["adjusted_reward"] - m["reward"] -
                    (m["final_soc"] - config.initial_soc) * config.capacity_kwh *
                    config.eta_discharge * .20) > 1e-7):
            raise ValueError("Saved financial or fixed evaluation identity failed")
        if m["min_soc"] < config.reserve - 1e-8 or m["max_soc"] > 1 + 1e-8:
            raise ValueError("Saved battery constraint failed")
    for scenario in ("observed", "capped"):
        for day in DAYS:
            key = f"{scenario}:{day}"
            for field in ("ablation", "terminal_original", "horizon_original"):
                for entry in checkpoint[field][key].values():
                    validate_entry(entry, 288)
    for window in (*TUNE_WINDOWS, *EVALUATE_WINDOWS):
        groups = (("tuning_terminal", "tuning_horizon") if window in TUNE_WINDOWS
                  else ("evaluation",))
        for group in groups:
            for entry in checkpoint[group][window].values():
                validate_entry(entry, 576)
    diagnostics = diagnose_saved_days(config, episodes, responses, original)
    _write_json_atomic(DIAGNOSTICS, diagnostics)
    _plot(checkpoint, original, episodes, responses)
    REPORT.write_text(render(checkpoint, diagnostics, original), encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
