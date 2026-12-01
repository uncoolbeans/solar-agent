"""Render the matched financial checkpoint as a reproducible Markdown report."""

import json
from pathlib import Path

from solaralpha.forecast_mpc_experiment import OUTPUT, PRICE_POLICIES
from solaralpha.historical_pipeline import ROOT


REPORT = ROOT / "data/FORECAST_MPC_RESULTS.md"


def _money(value):
    return f"{value:+.3f}"


def render(results_path=OUTPUT, report_path=REPORT):
    payload = json.loads(Path(results_path).read_text(encoding="utf-8"))
    design = payload["design"]
    if any(len(payload["results"].get(scenario, {})) != len(design["days"])
           for scenario in design["scenarios"]):
        raise ValueError("Financial experiment is incomplete")
    lines = [
        "# First forecast-driven MPC financial comparison", "",
        "This is **reused development evaluation**, not an independent test. The three Sydney-local days were fixed from market regimes before the financial runs; January 13–19 was excluded. No December 2025–February 2026 held-out data was read. The equipment, household demand and spot-linked retailer tariff are illustrative.", "",
        "## Fixed design and interpretation", "",
        f"Every policy starts each day at {50:.0f}% SOC with the preceding completed interval available. MPC plans {design['horizon_steps']} five-minute intervals (12 hours), retains the original four requests and {design['energy_bin_kwh']:.2f} kWh state bins, and uses the same ${design['internal_terminal_value_aud_per_kwh']:.2f}/kWh internal terminal value. Financial evaluation adds only the existing final-minus-initial energy adjustment at ${design['evaluation_terminal_value_aud_per_kwh']:.2f}/kWh. Solar and load persist from the latest completed interval for every MPC. Predicted wholesale prices are converted with `buy = spot + 0.17` and `sell = spot - 0.01` AUD/kWh; settlement separately uses realised spot and the same mapping.", "",
        "The frozen price choices are persistence, 144 direct XGBoost outputs, fixed +0/+5 persistence hybrid, tuning-selected +0/+5/+10 persistence hybrid, and the 144-output TCN. The three rule baselines see only completed readings or the current clock. The perfect-foresight MILP is an offline, future-informed upper reference where its solver certifies and simulator replay agrees.", "",
        "At each decision the MPC maximises `sum(sell_k * export_kWh_k - buy_k * import_kWh_k - 0.05 * discharge_kWh_k) + 0.95 * 0.20 * ending_battery_kWh` over its 144 predicted intervals. Its physical update is `E_next = E + 0.95 * charge_kW * 5/60 - discharge_kW * (5/60) / 0.95`, with the existing reserve, capacity, power and export constraints. It searches the same four candidate requests, merges states in 0.25 kWh bins, executes only the first requested action, then replans from the measured next SOC. The evaluator separately adds `0.95 * 0.20 * (E_final - E_initial)` once at the end of the daily episode; it does not use predicted prices for settlement.", "",
        "**Net operating profit** is export revenue minus grid-import expenditure minus modeled discharge wear. Positive net profit means net cash inflow under the illustrative tariff; it is not an estimated household bill saving. The `vs self` and `vs threshold` columns are incremental *terminal-adjusted* dollars relative to those matched policies. Equivalent cycles equal AC charge-plus-discharge throughput divided by twice the 30 kWh usable battery capacity. Solar self-consumption uses a one-bus attribution convention: `min(solar, max(0, load + executed battery power))` per interval; physical provenance of exported electricity is not observable in this simulator.", "",
        "## Smoke test and computational cost", "",
        f"The first {payload['smoke']['decisions']} decisions passed full feature-to-model-to-MPC-to-settlement replay with {payload['smoke']['fallbacks']} forecast fallbacks. XGBoost/TCN inference took {payload['smoke']['inference_runtime_s']:.2f} s and the twelve MPC decisions took {payload['smoke']['simulation_runtime_s']:.2f} s. Total script wall time including loading and feature verification was {payload.get('total_runtime_s', 0):.1f} s. These are measured on this machine and include offline data preparation where noted.", "",
    ]
    lines += ["## Three-day sums with independent daily battery resets", "",
              "These sums describe the selected development episodes, not a three-day chronological operating schedule. Each day starts at 50% SOC.", "",
              "| Policy | Observed net AUD | Observed adjusted AUD | Capped net AUD | Capped adjusted AUD | Capped vs threshold adjusted AUD |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    order = ("decision_self", "decision_threshold", "evening_schedule", *PRICE_POLICIES,
             "perfect_foresight")
    def total(scenario, name, key):
        return sum(payload["results"][scenario][day]["policies"][name]["metrics"][key]
                   for day in design["days"])
    capped_threshold = total("capped", "decision_threshold", "adjusted_reward")
    for name in order:
        lines.append(f"| {name} | {_money(total('observed', name, 'reward'))} | "
                     f"{_money(total('observed', name, 'adjusted_reward'))} | "
                     f"{_money(total('capped', name, 'reward'))} | "
                     f"{_money(total('capped', name, 'adjusted_reward'))} | "
                     f"{_money(total('capped', name, 'adjusted_reward') - capped_threshold)} |")
    lines.append("")
    for scenario in design["scenarios"]:
        lines += [f"## {scenario.capitalize()} wholesale scenario", ""]
        for day in design["days"]:
            entry = payload["results"][scenario][day]
            market = entry["market"]
            lines += [f"### {day}", "",
                      f"Original wholesale: {market['original_wholesale_negative_intervals']} negative and {market['original_wholesale_above_cap_intervals']} >$1.10/kWh intervals; daily maximum ${market['original_wholesale_max_aud_per_kwh']:.3f}/kWh. Forecast inference took {entry['inference_runtime_s']:.2f} s for 288 decisions.", "",
                      "| Policy | Export AUD | Import AUD | Wear AUD | Net AUD | Adjusted AUD | vs self AUD | vs threshold AUD | Import kWh | Export kWh | Throughput kWh | Cycles | Curtail kWh | Solar onsite kWh | SOC min/max/final | Runtime s |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
            for name, policy in entry["policies"].items():
                m = policy["metrics"]
                lines.append(f"| {name} | {m['export_revenue']:.3f} | {m['import_cost']:.3f} | {m['wear']:.3f} | {_money(m['reward'])} | {_money(m['adjusted_reward'])} | {_money(m['incremental_vs_self_aud'])} | {_money(m['incremental_vs_threshold_aud'])} | {m['import_kwh']:.2f} | {m['export_kwh']:.2f} | {m['throughput_kwh']:.2f} | {m['equivalent_full_cycles']:.3f} | {m['curtailed_kwh']:.2f} | {m['solar_self_consumed_kwh']:.2f} | {100*m['min_soc']:.1f}/{100*m['max_soc']:.1f}/{100*m['final_soc']:.1f}% | {m['simulation_runtime_s']:.2f} |")
            lines += ["", "| Price input | First-interval MAE AUD/kWh | 144-point trajectory MAE AUD/kWh | Forecasts |", "| --- | ---: | ---: | ---: |"]
            for name in PRICE_POLICIES:
                a = entry["forecast_accuracy"][name]
                lines.append(f"| {name} | {a['first_interval_mae_aud_per_kwh']:.5f} | {a['trajectory_mae_aud_per_kwh']:.5f} | {a['forecast_count']} |")
            profit_winner = max(PRICE_POLICIES, key=lambda n: entry["policies"][n]["metrics"]["adjusted_reward"])
            mae_winner = min(PRICE_POLICIES, key=lambda n: entry["forecast_accuracy"][n]["trajectory_mae_aud_per_kwh"])
            lines += ["", f"Lowest 144-point trajectory MAE: **{mae_winner}**. Highest adjusted profit among the five MPC price inputs: **{profit_winner}**. These rankings are descriptive on the selected development day.", "",
                      "| Policy | Ordinary-interval net AUD | Original >$1.10 interval net AUD | Forecast fallbacks |", "| --- | ---: | ---: | ---: |"]
            for name, policy in entry["policies"].items():
                m = policy["metrics"]
                lines.append(f"| {name} | {_money(m['ordinary_interval_net_profit_aud'])} | {_money(m['extreme_interval_net_profit_aud'])} | {policy['fallbacks']} |")
            optimum = entry["policies"].get("perfect_foresight")
            if optimum:
                solver = optimum["solver"]
                lines += ["", f"Perfect-foresight HiGHS status: `{solver['status']}`; relative gap {solver['relative_gap']:.3g}; objective bound ${solver['objective_bound_aud']:.4f}; replay agrees: {solver['replay_agrees']}; proven optimum: {solver['proven_optimal']}; total solve/replay runtime {solver['runtime_s']:.2f} s."]
            lines.append("")
    lines += ["## Capped-price interpretation", "",
              "The capped experiment is a **counterfactual replay**: all earlier price observations used by feature engineering are capped at $1.10/kWh, the frozen models infer again, policies replan, and actual settlement tariffs are recalculated. It is not merely settlement-only repricing. Solar, modeled demand and battery physics stay fixed. No model was retrained on the capped market. Forecast outputs were not clipped to the hypothetical cap; a frozen model could still anticipate an impossible price. The cap is an illustrative stress test, not a realistic retailer contract.", "",
              "| Day | Policy | Observed adjusted AUD | Capped adjusted AUD | Change AUD |", "| --- | --- | ---: | ---: | ---: |"]
    for day in design["days"]:
        for name in ("decision_self", "decision_threshold", *PRICE_POLICIES):
            observed = payload["results"]["observed"][day]["policies"][name]["metrics"]["adjusted_reward"]
            capped = payload["results"]["capped"][day]["policies"][name]["metrics"]["adjusted_reward"]
            lines.append(f"| {day} | {name} | {_money(observed)} | {_money(capped)} | {_money(capped-observed)} |")
    lines += ["", "## Limitations", "",
              "These three days were selected from known development-period market regimes and are too few for a reliable expected-return claim. July–November forecasting results have already been inspected. Their historical AEMO records may be revised, and the assumed immediate availability of the previous completed five-minute price remains optimistic. Solar is an irradiance-derived proxy and demand is modeled, not the user's meter data. The household tariff, wear cost, reserve, capacity and terminal value are illustrative. The finite 12-hour planner continues beyond each one-day evaluation boundary, whereas the daily terminal adjustment occurs at midnight. Perfect foresight has future data and continuous actions, so it is an offline reference rather than a deployable policy. No reactive spike mechanism, hardware control, retraining or held-out test evaluation occurred.", "",
              "Full machine-readable results and traces: `data/derived/forecast_mpc_v1/results.json`. Six Matplotlib comparison plots: `plots/forecasting/forecast_mpc_v1/`.", ""]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(render())
