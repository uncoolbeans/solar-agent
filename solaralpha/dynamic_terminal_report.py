"""Render the completed development-only dynamic terminal-value comparison."""

import json
import os
from datetime import timezone
from pathlib import Path
from statistics import mean, median

_cache = Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.dynamic_terminal_experiment import (
    MAIN_POLICIES, RESULT, DecisionForecasts, _prepare,
)
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_bottleneck import DAYS, EVALUATE_WINDOWS, TUNE_WINDOWS


REPORT = ROOT / "data/DYNAMIC_TERMINAL_RESULTS.md"
PLOTS = ROOT / "plots/dynamic_terminal_v1"
CURVES = RESULT.parent / "continuation_curves.json"
POLICIES = (*MAIN_POLICIES, "tail_secant", "decision_threshold", "decision_self")
MONEY = ("cash_flow", "reward", "adjusted_reward")
PHYSICAL = ("import_kwh", "export_kwh", "curtailed_kwh", "wear", "throughput_kwh",
            "import_holding_above_reserve_kwh", "physically_displaceable_hold_import_kwh")


def fmt(x, digits=3):
    return f"{x:.{digits}f}"


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers)
            + " |\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows) + "\n")


def total(entries, key):
    return sum(entry["metrics"][key] for entry in entries)


def _validate(checkpoint, config, episodes):
    if not checkpoint["frozen_selection"] or len(checkpoint["same_state"]) != 6:
        raise ValueError("Dynamic-terminal experiment is incomplete")
    for group, keys in (("original", [f"{s}:{d}" for s in ("observed", "capped") for d in DAYS]),
                        ("tuning", TUNE_WINDOWS), ("evaluation", EVALUATE_WINDOWS)):
        for key in keys:
            cases = checkpoint[group][key]
            if set(cases) != set(POLICIES):
                raise ValueError(f"Missing policy in {group}:{key}")
            scenario, day = key.split(":") if group == "original" else ("observed", key)
            length = len(episodes[(scenario, day)][1])
            for entry in cases.values():
                m = entry["metrics"]
                if len(entry["trace"]) != length:
                    raise ValueError("Saved trace length changed")
                if (abs(m["cash_flow"] - m["export_revenue"] + m["import_cost"]) > 1e-7 or
                        abs(m["reward"] - m["cash_flow"] + m["wear"]) > 1e-7 or
                        abs(m["adjusted_reward"] - m["reward"] -
                            (m["final_soc"] - config.initial_soc) * config.capacity_kwh *
                            config.eta_discharge * .20) > 1e-7):
                    raise ValueError("Cash, net or fixed evaluator identity changed")
                if m["min_soc"] < config.reserve - 1e-8 or m["max_soc"] > 1 + 1e-8:
                    raise ValueError("Physical SOC bound changed")
                if m["physically_displaceable_hold_import_kwh"] > m["import_holding_above_reserve_kwh"] + 1e-8:
                    raise ValueError("Displaceable imports exceed held imports")


def _curves(checkpoint, config, episodes, responses, histories):
    selected = {"2025-09-20": ("00:00", "12:00", "18:45"),
                "2025-11-26": ("00:00", "12:00", "19:00")}
    result = {}
    for day, clocks in selected.items():
        previous, episode, _ = episodes[("observed", day)]
        trace = checkpoint["original"][f"observed:{day}"]["fixed_020"]["trace"]
        forecasts = DecisionForecasts(config, responses[("observed", day)],
                                      histories[("observed", day)])
        result[day] = {}
        for clock in clocks:
            i = next(i for i, obs in enumerate(episode)
                     if obs.time.strftime("%H:%M") == clock)
            obs = episode[i]
            soc = config.initial_soc if i == 0 else trace[i-1]["soc"]
            view = decision_view(obs.time, soc, previous if i == 0 else episode[i-1], config)
            tail, value, secant = forecasts.tail(view)
            result[day][clock] = {
                "decision_local": obs.time.isoformat(), "soc_before": soc,
                "grid_kwh": value.grid_kwh, "values_aud": value.values_aud,
                "marginal_aud_per_deliverable_kwh":
                    value.marginal_per_deliverable_kwh(config.eta_discharge),
                "secant_aud_per_deliverable_kwh": secant.marginal_aud_per_deliverable_kwh,
                "tail_start_utc": tail[0].time.astimezone(timezone.utc).isoformat(),
                "tail_end_utc": tail[-1].time.astimezone(timezone.utc).isoformat()}
    return result


def _plot(checkpoint, curves):
    PLOTS.mkdir(parents=True, exist_ok=True)
    for day in ("2025-09-20", "2025-11-26"):
        cases = checkpoint["original"][f"observed:{day}"]
        fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
        x = np.arange(len(cases["fixed_020"]["trace"])) / 12
        for name in ("fixed_020", "fixed_015", "dynamic_linear", "continuation",
                     "decision_threshold"):
            trace = cases[name]["trace"]
            axes[0].plot(x, [p["soc"]*100 for p in trace], label=name)
            axes[1].plot(x, [p["action_kw"] for p in trace], label=name, alpha=.8)
            held = [p["import_kw"] if abs(p["action_kw"]) < 1e-9 and
                    (cases[name]["trace"][i-1]["soc"] if i else .5) > .2 + 1e-8 else 0
                    for i, p in enumerate(trace)]
            axes[2].plot(x, np.cumsum(held)/12, label=name)
            axes[3].plot(x, [p["cumulative_net_aud"] for p in trace], label=name)
        for ax, label in zip(axes, ("SOC (%)", "Battery action kW",
                                    "Cumulative held imports kWh", "Cumulative net AUD")):
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[0].legend(ncol=3)
        axes[-1].set_xlabel("Hours from Sydney midnight")
        fig.suptitle(f"{day}: observed-price policy traces")
        fig.tight_layout()
        fig.savefig(PLOTS / f"policy_traces_{day}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 4))
        linear = cases["dynamic_linear"]["valuation_trace"]
        continuation = cases["continuation"]["valuation_trace"]
        secant = cases["tail_secant"]["valuation_trace"]
        ax.plot(x, [v["marginal_aud_per_deliverable_kwh"] for v in linear],
                label="final-hour export heuristic")
        ax.plot(x, [v["marginal_aud_per_deliverable_kwh"] for v in continuation],
                label="continuation local marginal", alpha=.8)
        ax.plot(x, [v["marginal_aud_per_deliverable_kwh"] for v in secant],
                label="tail-derived linear secant", alpha=.8)
        ax.axhline(.15, linestyle="--", color="grey", label="fixed $0.15")
        ax.axhline(.20, linestyle=":", color="black", label="fixed $0.20")
        ax.set(xlabel="Hours from Sydney midnight", ylabel="AUD per deliverable kWh",
               title=f"{day}: terminal marginal values at each decision")
        ax.legend(ncol=2)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(PLOTS / f"valuation_timeline_{day}.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
        for clock, entry in curves[day].items():
            soc = np.asarray(entry["grid_kwh"]) / 30 * 100
            axes[0].plot(soc, entry["values_aud"], label=clock)
            axes[1].step(soc[:-1], entry["marginal_aud_per_deliverable_kwh"],
                         label=clock, where="post")
        axes[0].set_ylabel("V(E) relative to reserve (AUD)")
        axes[1].set_ylabel("Adjacent-bin marginal (AUD/AC kWh)")
        axes[1].set_xlabel("Terminal SOC (%)")
        for ax in axes:
            ax.legend()
            ax.grid(alpha=.2)
        fig.suptitle(f"{day}: six-hour continuation functions")
        fig.tight_layout()
        fig.savefig(PLOTS / f"continuation_curves_{day}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    windows = [*TUNE_WINDOWS, *EVALUATE_WINDOWS]
    for name in (*MAIN_POLICIES, "tail_secant"):
        gains = [checkpoint["tuning" if w in TUNE_WINDOWS else "evaluation"][w][name]
                 ["metrics"]["adjusted_reward"] -
                 checkpoint["tuning" if w in TUNE_WINDOWS else "evaluation"][w]
                 ["decision_threshold"]["metrics"]["adjusted_reward"] for w in windows]
        axes[0].plot(windows, gains, marker="o", label=name)
        imports = [checkpoint["tuning" if w in TUNE_WINDOWS else "evaluation"][w][name]
                   ["metrics"]["import_holding_above_reserve_kwh"] for w in windows]
        axes[1].plot(windows, imports, marker="o", label=name)
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set_ylabel("Adjusted gain vs threshold (AUD)")
    axes[1].set_ylabel("Held imports above reserve (kWh)")
    axes[1].set_xlabel("48-hour development window start; first three tune, last two reused evaluation")
    axes[0].legend(ncol=3)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "development_windows.png", dpi=150)
    plt.close(fig)


def _metric_row(name, entry, threshold, self_policy):
    m = entry["metrics"]
    return (name, *[fmt(m[k]) for k in MONEY],
            fmt(m["reward"] - threshold["metrics"]["reward"]),
            fmt(m["adjusted_reward"] - threshold["metrics"]["adjusted_reward"]),
            fmt(m["reward"] - self_policy["metrics"]["reward"]),
            fmt(m["adjusted_reward"] - self_policy["metrics"]["adjusted_reward"]),
            *[fmt(m[k]) for k in PHYSICAL],
            f"{m['min_soc']:.1%}/{m['max_soc']:.1%}/{m['final_soc']:.1%}",
            fmt(m["decision_mean_ms"], 1), fmt(m["simulation_runtime_s"], 1))


HEADERS = ("Policy", "Cash AUD", "Net AUD", "Adjusted AUD", "Δ net vs threshold",
           "Δ adjusted vs threshold", "Δ net vs self", "Δ adjusted vs self",
           "Import kWh", "Export kWh", "Curtail kWh", "Wear AUD", "Throughput kWh",
           "Hold above reserve kWh", "Physically displaceable kWh", "SOC min/max/final",
           "Mean decision ms", "Episode runtime s")


def render(checkpoint, curves):
    lines = ["# Economically grounded MPC terminal valuation: development results", "",
             "This is an **offline development diagnostic**, not an independently validated controller. "
             "The frozen 144-point hybrid price forecasts, main-horizon solar/load persistence, "
             "battery physics, candidate actions, 0.25 kWh forward bins, tariff and wear are unchanged. "
             "December 2025–February 2026 held-out data and hardware were not accessed. "
             "[Prespecified methods and windows](DYNAMIC_TERMINAL_SPEC.md).", "",
             "## Mathematics and information boundary", "",
             "One five-minute reward is `sell × exports − buy × imports − $0.05 × discharged AC kWh`. "
             "MPC maximises the sum of **predicted** rewards for 144 intervals plus `T(E_144)`. "
             "This terminal term approximates continuation opportunities after the plan; it "
             "is not a second copy of interval profit. For a fixed linear value, "
             "`T(E)=0.95 × λ × E`. The dynamic heuristic sets λ to the nonnegative median "
             "of forecast sell prices in the existing plan's final hour minus wear. That hour "
             "is still inside the main horizon. It assumes constant marginal sale value and "
             "ignores household import avoidance.", "",
             "The continuation method forecasts a further six hours from *completed* "
             "same-UTC-interval observations one day earlier. It solves backward "
             "`J_k(E)=max_a [r_k(E,a)+J_(k+1)(E_next)]` with simulator economics and a "
             "fixed $0.15/kWh far-end boundary. `V(E)=J_0(E)−J_0(E_min)` becomes the "
             "main MPC's state-dependent terminal function. This is Bellman's principle: "
             "a best plan from the terminal state supplies the value of that state. "
             "The marginal economic value of stored energy is the change in V for an "
             "additional deliverable AC kWh, estimated by adjacent 0.25 kWh bins. "
             "A same-information linear secant removes the shape of V; a direct 18-hour "
             "plan tests approximate equivalence at representative decisions. Neither "
             "seasonal observations nor the far-end boundary are future truth. "
             "The evaluator always uses realised net reward plus "
             "`0.95 × $0.20 × (final kWh − initial kWh)` once per episode.", ""]
    for scenario in ("observed", "capped"):
        lines += [f"## Original three days: {scenario} prices", ""]
        if scenario == "capped":
            lines += ["The $1.10/kWh counterfactual also caps earlier price features and "
                      "previous-day tail prices; it still permits high-price opportunities.", ""]
        entries_by_name = {name: [checkpoint["original"][f"{scenario}:{day}"][name]
                                  for day in DAYS] for name in POLICIES}
        rows = []
        threshold = entries_by_name["decision_threshold"]
        self_policy = entries_by_name["decision_self"]
        for name, entries in entries_by_name.items():
            rows.append((name, *[fmt(total(entries, k)) for k in (*MONEY, *PHYSICAL)],
                         fmt(total(entries, "adjusted_reward") - total(threshold, "adjusted_reward")),
                         fmt(total(entries, "adjusted_reward") - total(self_policy, "adjusted_reward"))))
        lines += ["Three-day sums have separate 50% SOC resets and are dominated by the "
                  "November price event:", "",
                  table(("Policy", "Cash AUD", "Net AUD", "Adjusted AUD", "Import kWh",
                         "Export kWh", "Curtail kWh", "Wear AUD", "Throughput kWh",
                         "Hold above reserve kWh", "Physically displaceable kWh",
                         "Δ adjusted vs threshold", "Δ adjusted vs self"), rows), ""]
        for day in DAYS:
            cases = checkpoint["original"][f"{scenario}:{day}"]
            lines += [f"### {day}", "",
                      table(HEADERS, [_metric_row(name, cases[name],
                                                  cases["decision_threshold"],
                                                  cases["decision_self"]) for name in POLICIES]), ""]
            valuation_rows = []
            for name in ("dynamic_linear", "continuation", "tail_secant"):
                values = [r["marginal_aud_per_deliverable_kwh"]
                          for r in cases[name]["valuation_trace"]]
                valuation_rows.append((name, fmt(min(values)), fmt(median(values)),
                                       fmt(max(values)),
                                       f"{sum(abs(v) < 1e-10 for v in values)/len(values):.1%}",
                                       f"{sum(v < -1e-10 for v in values)/len(values):.1%}"))
            lines += ["Terminal marginal values are reported per deliverable AC kWh. "
                      "For continuation, the diagnostic marginal is evaluated at the "
                      "current SOC; the planner looks up the full V(E) at each candidate "
                      "horizon-end state.", "",
                      table(("Valuation", "Minimum", "Median", "Maximum", "Zero decisions",
                             "Negative decisions"), valuation_rows), ""]
        if scenario == "observed":
            lines += ["Ordinary and negative-price days without original >$1.10/kWh spikes "
                      "(July 4 plus September 20), adjusted AUD:", "",
                      table(("Policy", "Two-day adjusted AUD", "Δ vs threshold AUD"), [
                          (name,
                           fmt(sum(checkpoint["original"][f"observed:{d}"][name]["metrics"]["adjusted_reward"]
                                   for d in DAYS[:2])),
                           fmt(sum(checkpoint["original"][f"observed:{d}"][name]["metrics"]["adjusted_reward"]
                                   - checkpoint["original"][f"observed:{d}"]["decision_threshold"]["metrics"]["adjusted_reward"]
                                   for d in DAYS[:2]))) for name in POLICIES]), ""]
    lines += ["## Contiguous 48-hour windows", "",
              "The three January–June windows were the only selection evidence. The last "
              "two windows are reused July–November development evaluation, with the "
              "four-method tuning choice frozen before their results. Each window has one "
              "continuous battery state and no midnight reset. The tail-derived secant "
              "is a mechanism control and was not eligible for selection.", ""]
    for group, windows in (("tuning", TUNE_WINDOWS), ("evaluation", EVALUATE_WINDOWS)):
        lines += [f"### {group.capitalize()}", ""]
        for window in windows:
            cases = checkpoint[group][window]
            lines += [f"#### {window} through the following day", "",
                      table(HEADERS, [_metric_row(name, cases[name],
                                                  cases["decision_threshold"],
                                                  cases["decision_self"]) for name in POLICIES]), ""]
    selection = checkpoint["frozen_selection"]
    lines += ["The tuning-only four-method selection is **" + selection["selected"] + "**. "
              "Its three-window adjusted totals (AUD) were " + ", ".join(
                  f"{name} {fmt(value)}" for name, value in selection["sum_adjusted_aud"].items()) +
              ". This is provisional development selection, not a deployment decision.", ""]
    lines += ["## Same-state decisions and numerical approximation", "",
              "Each row below reuses the original $0.20 policy's starting SOC and completed "
              "reading. It holds the 144-point forecast and seasonal tail fixed while "
              "changing only terminal valuation. A direct 18-hour plan receives the identical "
              "main plus tail forecasts and $0.15 far-end boundary. Any first-action "
              "difference from continuation is due to the forward bin merge, backward "
              "0.25 kWh lattice/interpolation or tie handling, rather than "
              "additional information.", ""]
    rows = []
    for key, example in checkpoint["same_state"].items():
        actions = example["actions"]
        rows.append((key, example["decision_local"], f"{example['soc_before']:.1%}",
                     fmt(example["forecast_final_hour_linear_aud_per_deliverable_kwh"]),
                     fmt(example["continuation_secant_aud_per_deliverable_kwh"]),
                     *[fmt(actions[name]["executed_kw"], 2) for name in
                       ("fixed_020", "fixed_015", "dynamic_linear", "continuation",
                        "tail_secant", "direct_18h")],
                     "yes" if example["direct_18h_matches_continuation_first_action"] else "no"))
    lines += [table(("Scenario:day", "Decision local", "SOC before", "Final-hour λ",
                     "Tail secant λ", ".20 kW", ".15 kW", "Heuristic kW",
                     "Continuation kW", "Secant kW", "Direct 18h kW", "18h matches?"), rows), ""]
    lines += ["A grid-aligned hand case reproduces the direct extension's first action; "
              "a separate hand case with a between-bin transition does not. The continuation "
              "lookup is linearly interpolated, its Bellman step uses the exact "
              "`battery_transition` before interpolation, and no monotonicity or concavity "
              "was imposed. The far-end $0.15 value moves the terminal approximation "
              "rather than removing it.", ""]
    lines += ["## What the comparisons show", "",
              "**Measured financial outcome.** On the three independently reset days, "
              "observed-price adjusted sums are $30.643 fixed $0.20, $32.240 fixed $0.15, "
              "$31.182 dynamic linear, $30.622 continuation and $33.109 threshold. "
              "Under the price cap they are −$0.764, $0.894, −$0.560, −$0.777 "
              "and $1.109, respectively. The July and September days have no original "
              ">$1.10/kWh cap events; none of the new valuations beats the threshold "
              "there. The uncapped three-day sum is strongly affected by November, "
              "and the cap still leaves valuable price events. There is no demonstrated "
              "spike-independent improvement.", "",
              "**Frozen selection and reused evaluation.** Fixed $0.15 wins the "
              "three 48-hour tuning windows at −$9.089 adjusted, followed by continuation "
              "at −$9.325; dynamic linear reaches −$13.783. On the two reused development "
              "windows, fixed $0.15 earns −$5.234, continuation −$6.162, dynamic linear "
              "−$8.205 and threshold −$5.161. Thus the previously selected fixed control "
              "remains provisional, while none of the new methods improves this comparison.", "",
              "**Information versus value shape.** The continuation and tail-derived "
              "secant receive exactly the same previous-day six-hour trajectory and "
              "$0.15 far-end boundary. The nonlinear continuation beats its linear secant "
              "by $2.332 across tuning and $0.253 across reused evaluation, so state "
              "dependence affects decisions under this approximation. Both trail fixed "
              "$0.15 on the reused total; extra seasonal information did not establish "
              "an incremental financial benefit. The control does not isolate forecast "
              "accuracy or guarantee that the backward lattice and forward bins agree.", "",
              "**Holding and terminal energy.** Across tuning, held imports above reserve "
              "are 2.97 kWh fixed $0.15 versus 17.96 kWh continuation; on reused "
              "evaluation they are 3.47 versus 11.53 kWh. The new value therefore "
              "does not cure this bottleneck. On the original observed days, dynamic "
              "linear cuts total imports from 8.27 to 5.90 kWh relative to fixed $0.15 "
              "and raises net reward from $29.724 to $31.300, yet its lower ending "
              "battery energy reduces *evaluator-adjusted* reward from $32.240 to "
              "$31.182. This is why net and adjusted results must stay separate.", "",
              "**Representative decisions and numerical limit.** At 20 September 18:45, "
              "the same 96.5% starting SOC and forecast yield a hold with fixed $0.20 "
              "but a 1.76 kW discharge with fixed $0.15, the final-hour heuristic and "
              "continuation. The heuristic's marginal value is zero there; the "
              "continuation curve near full SOC has a low or negative adjacent-bin "
              "marginal because extra energy can crowd out later charging in the "
              "modeled tail. At 26 November 19:00 observed prices, the dynamic linear "
              "and tail secant discharge 1.79 kW but the nonlinear continuation holds. "
              "A marginal read at the *current* SOC does not by itself determine that "
              "first action: the planner compares whole 12-hour paths and their ending "
              "SOC values. "
              "Only three of six direct 18-hour and 12-hour-plus-continuation same-state "
              "first actions agree. With identical forecasts and far-end value, this "
              "is evidence that discretisation, interpolation and forward bin merging "
              "matter; the tabulated continuation is not an exact 18-hour substitute.", "",
              "**Cost and limits.** Mean decision time across 48-hour windows is about "
              "60 ms for fixed $0.15, 111 ms for dynamic linear and 151 ms for "
              "continuation. These wall times include Python value-function calls and "
              "seasonal-tail computation; they are not hardware latency guarantees. "
              "The previous-day profile is an intentionally inexpensive forecast, "
              "not measured forecast skill. Poor seasonal forecast accuracy, the "
              "modeled tariff and household load, and the numerical approximations "
              "are plausible contributors to the weak result, not individually proven "
              "causes. The five windows were already used in controller development; "
              "none is an independent test.", ""]
    lines += ["## Valuation and reward plots", "",
              "[September policy traces](../plots/dynamic_terminal_v1/policy_traces_2025-09-20.png), "
              "[November policy traces](../plots/dynamic_terminal_v1/policy_traces_2025-11-26.png), "
              "[September value timeline](../plots/dynamic_terminal_v1/valuation_timeline_2025-09-20.png), "
              "[November value timeline](../plots/dynamic_terminal_v1/valuation_timeline_2025-11-26.png), "
              "[September continuation functions](../plots/dynamic_terminal_v1/continuation_curves_2025-09-20.png), "
              "[November continuation functions](../plots/dynamic_terminal_v1/continuation_curves_2025-11-26.png), "
              "[five development windows](../plots/dynamic_terminal_v1/development_windows.png). "
              "The machine-readable [curve file](derived/dynamic_terminal_v1/continuation_curves.json) "
              "retains values and adjacent-bin marginals at three decision times on each "
              "representative day.", ""]
    lines += ["## Interpretation and safeguards", "",
              "The report's policy tables give gross cash, net reward after modeled wear, "
              "and the separately fixed evaluator-adjusted reward; their differences must "
              "not be collapsed. Holding imports above reserve are physical observations; "
              "displaceable imports are a same-state full-discharge counterfactual, not "
              "proof that discharging would improve a full plan. Seasonal price, solar and "
              "household load are previous-day *realised* values used as decision-safe "
              "forecasts. They need not be accurate, may reflect revised historical data, "
              "and are not actual household measurements or retailer quotes. No model "
              "was trained. Numerical values and policy traces are checkpointed in "
              "`data/derived/dynamic_terminal_v1/results.json` with input hashes. "
              "Run `.venv\\Scripts\\python.exe -m solaralpha.dynamic_terminal_experiment --stage all` "
              "then `.venv\\Scripts\\python.exe -m solaralpha.dynamic_terminal_report`.", ""]
    return "\n".join(lines)


def main():
    checkpoint = json.loads(RESULT.read_text(encoding="utf-8"))
    config, episodes, responses, _, _, histories, meta = _prepare()
    if meta != checkpoint["metadata"]:
        raise ValueError("Report input fingerprints changed")
    _validate(checkpoint, config, episodes)
    curves = _curves(checkpoint, config, episodes, responses, histories)
    _write_json_atomic(CURVES, curves)
    _plot(checkpoint, curves)
    REPORT.write_text(render(checkpoint, curves), encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
