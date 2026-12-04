"""Summarise the fixed causal reactive experiment and create Matplotlib figures."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.continuous_financial import EPISODES, REUSED, TUNING, load_continuous
from solaralpha.forecast_mpc_experiment import CAP, load_day
from solaralpha.historical_pipeline import ROOT
from solaralpha.reactive_experiment import DAY_STATE, MILP_STATE, PRIOR, STATE
from solaralpha.solar_sim import Config


FIGURES = ROOT/"plots/reactive_trading_v1"
REPORT = ROOT/"data/REACTIVE_TRADING_RESULTS.md"
POLICIES = ("decision_self", "decision_threshold", "original", "combined")


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _trace(entry):
    with np.load(ROOT/entry["trace_file"]) as saved:
        return {name:saved[name].copy() for name in saved.files}


def _m(v):
    return f"{v:.3f}"


def _precise(v):
    return f"{v:.6f}"


def _plot_episode(key, state, prior, rule):
    _, main, _, spot, _ = load_continuous(key)
    span = len(main)
    x = np.arange(span)/288.
    cases = [("combined", prior["episodes"][key]["policies"]["combined"])]
    cases += [(f"reactive +{d*5}m",state["episodes"][key][f"{rule}_d{d}"])
              for d in (0,1,2)]
    traces = [(label,_trace(entry)) for label,entry in cases]
    fig, axes = plt.subplots(5,1,figsize=(13,11),sharex=True)
    axes[0].plot(x,spot[:span],color="black",linewidth=.8)
    axes[0].axhline(CAP,color="gray",linestyle=":")
    axes[0].set_yscale("symlog",linthresh=.1)
    axes[0].set_ylabel("spot AUD/kWh")
    for label,trace in traces:
        axes[1].plot(x,trace["soc"]*100,label=label,linewidth=1)
        axes[2].plot(x,trace["action_kw"],label=label,linewidth=.75,alpha=.85)
        axes[3].plot(x,trace["cumulative_cash_aud"],label=label,linewidth=1)
        axes[4].plot(x,trace["cumulative_net_aud"],label=label,linewidth=1)
    axes[1].set_ylabel("SOC %")
    axes[2].set_ylabel("battery kW")
    axes[3].set_ylabel("cumulative cash AUD")
    axes[4].set_ylabel("cumulative net AUD")
    axes[4].set_xlabel("days from episode start")
    axes[1].legend(loc="best",ncol=2,fontsize=8)
    fig.suptitle(f"{EPISODES[key]}: combined MPC and causal reaction delays")
    fig.tight_layout()
    fig.savefig(FIGURES/f"episode_{key}.png",dpi=160)
    plt.close(fig)


def _plot_day(day, rule):
    old = _load(ROOT/"data/derived/combined_mpc_v1/results.json")
    for scenario in ("observed","capped"):
        _, episode, original_spot = load_day("2025-11-26",CAP if scenario=="capped" else None)
        spot = np.minimum(original_spot,CAP) if scenario=="capped" else original_spot
        x = np.arange(len(episode))*5/60
        base = old["episodes"][f"{scenario}:2025-11-26"]["policies"]["combined"]
        entries = [("combined",base["trace"])]
        for delay in (0,1,2):
            entry = day["spike_day"][f"{scenario}_{rule}_d{delay}"]
            trace = _trace(entry)
            entries.append((f"reactive +{delay*5}m",
                            [{"soc":s,"action_kw":a,"cumulative_net_aud":v}
                             for s,a,v in zip(trace["soc"],trace["action_kw"],
                                              trace["cumulative_net_aud"])]))
        fig, axes = plt.subplots(4,1,figsize=(12,8),sharex=True)
        axes[0].plot(x,spot,color="black")
        axes[0].set_ylabel("spot AUD/kWh")
        if scenario=="observed":
            axes[0].set_yscale("symlog",linthresh=.1)
        for label,trace in entries:
            axes[1].plot(x,[p["soc"]*100 for p in trace],label=label)
            axes[2].plot(x,[p["action_kw"] for p in trace],label=label,linewidth=.9)
            axes[3].plot(x,[p["cumulative_net_aud"] for p in trace],label=label)
        axes[1].set_ylabel("SOC %")
        axes[2].set_ylabel("battery kW")
        axes[3].set_ylabel("cumulative net AUD")
        axes[3].set_xlabel("Sydney time, hours from midnight")
        axes[1].legend(loc="best",ncol=2,fontsize=8)
        fig.suptitle(f"26 November 2025: {scenario} prices")
        fig.tight_layout()
        fig.savefig(FIGURES/f"spike_day_{scenario}.png",dpi=160)
        plt.close(fig)


def _plot_delay(state,prior,rule):
    fig, axes=plt.subplots(1,2,figsize=(10,4))
    for group,keys in (("tuning",TUNING),("reused development",REUSED)):
        cash=[];net=[]
        for d in (0,1,2):
            cash.append(sum(state["episodes"][k][f"{rule}_d{d}"]["metrics"]["cash_flow"]-
                            prior["episodes"][k]["policies"]["combined"]["metrics"]["cash_flow"]
                            for k in keys))
            net.append(sum(state["episodes"][k][f"{rule}_d{d}"]["metrics"]["reward"]-
                           prior["episodes"][k]["policies"]["combined"]["metrics"]["reward"]
                           for k in keys))
        axes[0].plot((0,5,10),cash,marker="o",label=group)
        axes[1].plot((0,5,10),net,marker="o",label=group)
    for ax,title in zip(axes,("cash","net after wear")):
        ax.axhline(0,color="black",linewidth=.6)
        ax.set_title(title)
        ax.set_xlabel("additional price signal age, minutes")
        ax.set_ylabel("AUD vs combined MPC")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES/"delay_financial_effect.png",dpi=160)
    plt.close(fig)


def _wear_line(entry):
    trace = _trace({"trace_file":entry["closing"]["trace_file"]})
    cash = float(trace["cumulative_cash_aud"][-1])
    discharge = float(np.maximum(-trace["action_kw"],0).sum()*Config().dt)
    if abs(cash-entry["closing"]["full_cash_flow_aud"])>1e-7 or abs(
            cash-.05*discharge-entry["closing"]["full_net_reward_aud"])>1e-6:
        raise ValueError("Fixed-action wear settlement did not reproduce saved result")
    return cash,discharge


def build():
    state,prior,day,milp = map(_load,(STATE,PRIOR,DAY_STATE,MILP_STATE))
    rule = state["selection"]["selected_rule"]
    FIGURES.mkdir(parents=True,exist_ok=True)
    lines = ["# Causal reactive trading: development results", "",
             "[Fixed experiment design](REACTIVE_TRADING_EXPERIMENT_SPEC.md). "
             "All financial figures are simulated with historical NSW spot, modeled solar/load and a hypothetical spot-linked household tariff. "
             "February/May alone selected the reactive rule; August/November are reused development evaluation, and 26 November is a previously studied spike diagnostic. "
             "The held-out summer period was not accessed.", "",
             "## Controller decision", "",
             "The combined price-hybrid/solar-hybrid/demand-XGBoost MPC is the user-approved provisional simulation controller. "
             "The original persistence MPC remains a frozen benchmark. "
             f"The prespecified reactive candidate was **{rule}**; the promotion gate "
             f"**{'passed' if state['selection']['reactive_promoted'] else 'was not met'}**. "
             "Zero additional price delay means the most recent completed five-minute reading is available at the next interval start. "
             "One/two additional delays mean the price is 10/15 minutes old. Solar/load remain the latest completed readings. "
             "No within-interval reaction or actual publication timestamp is represented.", "",
             "## Matched 14-day natural operation", "",
             "Each row is one continuous 4,032-interval simulation from 15 kWh. Cash = receipts − import expense; net = cash − modeled wear. "
             "The adjusted value additionally prices ending energy and is secondary. All monetary units are AUD.", ""]
    for key in EPISODES:
        lines += [f"### {key.upper()} ({'tuning' if key in TUNING else 'reused development'})",
                  "", "| Policy | Receipts | Import expense | Cash | Net | Adjusted | Imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear | End kWh | Min SOC % | Ordinary net | Spike net |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        cases = [(name,prior["episodes"][key]["policies"][name]) for name in POLICIES]
        cases += [(f"reactive +{d*5}m",state["episodes"][key][f"{rule}_d{d}"])
                  for d in (0,1,2)]
        for label,entry in cases:
            m=entry["metrics"]
            split=entry["spot_split"]
            numbers=(m["export_revenue"],m["import_cost"],m["cash_flow"],m["reward"],
                     m["adjusted_reward"],m["import_kwh"],m["export_kwh"],
                     m["curtailed_kwh"],m["throughput_kwh"],m["wear"],m["final_soc"]*30,
                     m["min_soc"]*100,
                     split["ordinary"]["net_aud"],split["spike_tagged"]["net_aud"])
            lines.append("| "+label+" | "+" | ".join(_m(v) for v in numbers)+" |")
        lines += ["", "| Extra delay | Requested overrides | High-price signals absent at current expensive intervals | High-signal reserve/headroom limits | Immediate net regret events | Natural wall s | Measured mean decision ms | Reused baseline decisions |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for d in (0,1,2):
            entry=state["episodes"][key][f"{rule}_d{d}"]
            diag=entry["diagnostics"]
            lines.append(f"| {d*5} min | {diag['overrides']} | {diag['high_current_price_not_yet_signalled']} | {diag['high_signal_reserve_or_headroom_limited']} | {diag['immediate_net_regret_events']} | {_m(entry['simulation_wall_s'])} | {_m(entry['metrics']['decision_mean_ms'])} | {entry['reused_baseline_decisions']} |")
        lines += ["",f"[SOC, action and cumulative net plot](../plots/reactive_trading_v1/episode_{key}.png)",""]
        _plot_episode(key,state,prior,rule)
    lines += ["## Aggregated incremental outcome versus combined MPC", "",
              "| Group | Extra price delay | Cash Δ vs combined | Net Δ vs combined | Cash Δ vs threshold | Net Δ vs threshold | Ordinary net Δ vs combined | 16-day equal-energy cash Δ vs combined | 16-day equal-energy net Δ vs combined | Requested overrides | Immediate net regret events |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label,keys in (("Tuning",TUNING),("Reused development",REUSED)):
        for d in (0,1,2):
            pairs=[(state["episodes"][key][f"{rule}_d{d}"],
                    prior["episodes"][key]["policies"]["combined"]) for key in keys]
            values=(sum(a["metrics"]["cash_flow"]-b["metrics"]["cash_flow"] for a,b in pairs),
                    sum(a["metrics"]["reward"]-b["metrics"]["reward"] for a,b in pairs),
                    sum(a["metrics"]["cash_flow"]-
                        prior["episodes"][key]["policies"]["decision_threshold"]["metrics"]["cash_flow"]
                        for (a,b),key in zip(pairs,keys)),
                    sum(a["metrics"]["reward"]-
                        prior["episodes"][key]["policies"]["decision_threshold"]["metrics"]["reward"]
                        for (a,b),key in zip(pairs,keys)),
                    sum(a["spot_split"]["ordinary"]["net_aud"]-
                        b["spot_split"]["ordinary"]["net_aud"] for a,b in pairs),
                    sum(a["closing"]["full_cash_flow_aud"]-
                        b["closing"]["full_cash_flow_aud"] for a,b in pairs),
                    sum(a["closing"]["full_net_reward_aud"]-
                        b["closing"]["full_net_reward_aud"] for a,b in pairs))
            overrides=sum(a["diagnostics"]["overrides"] for a,b in pairs)
            regrets=sum(a["diagnostics"]["immediate_net_regret_events"] for a,b in pairs)
            lines.append(f"| {label} | {d*5} min | "+" | ".join(_m(v) for v in values)+f" | {overrides} | {regrets} |")
    _plot_delay(state,prior,rule)
    lines += ["", "[Delay sensitivity plot](../plots/reactive_trading_v1/delay_financial_effect.png)", "",
              "Requested overrides count decisions where the proxy selected a different physically feasible *proxy* action. "
              "The simulator may clip both requests to the same actual action. Immediate regret compares the selected action against the MPC request at the same actual starting SOC and hidden current interval only; it does not capture future energy effects or prove an unnecessary action. "
              "The ordinary/spike split labels settlement intervals by original spot >$1.10/kWh and cannot attribute later SOC consequences to the initiating event. "
              "Current-price and immediate-regret diagnostics are computed offline *after* simulation; neither is passed to the reactive controller.", "",
              "A current expensive interval with no high-price signal is a **potential missed signal**, not a proven tradable opportunity: the price was hidden then, and battery reserve or export headroom may prevent a profitable discharge.", "",
              "## Previously studied 26 November spike day", "",
              "Observed and capped forecasts use matching historical price features and matching settlement; solar/load and frozen model weights are the same. This day was not used for selection.", "",
              "| Scenario | Policy | Cash | Net | Adjusted | End kWh | Requested overrides |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    old=_load(ROOT/"data/derived/combined_mpc_v1/results.json")
    for scenario in ("observed","capped"):
        for name in ("decision_self","decision_threshold","original","combined"):
            m=old["episodes"][f"{scenario}:2025-11-26"]["policies"][name]["metrics"]
            lines.append(f"| {scenario} | {name} | {_m(m['cash_flow'])} | {_m(m['reward'])} | {_m(m['adjusted_reward'])} | {_m(m['final_soc']*30)} | — |")
        for d in (0,1,2):
            e=day["spike_day"][f"{scenario}_{rule}_d{d}"]
            m=e["metrics"]
            lines.append(f"| {scenario} | reactive +{d*5}m | {_m(m['cash_flow'])} | {_m(m['reward'])} | {_m(m['adjusted_reward'])} | {_m(m['final_soc']*30)} | {e['diagnostics']['overrides']} |")
    _plot_day(day,rule)
    lines += ["", "[Observed spike-day paths](../plots/reactive_trading_v1/spike_day_observed.png) · "
              "[Capped spike-day paths](../plots/reactive_trading_v1/spike_day_capped.png)", "",
              "## Whole-episode, equal-energy opportunity", "",
              "The HiGHS MILP has whole-episode hindsight and continuous battery actions. These values apply to the same 16 days as the physically closed practical paths, with exactly 15 kWh at both ends. "
              "A feasible incumbent is replayed through BatteryEnv; the bound is an upper bound. A gap below $0.01 is useful monetary precision even if solver status is a time limit.", "",
              "| Episode | Objective | Status | Feasible replay AUD | Upper bound AUD | Gap AUD | Certified | Solver s | Combined closed AUD | Reactive closed AUD | Feasible advantage vs combined AUD |",
              "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for key in EPISODES:
        selected=state["episodes"][key][f"{rule}_d0"]["closing"]
        baseline=prior["episodes"][key]["policies"]["combined"]["closing"]
        for mode in ("cash_equal","net_equal"):
            e=milp["milp_16d"][f"{key}_{mode}"]
            field="full_cash_flow_aud" if mode=="cash_equal" else "full_net_reward_aud"
            value=e.get("feasible_replayed_objective_aud")
            bound=e.get("upper_bound_aud")
            gap=e.get("absolute_gap_aud")
            advantage = value-baseline[field] if value is not None else None
            lines.append(f"| {key} | {mode} | {e['status']} | {(_precise(value) if value is not None else '—')} | {(_precise(bound) if bound is not None else '—')} | {(_precise(gap) if gap is not None else '—')} | {e['certified']} | {_m(e.get('solver_runtime_s',0))} | {_precise(baseline[field])} | {_precise(selected[field])} | {(_precise(advantage) if advantage is not None else '—')} |")
    lines += ["", "## Fixed-action battery wear sensitivity", "",
              "These are 16-day closed cash and discharge traces with **no replanning**. "
              "Changing wear in the MPC objective could change actions, so these rows are settlement sensitivity only.", "",
              "| Group | Policy | Discharged AC kWh | Net at $0/kWh | Net at $0.05/kWh | Net at $0.10/kWh |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for label,keys in (("Tuning",TUNING),("Reused development",REUSED)):
        for name in ("decision_threshold","original","combined","reactive"):
            entries=[(state["episodes"][key][f"{rule}_d0"] if name=="reactive" else
                      prior["episodes"][key]["policies"][name]) for key in keys]
            cash,discharge=map(sum,zip(*(_wear_line(entry) for entry in entries)))
            lines.append(f"| {label} | {name} | {_m(discharge)} | {_m(cash)} | {_m(cash-.05*discharge)} | {_m(cash-.10*discharge)} |")
    lines += ["", "## Interpretation and limits", "",
              "**Economic test.** For each candidate action `a`, the overlay computes `J(a) = estimated export receipts − estimated import expense − discharge wear + 0.95 × 0.15 × E_next(a)` in AUD. "
              "`battery_transition` clips the action before this score, so reserve, capacity, efficiency, export headroom and curtailment affect the comparison. "
              "Only a proxy advantage of at least $0.02 can replace the frozen 12-hour MPC request. The $0.15/kWh term is the unchanged MPC internal energy value; the evaluator still uses $0.20/kWh for secondary terminal adjustment.", "",
              "**Measured controller evidence.** The zero-extra-delay overlay changed neither February nor May cash/net. It also matched November 1–14 exactly and lost $0.012 net in August 1–14. "
              "It therefore failed the prespecified tuning promotion gate. The 5- and 10-minute extra-delay tests produced small, mixed changes: February and August lost net, while May and November gained. "
              "A stale signal can coincide with a sustained market move or alter later SOC by chance; these results do not establish that extra delay improves decisions. "
              "On the previously studied 26 November spike day, the +5-minute variant beat combined MPC under both observed and capped prices, but that variant was not selected by tuning and the day is not independent evidence. "
              "All four 14-day experiments are development replays, and only February/May were used to choose a candidate.", "",
              "**Financial opportunity.** The 16-day cash/net MILPs use complete future information and continuous actions. All six February/May/August solves certified. "
              "The two November solves ended at the 180-second limit with replayable incumbents and sub-cent upper-bound gaps. "
              "The gap between the combined controller and these whole-episode bounds includes forecast, action-resolution and planning-horizon limitations; it cannot be attributed solely to the absent reactive layer.", "",
              "**Limits.** The one-step reactive score estimates the present interval from last completed solar/load and a possibly older published price, then adds an opportunity value for remaining battery energy. "
              "It is not the actual within-interval reward or an executable price quote. "
              "The historical files do not record actual five-minute publication and execution latencies; added delays stress price information age, and no subinterval reaction was invented. "
              "The simulator executes at the start of `t` using a completed reading assumed available by `t`; this effectively gives zero decision-to-execution latency. If the reading first arrives exactly at `t`, computation cannot finish before `t`, and an operational action would need a later execution time. These experiments do not simulate that shift. "
              "Measured reactive decision times benefit from the verified baseline-action shortcut whenever SOC matches the saved path; they are not live deployed end-to-end computation latencies. "
              "Capped results cover only the studied spike day; the four 14-day episodes retain their observed prices. "
              "The 2025 development replay and modeled household are insufficient for a household profitability claim or final controller selection. "
              "The combined controller remains provisional unless a separate reviewed milestone changes it.", ""]
    REPORT.write_text("\n".join(lines),encoding="utf-8")
    print(REPORT)


if __name__=="__main__":
    build()
