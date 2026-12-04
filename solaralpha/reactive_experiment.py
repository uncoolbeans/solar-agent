"""Offline causal reactive layer and matched financial diagnostics.

Stages: tuning, selected, day, milp, report. Results checkpoint by case.
"""

import argparse
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.continuous_financial import (
    EPISODES, EVALUATION_VALUE, HORIZON, INTERNAL_VALUE, OUT as PRIOR_OUT,
    REUSED, TUNING, _daily, _extra_import_metrics, _spot_split,
    closing_request, load_cache, load_continuous, prepare_cache, provider,
    save_trace, sha,
)
from solaralpha.forecast_mpc_experiment import CAP, _enrich
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.perfect_foresight import NoFeasibleIncumbentError, optimize_episode
from solaralpha.reactive_trading import ReactiveController
from solaralpha.solar_sim import Config, battery_transition
from solaralpha.terminal_sensitivity import episode_hash


SPEC = ROOT / "data/REACTIVE_TRADING_EXPERIMENT_SPEC.md"
OUT = ROOT / "data/derived/reactive_trading_v1"
STATE = OUT / "results.json"
MILP_STATE = OUT / "milp_16d_results.json"
DAY_STATE = OUT / "spike_day_results.json"
PRIOR = PRIOR_OUT / "results.json"
RULES = ("immediate", "confirmed")
MILP_TIME_LIMIT_S = 180.


def _state():
    OUT.mkdir(parents=True, exist_ok=True)
    expected = {"spec_sha256": sha(SPEC), "continuous_results_sha256": sha(PRIOR),
                "continuous_manifest_sha256": sha(PRIOR_OUT/"forecast_manifest.json")}
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
        if state["sources"] != expected:
            raise ValueError("Reactive source or fixed design changed")
        return state
    state = {"sources": expected, "episodes": {}, "selection": None,
             "spike_day": {}, "milp_16d": {}}
    _write_json_atomic(STATE, state)
    return state


def _baseline(key, name="combined"):
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    return prior["episodes"][key]["policies"][name]


def _trace_arrays(entry, expected):
    path = ROOT / entry["trace_file"]
    if sha(path) != entry["trace_sha256"]:
        raise ValueError("Frozen baseline trace checksum changed")
    with np.load(path) as saved:
        actions = saved["action_kw"].copy()
        soc = saved["soc"].copy()
    if len(actions) != expected or len(soc) != expected:
        raise ValueError("Baseline trace length changed")
    return actions, soc


def _diagnostics(rows, reactions, config, original_spot):
    if len(rows) != len(reactions):
        raise ValueError("Reaction/settlement alignment changed")
    output = {"overrides": 0, "high_sell_overrides": 0,
              "low_buy_overrides": 0, "ordinary_overrides": 0,
              "spike_tagged_overrides": 0, "immediate_cash_regret_events": 0,
              "immediate_net_regret_events": 0, "immediate_cash_delta_aud": 0.,
              "immediate_net_delta_aud": 0.,
              "high_signal_reserve_or_headroom_limited": 0,
              "high_current_price_not_yet_signalled": 0}
    energy = config.capacity_kwh*config.initial_soc
    for (obs, info, _), decision, spot in zip(rows, reactions, original_spot):
        high_current = obs.sell_price >= .30
        if high_current and decision.direction != "high_sell":
            output["high_current_price_not_yet_signalled"] += 1
        if decision.direction == "high_sell":
            _, max_discharge = battery_transition(config, energy, obs, -config.discharge_kw)
            if max_discharge["power_kw"] > -config.discharge_kw + 1e-9:
                output["high_signal_reserve_or_headroom_limited"] += 1
        if decision.overridden:
            output["overrides"] += 1
            output[f"{decision.direction}_overrides"] += 1
            output["spike_tagged_overrides" if spot > CAP else "ordinary_overrides"] += 1
            _, mpc = battery_transition(config, energy, obs, decision.mpc_request_kw)
            cash = (info["export_revenue"]-info["import_cost"] -
                    mpc["export_revenue"]+mpc["import_cost"])
            net = info["reward"]-mpc["reward"]
            output["immediate_cash_delta_aud"] += cash
            output["immediate_net_delta_aud"] += net
            output["immediate_cash_regret_events"] += cash < -1e-9
            output["immediate_net_regret_events"] += net < -1e-9
        energy = info["soc"]*config.capacity_kwh
    return output


def _simulate(previous, episode, spot, forecaster, baseline, name, delay, *,
              identifier, closure=None):
    config = Config()
    actions, soc = _trace_arrays(baseline, len(episode)) if "trace_file" in baseline else (
        np.asarray([point["action_kw"] for point in baseline["trace"]]),
        np.asarray([point["soc"] for point in baseline["trace"]]))

    def planner(view, c, _index):
        return forecast_action(view, c, forecaster, HORIZON,
                               DEFAULT_ENERGY_BIN_KWH, INTERNAL_VALUE)

    controller = ReactiveController(planner, delay=delay,
                                    confirmed=(name == "confirmed"),
                                    baseline_actions=actions, baseline_soc=soc)
    start = perf_counter()
    metrics, rows = run_episode(config, episode, controller, EVALUATION_VALUE, previous)
    runtime = perf_counter()-start
    if any((forecaster.price_fallbacks, forecaster.solar_fallbacks,
            forecaster.demand_fallbacks)):
        raise ValueError("Unexpected forecast fallback during reactive replanning")
    metrics = _enrich(_extra_import_metrics(metrics, rows, config), rows, spot, config)
    trace = OUT/f"trace_{identifier}.npz"
    digest = save_trace(trace, rows, config.capacity_kwh*config.initial_soc, config)
    entry = {"rule": name, "extra_price_delay_intervals": delay,
             "metrics": metrics, "spot_split": _spot_split(rows, spot),
             "diagnostics": _diagnostics(rows, controller.reactions, config, spot),
             "reused_baseline_decisions": controller.reused_baseline_decisions,
             "simulation_wall_s": runtime,
             "source_hash": episode_hash(episode),
             "trace_file": trace.relative_to(ROOT).as_posix(),
             "trace_sha256": digest,
             "start_energy_kwh": config.capacity_kwh*config.initial_soc,
             "end_energy_kwh": metrics["final_soc"]*config.capacity_kwh,
             "daily": _daily(rows, config.capacity_kwh*config.initial_soc, config)}
    if closure is not None:
        target = config.capacity_kwh*config.initial_soc
        closed_actions = [info["power_kw"] for _, info, _ in rows]
        def closing(view, c, i):
            return (closed_actions[i] if i < len(episode) else
                    closing_request(view, c, target))
        closed, closed_rows = run_episode(config, episode+closure, closing,
                                          EVALUATION_VALUE, previous)
        if (abs(sum(r[1]["reward"] for r in closed_rows[:len(episode)])-
                metrics["reward"]) > 1e-7 or
                abs(closed["final_soc"]*config.capacity_kwh-target) > 1e-5):
            raise ValueError("Reactive equal-energy replay did not match or close")
        path = OUT/f"trace_{identifier}_closed.npz"
        closed_hash = save_trace(path, closed_rows, target, config)
        entry["closing"] = {"full_cash_flow_aud": closed["cash_flow"],
                            "full_net_reward_aud": closed["reward"],
                            "end_energy_kwh": closed["final_soc"]*config.capacity_kwh,
                            "discharge_kwh": closed["discharge_kwh"],
                            "extension_cash_aud": closed["cash_flow"]-metrics["cash_flow"],
                            "extension_net_aud": closed["reward"]-metrics["reward"],
                            "trace_file": path.relative_to(ROOT).as_posix(),
                            "trace_sha256": closed_hash}
    return entry


def run_tuning():
    state = _state()
    manifest = prepare_cache()
    for key in TUNING:
        previous, main, extra, spot, sources = load_continuous(key)
        if (sources != manifest["episodes"][key]["processed_sha256"] or
                episode_hash(main) != manifest["episodes"][key]["main_hash"]):
            raise ValueError("Continuous episode source changed")
        cases = state["episodes"].setdefault(key, {})
        for rule in RULES:
            identifier = f"{rule}_d0"
            if identifier in cases:
                continue
            forecaster = provider("combined", load_cache(key, manifest))
            entry = _simulate(previous, main, spot[:len(main)], forecaster,
                              _baseline(key), rule, 0,
                              identifier=f"{key}_{identifier}", closure=extra)
            cases[identifier] = entry
            _write_json_atomic(STATE, state)
            print(key, identifier, round(entry["metrics"]["cash_flow"], 4),
                  round(entry["metrics"]["reward"], 4), flush=True)
    return state


def select():
    state = _state()
    if state["selection"] is not None:
        return state["selection"]
    if any(f"{rule}_d0" not in state["episodes"].get(key, {})
           for key in TUNING for rule in RULES):
        raise ValueError("Complete tuning cases before selecting")
    scores = {}
    for rule in RULES:
        cash = net = 0.
        ordinary = {}
        for key in TUNING:
            candidate = state["episodes"][key][f"{rule}_d0"]
            baseline = _baseline(key)
            cash += candidate["metrics"]["cash_flow"]-baseline["metrics"]["cash_flow"]
            net += candidate["metrics"]["reward"]-baseline["metrics"]["reward"]
            ordinary[key] = (candidate["spot_split"]["ordinary"]["net_aud"]-
                             baseline["spot_split"]["ordinary"]["net_aud"])
        scores[rule] = {"tuning_cash_delta_aud": cash,
                        "tuning_net_delta_aud": net,
                        "ordinary_net_delta_by_episode_aud": ordinary,
                        "qualifies": cash >= .50 and net >= .50 and
                        all(v >= -.50 for v in ordinary.values())}
    eligible = [name for name in RULES if scores[name]["qualifies"]]
    ranked = eligible or list(RULES)
    chosen = max(ranked, key=lambda n: scores[n]["tuning_net_delta_aud"])
    state["selection"] = {"selected_rule": chosen,
                          "reactive_promoted": bool(eligible), "scores": scores,
                          "reason": "Frozen by prespecified February/May cash, net and ordinary-market gates"}
    _write_json_atomic(STATE, state)
    return state["selection"]


def run_selected():
    selection = select()
    state = _state()
    manifest = prepare_cache()
    rule = selection["selected_rule"]
    for key in EPISODES:
        previous, main, extra, spot, sources = load_continuous(key)
        if (sources != manifest["episodes"][key]["processed_sha256"] or
                episode_hash(main) != manifest["episodes"][key]["main_hash"]):
            raise ValueError("Continuous episode source changed")
        cases = state["episodes"].setdefault(key, {})
        for delay in (0, 1, 2):
            identifier = f"{rule}_d{delay}"
            if identifier in cases:
                continue
            forecaster = provider("combined", load_cache(key, manifest))
            entry = _simulate(previous, main, spot[:len(main)], forecaster,
                              _baseline(key), rule, delay,
                              identifier=f"{key}_{identifier}", closure=extra)
            cases[identifier] = entry
            _write_json_atomic(STATE, state)
            print(key, identifier, round(entry["metrics"]["cash_flow"], 4),
                  round(entry["metrics"]["reward"], 4), flush=True)
    return state


def run_spike_day():
    # The existing day experiment already re-inferred capped price features.
    from solaralpha.combined_mpc_experiment import prepare as day_prepare, provider_for
    _state()  # Verify frozen experiment identity.
    rule = select()["selected_rule"]
    sources = {"spec_sha256": sha(SPEC),
               "combined_results_sha256": sha(ROOT/"data/derived/combined_mpc_v1/results.json")}
    if DAY_STATE.exists():
        state = json.loads(DAY_STATE.read_text(encoding="utf-8"))
        if state["sources"] != sources:
            raise ValueError("Spike-day source or fixed design changed")
    else:
        state = {"sources": sources, "spike_day": {}}
    _, episodes, prices, solar, demand, _old, _, _meta, _ = day_prepare()
    saved = json.loads((ROOT/"data/derived/combined_mpc_v1/results.json").read_text(encoding="utf-8"))
    day = "2025-11-26"
    for scenario in ("observed", "capped"):
        previous, episode, original_spot = episodes[(scenario, day)]
        if scenario == "capped" and any(obs.buy_price > CAP+.17+1e-8
                                         for obs in episode):
            raise ValueError("Capped settlement price not applied")
        baseline = saved["episodes"][f"{scenario}:{day}"]["policies"]["combined"]
        replay, _ = run_episode(Config(), episode,
                                lambda _v, _c, i: baseline["trace"][i]["action_kw"],
                                EVALUATION_VALUE, previous)
        for field in ("cash_flow", "reward", "adjusted_reward", "final_soc"):
            if abs(replay[field]-baseline["metrics"][field]) > 1e-7:
                raise ValueError(f"Saved {scenario} spike-day combined baseline changed: {field}")
        for delay in (0, 1, 2):
            identifier = f"{scenario}_{rule}_d{delay}"
            if identifier in state["spike_day"]:
                continue
            forecaster = provider_for("combined", prices[(scenario, day)], solar, demand)
            entry = _simulate(previous, episode, original_spot, forecaster,
                              baseline,
                              rule, delay, identifier=identifier)
            state["spike_day"][identifier] = entry
            _write_json_atomic(DAY_STATE, state)
            print("day", identifier, round(entry["metrics"]["cash_flow"], 4),
                  round(entry["metrics"]["reward"], 4), flush=True)
    return state


def run_milp(*, keys=tuple(EPISODES)):
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {"spec_sha256": sha(SPEC), "continuous_results_sha256": sha(PRIOR)}
    if MILP_STATE.exists():
        state = json.loads(MILP_STATE.read_text(encoding="utf-8"))
        if state["sources"] != sources:
            raise ValueError("MILP source or fixed design changed")
    else:
        state = {"sources": sources, "milp_16d": {}}
    config = Config()
    for key in keys:
        _, main, extension, _, _ = load_continuous(key)
        episode = main+extension
        for mode in ("cash_equal", "net_equal"):
            identifier = f"{key}_{mode}"
            if identifier in state["milp_16d"]:
                continue
            started = perf_counter()
            entry = {"episode": key, "mode": mode, "intervals": len(episode),
                     "episode_hash": episode_hash(episode),
                     "time_limit_s": MILP_TIME_LIMIT_S}
            try:
                answer = optimize_episode(config, episode,
                    time_limit_s=MILP_TIME_LIMIT_S, mip_rel_gap=1e-7,
                    terminal_value_per_kwh=EVALUATION_VALUE,
                    objective_mode=mode)
                trace = OUT/f"milp_{identifier}.npz"
                entry.update(status=answer.status,
                    certified=answer.proven_optimal,
                    feasible_replayed_objective_aud=answer.objective,
                    upper_bound_aud=answer.objective_bound,
                    absolute_gap_aud=answer.objective_bound-answer.objective,
                    relative_gap=answer.relative_gap,
                    useful_cent_precision=(answer.objective_bound-answer.objective)<=.01,
                    solver_runtime_s=answer.solver_runtime_s,
                    model_runtime_s=answer.model_runtime_s,
                    replay_agrees=answer.replay_agrees,
                    replay_max_error=answer.max_replay_error,
                    metrics=answer.metrics,
                    trace_file=trace.relative_to(ROOT).as_posix(),
                    trace_sha256=save_trace(trace, answer.rows, 15., config))
            except NoFeasibleIncumbentError as exc:
                entry.update(status=exc.status, certified=False,
                             feasible_replayed_objective_aud=None,
                             upper_bound_aud=exc.bound if isfinite(exc.bound) else None,
                             relative_gap=exc.relative_gap if isfinite(exc.relative_gap) else None,
                             error=str(exc))
            except RuntimeError as exc:
                entry.update(status="solver_error", certified=False, error=str(exc))
            entry["wall_runtime_s"] = perf_counter()-started
            state["milp_16d"][identifier] = entry
            _write_json_atomic(MILP_STATE, state)
            print("milp", identifier, entry["status"],
                  entry.get("feasible_replayed_objective_aud"), flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tuning", "select", "selected", "day", "milp"))
    parser.add_argument("--episode", choices=tuple(EPISODES), nargs="*")
    args = parser.parse_args()
    if args.stage == "tuning":
        run_tuning()
    elif args.stage == "select":
        print(json.dumps(select(), indent=2))
    elif args.stage == "selected":
        run_selected()
    elif args.stage == "day":
        run_spike_day()
    else:
        run_milp(keys=tuple(args.episode) if args.episode else tuple(EPISODES))


if __name__ == "__main__":
    main()
