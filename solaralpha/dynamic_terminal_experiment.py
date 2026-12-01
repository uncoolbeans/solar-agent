"""Offline dynamic terminal-value comparison; no future settlement input to policies.

Run: python -m solaralpha.dynamic_terminal_experiment [--stage all]
The frozen 144-point price responses, previous-day seasonal tail and existing
BatteryEnv are the only policy inputs. Historical truth enters settlement only.
"""

import argparse
from datetime import date, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.decision_time import decision_view, last_observed_self_consumption, last_observed_threshold
from solaralpha.forecast_mpc_experiment import (
    CAP, DAYS, EVALUATION_TERMINAL_VALUE, HORIZON, PriceForecastProvider,
    _enrich, _trace, load_day,
)
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.mpc_bottleneck import (
    EVALUATE_WINDOWS, RESULT as BOTTLENECK_RESULT, TUNE_WINDOWS,
    _prepare as prepare_bottleneck,
)
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_sim import Observation, battery_transition
from solaralpha.terminal_valuation import (
    ENERGY_BIN_KWH, FAR_END_VALUE_AUD_PER_AC_KWH, MAIN_STEPS, TAIL_STEPS,
    SeasonalTailForecaster, TailTransitionCache, continuation_value,
    dynamic_linear_terminal, energy_grid, secant_linear_terminal,
)


SPEC = ROOT / "data/DYNAMIC_TERMINAL_SPEC.md"
RESULT = ROOT / "data/derived/dynamic_terminal_v1/results.json"
MAIN_POLICIES = ("fixed_020", "fixed_015", "dynamic_linear", "continuation")
NEW_POLICIES = ("dynamic_linear", "continuation", "tail_secant")


class StaticForecast:
    def __init__(self, observations):
        self.observations = observations

    def forecast(self, view, config, horizon):
        if horizon != len(self.observations) or self.observations[0].time != view.time:
            raise ValueError("Static forecast and decision are misaligned")
        return self.observations


def completed_history(start_day, episode, cap):
    """Load an entire prior day; later episode values are guarded at lookup."""
    preceding = (date.fromisoformat(start_day) - timedelta(days=1)).isoformat()
    _, previous_day, _ = load_day(preceding, cap)
    result = {obs.time.astimezone(timezone.utc): obs for obs in (*previous_day, *episode)}
    if len(result) != len(previous_day) + len(episode):
        raise ValueError("Duplicate seasonal-history timestamp")
    return result


def history_digest(history):
    digest = sha256()
    for t, obs in sorted(history.items()):
        digest.update(t.isoformat().encode())
        digest.update(np.asarray((obs.solar_kw, obs.load_kw, obs.buy_price,
                                  obs.sell_price), dtype=np.float64).tobytes())
    return digest.hexdigest()


class DecisionForecasts:
    """Cache past-only 12-hour and previous-day seasonal inputs by decision."""

    def __init__(self, config, responses, history):
        self.config = config
        self.responses = responses
        self.seasonal = SeasonalTailForecaster(history)
        self.transitions = TailTransitionCache(config, energy_grid(config))
        self.main_cache = {}
        self.tail_cache = {}

    def main(self, view):
        t = view.time.astimezone(timezone.utc)
        if t not in self.main_cache:
            provider = PriceForecastProvider(self.responses)
            forecast = provider.forecast(view, self.config, MAIN_STEPS)
            if provider.fallbacks or len(forecast) != MAIN_STEPS:
                raise ValueError("Frozen hybrid forecast is missing or stale")
            self.main_cache[t] = forecast
        return self.main_cache[t]

    def tail(self, view):
        t = view.time.astimezone(timezone.utc)
        if t not in self.tail_cache:
            observations = self.seasonal.forecast(view, self.config)
            value = continuation_value(observations, self.config, self.transitions)
            secant = secant_linear_terminal(value, self.config)
            self.tail_cache[t] = (observations, value, secant)
        return self.tail_cache[t]


def _extra_import_metrics(metrics, rows, config):
    result = dict(metrics)
    hold_above = displaced = 0.0
    for i, (obs, info, _) in enumerate(rows):
        start_energy = (config.initial_soc * config.capacity_kwh if i == 0 else
                        rows[i-1][1]["soc"] * config.capacity_kwh)
        if (abs(info["power_kw"]) < 1e-9 and
                start_energy > config.reserve * config.capacity_kwh + 1e-8):
            hold_above += info["import_kwh"]
            _, alternative = battery_transition(config, start_energy, obs,
                                                -config.discharge_kw)
            displaced += max(0.0, info["import_kwh"] - alternative["import_kwh"])
    result["import_holding_above_reserve_kwh"] = hold_above
    result["physically_displaceable_hold_import_kwh"] = displaced
    return result


def _trace_extra_from_saved(entry, episode, config):
    """Add the two new diagnostics to an immutable previously saved policy."""
    trace = entry["trace"]
    if len(trace) != len(episode):
        raise ValueError("Saved baseline trace length changed")
    held = displaced = 0.0
    for i, obs in enumerate(episode):
        start_energy = (config.initial_soc * config.capacity_kwh if i == 0 else
                        trace[i-1]["soc"] * config.capacity_kwh)
        if abs(trace[i]["action_kw"]) < 1e-9 and start_energy > config.reserve * config.capacity_kwh + 1e-8:
            _, holding = battery_transition(config, start_energy, obs, 0.0)
            _, discharging = battery_transition(config, start_energy, obs,
                                                -config.discharge_kw)
            held += holding["import_kwh"]
            displaced += max(0.0, holding["import_kwh"] - discharging["import_kwh"])
    metrics = dict(entry["metrics"])
    metrics["import_holding_above_reserve_kwh"] = held
    metrics["physically_displaceable_hold_import_kwh"] = displaced
    return {"metrics": metrics, "trace": trace, "source": "previous_verified_checkpoint"}


def run_new_policy(config, previous, episode, original_spot, forecasts, name):
    valuation_trace = []
    requests = []

    def controller(view, c, index):
        main = forecasts.main(view)
        if name == "dynamic_linear":
            value = dynamic_linear_terminal(main, c)
            marginal = value.marginal_aud_per_deliverable_kwh
            record = {"marginal_aud_per_deliverable_kwh": marginal,
                      "value_at_current_energy_aud": value(view.soc * c.capacity_kwh)}
        elif name in ("continuation", "tail_secant"):
            _, table, secant = forecasts.tail(view)
            value = table if name == "continuation" else secant
            grid = table.grid_kwh
            bin_index = min(max(int((view.soc * c.capacity_kwh - grid[0]) / ENERGY_BIN_KWH), 0),
                            len(grid) - 2)
            local_marginal = table.marginal_per_deliverable_kwh(c.eta_discharge)[bin_index]
            record = {"marginal_aud_per_deliverable_kwh": local_marginal if name == "continuation"
                      else secant.marginal_aud_per_deliverable_kwh,
                      "local_continuation_marginal_aud_per_deliverable_kwh": local_marginal,
                      "secant_marginal_aud_per_deliverable_kwh": secant.marginal_aud_per_deliverable_kwh,
                      "value_at_current_energy_aud": value(view.soc * c.capacity_kwh)}
        else:
            raise ValueError(name)
        request = forecast_action(view, c, StaticForecast(main), MAIN_STEPS,
                                  DEFAULT_ENERGY_BIN_KWH,
                                  FAR_END_VALUE_AUD_PER_AC_KWH,
                                  terminal_value_fn=value)
        record["decision_utc"] = view.time.astimezone(timezone.utc).isoformat()
        valuation_trace.append(record)
        requests.append(request)
        return request

    metrics, rows = run_episode(config, episode, controller,
                                EVALUATION_TERMINAL_VALUE, previous)
    return {"metrics": _enrich(_extra_import_metrics(metrics, rows, config), rows,
                                original_spot, config),
            "trace": _trace(rows, config), "valuation_trace": valuation_trace,
            "requested_actions_kw": requests, "source": "computed"}


def _rule_result(config, previous, episode, original_spot, policy):
    metrics, rows = run_episode(config, episode, lambda view, c, i: policy(view, c),
                                EVALUATION_TERMINAL_VALUE, previous)
    return {"metrics": _enrich(_extra_import_metrics(metrics, rows, config), rows,
                                original_spot, config), "trace": _trace(rows, config),
            "source": "computed_decision_time_rule"}


def _best_tuning(checkpoint):
    scores = {policy: sum(checkpoint["tuning"][w][policy]["metrics"]["adjusted_reward"]
                          for w in TUNE_WINDOWS) for policy in MAIN_POLICIES}
    maximum = max(scores.values())
    tied = [p for p in MAIN_POLICIES if scores[p] >= maximum - .01]
    selected = min(tied, key=lambda p: (sum(
        checkpoint["tuning"][w][p]["metrics"]["throughput_kwh"] for w in TUNE_WINDOWS),
        MAIN_POLICIES.index(p)))
    return {"selected": selected, "sum_adjusted_aud": scores,
            "rule": "max three equal-length tuning-window adjusted AUD; within $0.01 lower throughput"}


def _prepare():
    config, points, episodes, responses, original, prior_meta = prepare_bottleneck()
    del points
    bottleneck = json.loads(BOTTLENECK_RESULT.read_text(encoding="utf-8"))
    if bottleneck["metadata"] != prior_meta:
        raise ValueError("Bottleneck checkpoint inputs changed")
    if bottleneck["frozen_selection"]["terminal_only"]["selected"] != FAR_END_VALUE_AUD_PER_AC_KWH:
        raise ValueError("Previously tuning-selected $0.15 value changed")
    histories = {}
    for scenario, day in episodes:
        cap = CAP if scenario == "capped" else None
        histories[(scenario, day)] = completed_history(day, episodes[(scenario, day)][1], cap)
    meta = {"schema_version": 1,
            "spec_sha256": sha256(SPEC.read_bytes()).hexdigest(),
            "bottleneck_sha256": sha256(BOTTLENECK_RESULT.read_bytes()).hexdigest(),
            "bottleneck_metadata": prior_meta,
            "history_sha256": {f"{s}:{d}": history_digest(h)
                               for (s, d), h in histories.items()},
            "main_steps": MAIN_STEPS, "tail_steps": TAIL_STEPS,
            "tail_source": "target UTC minus 24 hours, must precede decision",
            "terminal_grid_kwh": ENERGY_BIN_KWH,
            "far_end_value_aud_per_deliverable_kwh": FAR_END_VALUE_AUD_PER_AC_KWH,
            "evaluation_terminal_value_aud_per_kwh": EVALUATION_TERMINAL_VALUE,
            "policies": list(MAIN_POLICIES), "information_matched_control": "tail_secant",
            "held_out": "December 2025-February 2026 not accessed"}
    return config, episodes, responses, original, bottleneck, histories, meta


def _fixed_from_prior(config, episode, entry):
    result = _trace_extra_from_saved(entry, episode, config)
    m = result["metrics"]
    if abs(m["adjusted_reward"] - m["reward"] -
           (m["final_soc"] - config.initial_soc) * config.capacity_kwh *
           config.eta_discharge * EVALUATION_TERMINAL_VALUE) > 1e-7:
        raise ValueError("Fixed evaluator changed")
    return result


def _prior_entry(bottleneck, original, group, scenario, day, policy):
    if group == "original":
        key = f"{scenario}:{day}"
        if policy == "fixed_020":
            return bottleneck["terminal_original"][key]["0.20"]
        if policy == "fixed_015":
            return bottleneck["terminal_original"][key]["0.15"]
        return original["results"][scenario][day]["policies"][policy]
    if group == "tuning":
        return bottleneck["tuning_terminal"][day]["0.2" if policy == "fixed_020" else "0.15"]
    if group == "evaluation":
        return bottleneck["evaluation"][day]["original_12h_020" if policy == "fixed_020"
                                              else "selected_terminal_only" if policy == "fixed_015"
                                              else policy]
    raise ValueError(group)


def _save(checkpoint, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output, checkpoint)


def same_state_examples(config, episodes, responses, histories, checkpoint):
    """Compare all terminal rules at the original MPC's *same* starting SOC."""
    selected_times = {"2025-07-04": "08:05", "2025-09-20": "18:45",
                      "2025-11-26": "19:00"}
    result = {}
    for scenario in ("observed", "capped"):
        for day, clock in selected_times.items():
            key = f"{scenario}:{day}"
            previous, episode, _ = episodes[(scenario, day)]
            index = next(i for i, obs in enumerate(episode)
                         if obs.time.strftime("%H:%M") == clock)
            obs = episode[index]
            trace = checkpoint["original"][key]["fixed_020"]["trace"]
            energy = (config.initial_soc if index == 0 else trace[index-1]["soc"]) * config.capacity_kwh
            view = decision_view(obs.time, energy / config.capacity_kwh,
                                 previous if index == 0 else episode[index-1], config)
            forecasts = DecisionForecasts(config, responses[(scenario, day)], histories[(scenario, day)])
            main = forecasts.main(view)
            tail, table, secant = forecasts.tail(view)
            dynamic = dynamic_linear_terminal(main, config)
            cases = {
                "fixed_020": (main, None, .20),
                "fixed_015": (main, None, .15),
                "dynamic_linear": (main, dynamic, .15),
                "continuation": (main, table, .15),
                "tail_secant": (main, secant, .15),
                "direct_18h": (main + tail, None, .15),
            }
            actions = {}
            for name, (forecast, value_fn, scalar) in cases.items():
                request = forecast_action(view, config, StaticForecast(forecast), len(forecast),
                                          DEFAULT_ENERGY_BIN_KWH, scalar,
                                          terminal_value_fn=value_fn)
                _, info = battery_transition(config, energy, obs, request)
                actions[name] = {"requested_kw": request, "executed_kw": info["power_kw"],
                                 "immediate_realised_net_aud": info["reward"],
                                 "immediate_import_kwh": info["import_kwh"]}
            if abs(actions["fixed_020"]["executed_kw"] - trace[index]["action_kw"]) > 1e-7:
                raise ValueError("Same-state fixed $0.20 action differs from frozen baseline")
            result[key] = {"decision_local": obs.time.isoformat(), "soc_before": energy/config.capacity_kwh,
                           "forecast_final_hour_linear_aud_per_deliverable_kwh":
                           dynamic.marginal_aud_per_deliverable_kwh,
                           "continuation_secant_aud_per_deliverable_kwh":
                           secant.marginal_aud_per_deliverable_kwh,
                           "continuation_value_at_current_aud": table(energy),
                           "continuation_grid_kwh": table.grid_kwh,
                           "continuation_values_aud": table.values_aud,
                           "actions": actions,
                           "direct_18h_matches_continuation_first_action":
                           abs(actions["direct_18h"]["executed_kw"] -
                               actions["continuation"]["executed_kw"]) < 1e-7}
    return result


def run(output=RESULT, stage="all", smoke_decisions=0):
    config, episodes, responses, original, bottleneck, histories, meta = _prepare()
    if smoke_decisions:
        prior, episode, spot = episodes[("observed", DAYS[0])]
        forecasts = DecisionForecasts(config, responses[("observed", DAYS[0])],
                                      histories[("observed", DAYS[0])])
        values = {}
        for name in NEW_POLICIES:
            start = perf_counter()
            entry = run_new_policy(config, prior, episode[:smoke_decisions],
                                   spot[:smoke_decisions], forecasts, name)
            values[name] = {"adjusted_reward": entry["metrics"]["adjusted_reward"],
                            "runtime_s": perf_counter() - start,
                            "tail_tables": len(forecasts.transitions.tables)}
        print(json.dumps(values, indent=2), flush=True)
        return values
    if output.exists():
        checkpoint = json.loads(output.read_text(encoding="utf-8"))
        if checkpoint["metadata"] != meta:
            raise ValueError("Saved dynamic-terminal checkpoint belongs to different inputs")
    else:
        checkpoint = {"metadata": meta, "original": {}, "tuning": {},
                      "frozen_selection": {}, "evaluation": {},
                      "same_state": {}, "runtime_s": 0.0}
        _save(checkpoint, output)
    overall_start = perf_counter()
    groups = []
    if stage in ("original", "all"):
        groups += [("original", scenario, day) for scenario in ("observed", "capped")
                   for day in DAYS]
    if stage in ("tuning", "all"):
        groups += [("tuning", "observed", day) for day in TUNE_WINDOWS]
    if stage == "evaluation":
        if not checkpoint["frozen_selection"]:
            raise ValueError("Tune and freeze the four-method choice before evaluation")
        groups += [("evaluation", "observed", day) for day in EVALUATE_WINDOWS]
    for group, scenario, day in groups:
        key = f"{scenario}:{day}" if group == "original" else day
        checkpoint[group].setdefault(key, {})
        prior, episode, spot = episodes[(scenario, day)]
        forecasts = DecisionForecasts(config, responses[(scenario, day)],
                                      histories[(scenario, day)])
        for name in (*MAIN_POLICIES, "tail_secant", "decision_threshold", "decision_self"):
            if name in checkpoint[group][key]:
                continue
            if name in ("fixed_020", "fixed_015"):
                entry = _fixed_from_prior(config, episode, _prior_entry(
                    bottleneck, original, group, scenario, day, name))
            elif group != "tuning" and name in ("decision_threshold", "decision_self"):
                entry = _fixed_from_prior(config, episode, _prior_entry(
                    bottleneck, original, group, scenario, day, name))
            elif name in ("decision_threshold", "decision_self"):
                policy = (last_observed_threshold if name == "decision_threshold"
                          else last_observed_self_consumption)
                entry = _rule_result(config, prior, episode, spot, policy)
            else:
                entry = run_new_policy(config, prior, episode, spot, forecasts, name)
            checkpoint[group][key][name] = entry
            _save(checkpoint, output)
            print(group, key, name, round(entry["metrics"]["adjusted_reward"], 6), flush=True)
    if stage in ("tuning", "all") and not checkpoint["frozen_selection"]:
        checkpoint["frozen_selection"] = _best_tuning(checkpoint)
        _save(checkpoint, output)
        print("frozen tuning selection", checkpoint["frozen_selection"], flush=True)
    if stage == "all":
        # Evaluation is a separate stage so its data cannot affect selection.
        for day in EVALUATE_WINDOWS:
            key = day
            checkpoint["evaluation"].setdefault(key, {})
            prior, episode, spot = episodes[("observed", day)]
            forecasts = DecisionForecasts(config, responses[("observed", day)],
                                          histories[("observed", day)])
            for name in (*MAIN_POLICIES, "tail_secant", "decision_threshold", "decision_self"):
                if name in checkpoint["evaluation"][key]:
                    continue
                if name in ("fixed_020", "fixed_015", "decision_threshold", "decision_self"):
                    entry = _fixed_from_prior(config, episode, _prior_entry(
                        bottleneck, original, "evaluation", "observed", day, name))
                else:
                    entry = run_new_policy(config, prior, episode, spot, forecasts, name)
                checkpoint["evaluation"][key][name] = entry
                _save(checkpoint, output)
                print("evaluation", key, name,
                      round(entry["metrics"]["adjusted_reward"], 6), flush=True)
    if stage in ("original", "all") and not checkpoint["same_state"]:
        checkpoint["same_state"] = same_state_examples(
            config, episodes, responses, histories, checkpoint)
        _save(checkpoint, output)
        print("same-state examples", len(checkpoint["same_state"]), flush=True)
    checkpoint["runtime_s"] += perf_counter() - overall_start
    _save(checkpoint, output)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("original", "tuning", "evaluation", "all"),
                        default="all")
    parser.add_argument("--smoke-decisions", type=int, default=0)
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    run(args.output, args.stage, args.smoke_decisions)


if __name__ == "__main__":
    main()
