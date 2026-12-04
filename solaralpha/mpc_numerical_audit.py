"""Bounded, offline MPC forward/backward numerical diagnostic; no controller changes."""

from dataclasses import dataclass, replace
from datetime import timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from solaralpha.decision_time import decision_view
from solaralpha.dynamic_terminal_experiment import (
    RESULT as DYNAMIC_RESULT, DecisionForecasts, _prepare,
)
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_agent import forecast_action
from solaralpha.perfect_foresight import optimize_episode
from solaralpha.solar_sim import battery_transition
from solaralpha.terminal_valuation import (
    TailTransitionCache, continuation_value, energy_grid,
)


RESULT = ROOT / "data/derived/solar_forecast_v1/mpc_numerical_audit.json"
SPACING = (.25, .125, .05)
FAR_VALUE = .15


@dataclass(slots=True)
class Node:
    energy: float
    reward: float
    first_request: float
    parent: object
    request: float


def trace_plan(config, initial_energy, forecast, spacing, terminal, *,
               normalization=0.0, pruning="original", first_filter=None,
               extra_requests=()):
    """Mirror the existing forward recurrence, retaining backpointers for audit."""
    if pruning not in ("original", "reward_only", "top2"):
        raise ValueError(pruning)
    start = perf_counter()
    weight = config.eta_discharge * FAR_VALUE
    def terminal_score(e):
        return weight * e if terminal is None else terminal(e)
    initial = Node(initial_energy, 0.0, 0.0, None, 0.0)
    states = {round(initial_energy / spacing): [initial]}
    collisions = replacements = discarded = 0
    for step, obs in enumerate(forecast):
        next_states = {}
        requests = tuple(dict.fromkeys((0.0, obs.solar_kw - obs.load_kw,
                                        -config.discharge_kw, config.charge_kw,
                                        *extra_requests)))
        for group in states.values():
            for old in group:
                for request in requests:
                    if step == 0 and first_filter is not None and request != first_filter:
                        continue
                    energy, info = battery_transition(config, old.energy, obs, request)
                    score = old.reward + info["reward"]
                    first = request if step == 0 else old.first_request
                    key = round(energy / spacing)
                    candidate = Node(energy, score, first, old, request)
                    group_next = next_states.setdefault(key, [])
                    if group_next:
                        collisions += 1
                    rank = (score if pruning == "reward_only" else
                            score + terminal_score(energy))
                    if pruning != "top2":
                        if not group_next or rank > (group_next[0].reward if pruning == "reward_only"
                                                      else group_next[0].reward + terminal_score(group_next[0].energy)) + 1e-12:
                            if group_next:
                                replacements += 1
                            group_next[:] = [candidate]
                        else:
                            discarded += 1
                    else:
                        # Keep two distinct exact-energy survivors in each bin.
                        duplicate = next((i for i, node in enumerate(group_next)
                                          if abs(node.energy - energy) < 1e-10), None)
                        if duplicate is not None:
                            prior = group_next[duplicate]
                            if rank > prior.reward + terminal_score(prior.energy) + 1e-12:
                                group_next[duplicate] = candidate
                                replacements += 1
                            else:
                                discarded += 1
                        else:
                            group_next.append(candidate)
                            group_next.sort(key=lambda node: node.reward + terminal_score(node.energy),
                                            reverse=True)
                            if len(group_next) > 2:
                                group_next.pop()
                                discarded += 1
        states = next_states
        if not states:
            raise ValueError("No feasible planning state")
    best = max((node for group in states.values() for node in group),
               key=lambda node: node.reward + terminal_score(node.energy))
    path = []
    node = best
    while node.parent is not None:
        path.append(node.request)
        node = node.parent
    path.reverse()
    _, executed = battery_transition(config, initial_energy, forecast[0], path[0])
    objective = best.reward + terminal_score(best.energy) - normalization
    return {"requested_kw": path[0], "executed_kw": executed["power_kw"],
            "predicted_objective_normalized_aud": objective,
            "predicted_interval_reward_aud": best.reward,
            "planned_terminal_soc": best.energy / config.capacity_kwh,
            "terminal_after_steps": len(forecast), "runtime_s": perf_counter()-start,
            "collisions": collisions, "replacements": replacements,
            "discarded": discarded, "surviving_bins": len(states),
            "surviving_states": sum(len(v) for v in states.values()),
            "action_path_kw": path}


def audit_case(config, view, main, tail, *, milp=False):
    forecasts = main + tail
    initial_energy = view.soc * config.capacity_kwh
    output = {"decision_utc": view.time.astimezone(timezone.utc).isoformat(),
              "starting_soc": view.soc, "resolutions": {}}
    for spacing in SPACING:
        cache = TailTransitionCache(config, energy_grid(config, spacing))
        value, reserve_constant = continuation_value(
            tail, config, cache, grid_spacing=spacing, return_reserve_value=True)
        key = str(spacing)
        methods = {}
        methods["direct_18h"] = trace_plan(config, initial_energy, forecasts, spacing,
                                             None, normalization=reserve_constant)
        methods["continuation_12h"] = trace_plan(config, initial_energy, main, spacing, value)
        # Verify diagnostic recurrence reproduces the untouched controller.
        from solaralpha.dynamic_terminal_experiment import StaticForecast
        for name, sequence, terminal in (("direct_18h", forecasts, None),
                                         ("continuation_12h", main, value)):
            original = forecast_action(view, config, StaticForecast(sequence), len(sequence),
                                       spacing, FAR_VALUE, terminal_value_fn=terminal)
            if abs(original - methods[name]["requested_kw"]) > 1e-9:
                raise ValueError(f"Instrumented {name} differs from existing MPC")
        if spacing == .25:
            for name, sequence, terminal, norm in (
                    ("direct_18h", forecasts, None, reserve_constant),
                    ("continuation_12h", main, value, 0.0)):
                current = methods[name]
                requests = tuple(dict.fromkeys((0.0, sequence[0].solar_kw-sequence[0].load_kw,
                                                -config.discharge_kw, config.charge_kw)))
                forced = {str(request): trace_plan(config, initial_energy, sequence,
                                                   spacing, terminal, normalization=norm,
                                                   first_filter=request)["predicted_objective_normalized_aud"]
                          for request in requests}
                current["forced_first_objectives_aud"] = forced
                current["next_best_first_gap_aud"] = current["predicted_objective_normalized_aud"] - max(
                    score for request, score in forced.items()
                    if abs(float(request)-current["requested_kw"]) > 1e-9)
                current["reward_only_pruning"] = trace_plan(
                    config, initial_energy, sequence, spacing, terminal,
                    normalization=norm, pruning="reward_only")
                current["two_survivors_per_bin"] = trace_plan(
                    config, initial_energy, sequence, spacing, terminal,
                    normalization=norm, pruning="top2")
        output["resolutions"][key] = {
            "tail_value_at_reserve_aud": reserve_constant,
            "direct_18h": methods["direct_18h"],
            "continuation_12h": methods["continuation_12h"],
            "objective_difference_aud": (methods["direct_18h"]["predicted_objective_normalized_aud"] -
                                         methods["continuation_12h"]["predicted_objective_normalized_aud"])}
    if milp:
        solution = optimize_episode(replace(config, initial_soc=view.soc), forecasts,
                                    terminal_value_per_kwh=FAR_VALUE,
                                    time_limit_s=120)
        reserve_constant = output["resolutions"]["0.25"]["tail_value_at_reserve_aud"]
        output["continuous_milp"] = {
            "status": solution.status, "gap": solution.relative_gap,
            "objective_normalized_aud": (solution.objective +
                initial_energy * config.eta_discharge * FAR_VALUE - reserve_constant),
            "objective_bound_normalized_aud": (solution.objective_bound +
                initial_energy * config.eta_discharge * FAR_VALUE - reserve_constant),
            "requested_kw": solution.actions_kw[0],
            "executed_kw": solution.rows[0][1]["power_kw"],
            "terminal_soc": solution.metrics["final_soc"],
            "runtime_s": solution.total_runtime_s,
            "replay_agrees": solution.replay_agrees,
            "proven_optimal": solution.proven_optimal}
    return output


def main():
    config, episodes, responses, _, _, histories, _ = _prepare()
    frozen = json.loads(DYNAMIC_RESULT.read_text(encoding="utf-8"))
    cases = {}
    selected = {"2025-07-04": "08:05", "2025-09-20": "18:45",
                "2025-11-26": "19:00"}
    for scenario in ("observed", "capped"):
        for day, clock in selected.items():
            previous, episode, _ = episodes[(scenario, day)]
            i = next(i for i, obs in enumerate(episode)
                     if obs.time.strftime("%H:%M") == clock)
            soc = frozen["same_state"][f"{scenario}:{day}"]["soc_before"]
            view = decision_view(episode[i].time, soc,
                                 previous if i == 0 else episode[i-1], config)
            provider = DecisionForecasts(config, responses[(scenario, day)],
                                         histories[(scenario, day)])
            main_forecast = provider.main(view)
            tail, _, _ = provider.tail(view)
            cases[f"{scenario}:{day}"] = audit_case(
                config, view, main_forecast, tail,
                milp=(scenario, day) in (("observed", "2025-09-20"),
                                         ("capped", "2025-11-26")))
            print(scenario, day, "audit complete", flush=True)
            _write_json_atomic(RESULT, {"cases": cases, "source_sha256":
                               sha256(DYNAMIC_RESULT.read_bytes()).hexdigest()})
    print("Wrote", RESULT)


if __name__ == "__main__":
    main()
