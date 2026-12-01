"""Offline forecast-input ablations and separate MPC sensitivity diagnostics.

Run: python -m solaralpha.mpc_bottleneck
The oracle provider in this module alone can inspect future episode values.
Saved ML responses and ordinary MPC providers remain future-data blind.
"""

import argparse
from dataclasses import dataclass
from datetime import date, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.decision_time import last_observed_self_consumption, last_observed_threshold
from solaralpha.forecast_mpc_experiment import (
    CAP, DAYS, EVALUATION_TERMINAL_VALUE, HORIZON, INTERNAL_TERMINAL_VALUE,
    PriceForecastProvider, _enrich, _trace, build_requests, frozen_hybrid_choices,
    load_day, verify_frozen_observed_features,
)
from solaralpha.forecasting import persistence_forecast
from solaralpha.historical_pipeline import ROOT, STEP, _write_json_atomic
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.price_forecasting.features import load_training_validation_points
from solaralpha.price_forecasting.full_horizon_interface import FullHorizonForecaster, assemble_response
from solaralpha.solar_sim import Config, Observation
from solaralpha.terminal_sensitivity import episode_hash


TUNE_WINDOWS = ("2025-02-10", "2025-02-20", "2025-05-21")
EVALUATE_WINDOWS = ("2025-08-08", "2025-10-11")
ORIGINAL_RESULT = ROOT / "data/derived/forecast_mpc_v1/results.json"
RESULT = ROOT / "data/derived/mpc_bottleneck_v1/results.json"
DIRECTORY = ROOT / "data/models/price_full_horizon_v1"
TERMINAL_VALUES = (0.00, 0.05, 0.10, 0.15, 0.20)
HORIZON_HOURS = (1, 3, 6, 12)
ABLATIONS = ("ml_all_persistence", "oracle_price", "oracle_solar", "oracle_load",
             "oracle_solar_load", "oracle_all")


def day_pair(start_day):
    return start_day, (date.fromisoformat(start_day) + timedelta(days=1)).isoformat()


def load_window(start_day, *, cap=None):
    """Concatenate two complete Sydney days with one common initial SOC."""
    first, second = day_pair(start_day)
    previous, first_episode, first_spot = load_day(first, cap)
    previous_second, second_episode, second_spot = load_day(second, cap)
    if first_episode[-1] != previous_second or first_episode[-1].time + STEP != second_episode[0].time:
        raise ValueError("Contiguous window or prior completed reading changed")
    return previous, first_episode + second_episode, np.concatenate((first_spot, second_spot))


def requests_for_window(requests_by_day, start_day):
    a, b = day_pair(start_day)
    result = requests_by_day[a] + requests_by_day[b]
    if len(result) != 576 or any(result[i].decision_start_utc -
                                 result[i-1].decision_start_utc != STEP for i in range(1, len(result))):
        raise ValueError("Two-day forecast origins are not contiguous")
    return result


def archive_responses(points, requests_by_day):
    """Load saved ML predictions only; never read archive actual/label arrays."""
    first = points[0].time_utc
    output = {}
    for part, filename in (("tune", "tune_comparison.npz"),
                           ("evaluate", "evaluate_comparison.npz")):
        wanted = {day: requests for day, requests in requests_by_day.items()
                  if (day < "2025-07-01") == (part == "tune")}
        if not wanted:
            continue
        with np.load(DIRECTORY / filename) as saved:
            indices = saved["origin_point_indices"]
            predictions = saved["hybrid_tuned"]
            if predictions.shape != (len(indices), HORIZON) or np.any(np.diff(indices) <= 0):
                raise ValueError("Frozen hybrid prediction archive changed")
            for day, requests in wanted.items():
                responses = {}
                for request in requests:
                    index = int((request.decision_start_utc - first) / STEP)
                    pos = int(np.searchsorted(indices, index))
                    if pos >= len(indices) or indices[pos] != index:
                        raise ValueError(f"Missing frozen hybrid forecast for {day}")
                    response = assemble_response(request, "hybrid_tuned", predictions[pos])
                    if not response.input_valid:
                        raise ValueError("Frozen hybrid input is stale")
                    responses[request.decision_start_utc] = response
                output[day] = responses
    return output


def inferred_capped_responses(requests_by_day, observed_by_day):
    """Reuse unchanged cap cases; infer changed historical features afresh."""
    output = {}
    changed = []
    for day in DAYS:
        capped = requests_by_day[day]
        original = observed_by_day[day][0]
        old_previous, old_episode, _ = load_day(day)
        new_previous, new_episode, _ = load_day(day, CAP)
        unchanged = (old_previous == new_previous and old_episode == new_episode and
                     all(np.array_equal(a.feature_history, b.feature_history)
                         for a, b in zip(capped, original)))
        if unchanged:
            output[day] = observed_by_day[day][1]
        else:
            changed.append(day)
    if changed:
        model = FullHorizonForecaster("hybrid_tuned")
        for day in changed:
            responses = {}
            for request in requests_by_day[day]:
                response = model.forecast(request)
                if not response.input_valid:
                    raise ValueError("Capped historical input is stale")
                responses[request.decision_start_utc] = response
            output[day] = responses
    return output, changed


def _response_digest(responses):
    digest = sha256()
    for instant, response in sorted(responses.items()):
        digest.update(instant.isoformat().encode())
        digest.update(np.asarray(response.predicted_wholesale_aud_per_kwh,
                                 dtype=np.float32).tobytes())
    return digest.hexdigest()


def _validate_original_reference(config, original, day, scenario, previous, episode, responses):
    """Replay recorded executed actions to check a reused baseline exactly."""
    entry = original["results"][scenario][day]["policies"]["hybrid_tuned"]
    if len(entry["trace"]) != len(episode) or len(responses) != len(episode):
        raise ValueError("Original trace/forecast length changed")
    stored_spot = original["results"][scenario][day]["market"]["settlement_wholesale_aud_per_kwh"]
    if any(abs(obs.buy_price - 0.17 - spot) > 1e-9 for obs, spot in zip(episode, stored_spot)):
        raise ValueError("Original settlement episode differs")
    recorded_h0 = original["results"][scenario][day]["forecast_h0"]["hybrid_tuned"]
    if any(abs(responses[obs.time.astimezone(timezone.utc)]
               .predicted_wholesale_aud_per_kwh[0] - value) > 1e-5
           for obs, value in zip(episode, recorded_h0)):
        raise ValueError("Frozen hybrid predictions differ from original run")
    actions = [point["action_kw"] for point in entry["trace"]]
    metrics, rows = run_episode(config, episode, lambda view, c, i: actions[i],
                                EVALUATION_TERMINAL_VALUE, previous)
    for key in ("reward", "adjusted_reward", "cash_flow", "import_kwh", "export_kwh",
                "wear", "throughput_kwh", "final_soc", "min_soc"):
        if abs(metrics[key] - entry["metrics"][key]) > 1e-7:
            raise ValueError(f"Original financial baseline differs: {scenario} {day} {key}")
    if any(abs(info["soc"] - entry["trace"][i]["soc"]) > 1e-8
           for i, (_, info, _) in enumerate(rows)):
        raise ValueError("Original battery trace differs")
    return entry


@dataclass(frozen=True)
class OracleInputs:
    price: bool = False
    solar: bool = False
    load: bool = False


CASE_INPUTS = {
    "ml_all_persistence": OracleInputs(),
    "oracle_price": OracleInputs(price=True),
    "oracle_solar": OracleInputs(solar=True),
    "oracle_load": OracleInputs(load=True),
    "oracle_solar_load": OracleInputs(solar=True, load=True),
    "oracle_all": OracleInputs(price=True, solar=True, load=True),
}


class OfflineAblationForecaster:
    """Future observations exist only in this non-deployable provider."""

    def __init__(self, episode, decision_index, ml_response, oracle: OracleInputs):
        self.episode = episode
        self.index = decision_index
        self.ml_response = ml_response
        self.oracle = oracle

    def forecast(self, view, config, horizon):
        baseline = persistence_forecast(view, config, horizon)
        if not baseline:
            return []
        if self.ml_response is None or not self.ml_response.input_valid:
            raise ValueError("Frozen ML price response is missing or stale")
        ml = PriceForecastProvider({view.time.astimezone(timezone.utc): self.ml_response})
        ml_forecast = ml.forecast(view, config, horizon)
        if ml.fallbacks:
            raise ValueError("Frozen ML price response failed validation")
        result = []
        for offset, predicted in enumerate(ml_forecast):
            future_index = self.index + offset
            actual = self.episode[future_index] if future_index < len(self.episode) else None
            if actual is not None and actual.time != predicted.time:
                raise ValueError("Oracle future interval is misaligned")
            result.append(Observation(
                predicted.time,
                actual.solar_kw if actual is not None and self.oracle.solar else predicted.solar_kw,
                actual.load_kw if actual is not None and self.oracle.load else predicted.load_kw,
                actual.buy_price if actual is not None and self.oracle.price else predicted.buy_price,
                actual.sell_price if actual is not None and self.oracle.price else predicted.sell_price,
            ))
        return result


def run_policy(config, episode, previous, original_spot, responses, *,
               oracle=OracleInputs(), horizon=HORIZON,
               internal_value=INTERNAL_TERMINAL_VALUE):
    requests = []
    def controller(view, c, index):
        if oracle == OracleInputs():
            provider = PriceForecastProvider(responses)
        else:
            provider = OfflineAblationForecaster(
                episode, index, responses.get(view.time.astimezone(timezone.utc)), oracle)
        requested = forecast_action(view, c, provider, horizon,
                                    DEFAULT_ENERGY_BIN_KWH, internal_value)
        if isinstance(provider, PriceForecastProvider) and provider.fallbacks:
            raise ValueError("A frozen ML forecast unexpectedly fell back to persistence")
        requests.append(requested)
        return requested
    metrics, rows = run_episode(config, episode, controller,
                                EVALUATION_TERMINAL_VALUE, previous)
    return {"metrics": _enrich(metrics, rows, original_spot, config),
            "trace": _trace(rows, config), "requested_actions_kw": requests,
            "horizon_steps": horizon, "internal_terminal_value_aud_per_kwh": internal_value,
            "oracle_inputs": {"price": oracle.price, "solar": oracle.solar, "load": oracle.load}}


def _rule_result(config, episode, previous, original_spot, policy):
    metrics, rows = run_episode(config, episode,
                                lambda view, c, i: policy(view, c),
                                EVALUATION_TERMINAL_VALUE, previous)
    return {"metrics": _enrich(metrics, rows, original_spot, config),
            "trace": _trace(rows, config)}


def _save(checkpoint, path=RESULT):
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path, checkpoint)


def _metric(entry, key="adjusted_reward"):
    return entry["metrics"][key]


def _best_tuning(entries, values):
    """Freeze a one-dimensional choice using tuning reward only."""
    scores = {str(v): sum(_metric(entries[window][str(v)]) for window in TUNE_WINDOWS)
              for v in values}
    maximum = max(scores.values())
    tied = [v for v in values if scores[str(v)] >= maximum - 0.01]
    best = min(tied, key=lambda v: (
        sum(_metric(entries[w][str(v)], "throughput_kwh") for w in TUNE_WINDOWS), v))
    return {"selected": best, "sum_adjusted_aud": scores,
            "selection_rule": "maximum three-window adjusted AUD; within one cent lower throughput"}


def _prepare():
    config = Config()
    points = load_training_validation_points()
    all_days = list(DAYS)
    for start in (*TUNE_WINDOWS, *EVALUATE_WINDOWS):
        all_days.extend(day_pair(start))
    all_days = tuple(dict.fromkeys(all_days))
    observed_requests, samples = build_requests(points, all_days)
    verify_frozen_observed_features(samples)
    for start in (*TUNE_WINDOWS, *EVALUATE_WINDOWS):
        requests_for_window(observed_requests, start)
    observed = archive_responses(points, observed_requests)
    capped_requests, _ = build_requests(points, DAYS, CAP)
    capped, changed = inferred_capped_responses(
        capped_requests, {day: (observed_requests[day], observed[day]) for day in DAYS})
    original = json.loads(ORIGINAL_RESULT.read_text(encoding="utf-8"))
    choices, selection_sha = frozen_hybrid_choices()
    if (tuple(original["design"]["days"]) != DAYS or
            original["design"]["hybrid_selection_sha256"] != selection_sha or
            tuple(choices["hybrid_tuned"][:3]) != ("persistence",) * 3):
        raise ValueError("Frozen financial baseline or selection differs")
    episodes = {}
    responses = {}
    for scenario in ("observed", "capped"):
        for day in DAYS:
            cap = CAP if scenario == "capped" else None
            previous, episode, spot = load_day(day, cap)
            selected = observed[day] if cap is None else capped[day]
            _validate_original_reference(config, original, day, scenario,
                                         previous, episode, selected)
            episodes[(scenario, day)] = (previous, episode, spot)
            responses[(scenario, day)] = selected
    capped_identical_days = [day for day in DAYS
                             if episodes[("observed", day)][0:2] ==
                             episodes[("capped", day)][0:2]
                             and np.array_equal(episodes[("observed", day)][2],
                                                episodes[("capped", day)][2])
                             and _response_digest(responses[("observed", day)]) ==
                             _response_digest(responses[("capped", day)])]
    for start in (*TUNE_WINDOWS, *EVALUATE_WINDOWS):
        previous, episode, spot = load_window(start)
        selected = {**observed[day_pair(start)[0]], **observed[day_pair(start)[1]]}
        episodes[("observed", start)] = (previous, episode, spot)
        responses[("observed", start)] = selected
    meta = {"schema_version": 1, "original_result_sha256": sha256(ORIGINAL_RESULT.read_bytes()).hexdigest(),
            "selection_sha256": selection_sha,
            "prediction_archives_sha256": {p: sha256((DIRECTORY / f"{p}_comparison.npz").read_bytes()).hexdigest()
                                           for p in ("tune", "evaluate")},
            "config_sha256": sha256(repr(config).encode()).hexdigest(),
            "episodes_sha256": {f"{s}:{d}": episode_hash(ep)
                                for (s, d), (_, ep, _) in episodes.items()},
            "responses_sha256": {f"{s}:{d}": _response_digest(r)
                                 for (s, d), r in responses.items()},
            "original_days": list(DAYS), "tuning_windows": list(TUNE_WINDOWS),
            "reused_evaluation_windows": list(EVALUATE_WINDOWS),
            "terminal_values": list(TERMINAL_VALUES), "horizon_hours": list(HORIZON_HOURS),
            "evaluation_terminal_value_aud_per_kwh": EVALUATION_TERMINAL_VALUE,
            "oracle_beyond_episode_price": "frozen_ml_price",
            "oracle_beyond_episode_solar_load": "latest_completed_persistence",
            "cap_aud_per_kwh": CAP, "capped_model_reinference_days": changed,
            "capped_identical_episode_and_forecast_days": capped_identical_days,
            "held_out": "December 2025-February 2026 not accessed"}
    return config, points, episodes, responses, original, meta


def run(output=RESULT, stage="all"):
    start = perf_counter()
    config, points, episodes, responses, original, meta = _prepare()
    del points  # Forecast responses and settlement episodes are sufficient after validation.
    if output.exists():
        checkpoint = json.loads(output.read_text(encoding="utf-8"))
        if checkpoint["metadata"] != meta:
            raise ValueError("Saved MPC diagnostic belongs to different inputs or design")
    else:
        checkpoint = {"metadata": meta, "ablation": {}, "terminal_original": {},
                      "horizon_original": {}, "tuning_terminal": {},
                      "tuning_horizon": {}, "frozen_selection": {},
                      "evaluation": {}, "diagnostics": {}, "runtime_s": 0.0}
        _save(checkpoint, output)
    if stage in ("ablation", "all"):
        for scenario in ("observed", "capped"):
            for day in DAYS:
                key = f"{scenario}:{day}"
                checkpoint["ablation"].setdefault(key, {})
                prior, episode, spot = episodes[(scenario, day)]
                ml = responses[(scenario, day)]
                for name in ABLATIONS:
                    if name in checkpoint["ablation"][key]:
                        continue
                    if name == "ml_all_persistence":
                        entry = original["results"][scenario][day]["policies"]["hybrid_tuned"]
                        result = {"metrics": entry["metrics"], "trace": entry["trace"],
                                  "source": "prior_replayed"}
                    elif (scenario == "capped" and
                          day in meta["capped_identical_episode_and_forecast_days"] and
                          name in checkpoint["ablation"].get(f"observed:{day}", {})):
                        result = dict(checkpoint["ablation"][f"observed:{day}"][name])
                        result["source"] = "identical_capped_episode_and_forecast"
                    else:
                        result = run_policy(config, episode, prior, spot, ml,
                                            oracle=CASE_INPUTS[name])
                        result["source"] = "computed_offline_oracle"
                    checkpoint["ablation"][key][name] = result
                    _save(checkpoint, output)
                    print("ablation", key, name, _metric(result), flush=True)
    if stage in ("terminal", "all"):
        for scenario in ("observed", "capped"):
            for day in DAYS:
                key = f"{scenario}:{day}"
                checkpoint["terminal_original"].setdefault(key, {})
                prior, episode, spot = episodes[(scenario, day)]
                for value in TERMINAL_VALUES:
                    label = f"{value:.2f}"
                    if label in checkpoint["terminal_original"][key]:
                        continue
                    if value == INTERNAL_TERMINAL_VALUE:
                        entry = original["results"][scenario][day]["policies"]["hybrid_tuned"]
                        result = {"metrics": entry["metrics"], "trace": entry["trace"],
                                  "source": "prior_replayed"}
                    elif (scenario == "capped" and
                          day in meta["capped_identical_episode_and_forecast_days"] and
                          label in checkpoint["terminal_original"].get(f"observed:{day}", {})):
                        result = dict(checkpoint["terminal_original"][f"observed:{day}"][label])
                        result["source"] = "identical_capped_episode_and_forecast"
                    else:
                        result = run_policy(config, episode, prior, spot,
                                            responses[(scenario, day)], internal_value=value)
                        result["source"] = "computed"
                    checkpoint["terminal_original"][key][label] = result
                    _save(checkpoint, output)
                    print("terminal", key, label, _metric(result), flush=True)
    if stage in ("horizon", "all"):
        for hours in HORIZON_HOURS:
            steps = hours * 12
            for scenario in ("observed", "capped"):
                for day in DAYS:
                    key = f"{scenario}:{day}"
                    checkpoint["horizon_original"].setdefault(key, {})
                    label = str(hours)
                    if label in checkpoint["horizon_original"][key]:
                        continue
                    prior, episode, spot = episodes[(scenario, day)]
                    if hours == 12:
                        entry = original["results"][scenario][day]["policies"]["hybrid_tuned"]
                        result = {"metrics": entry["metrics"], "trace": entry["trace"],
                                  "source": "prior_replayed"}
                    elif (scenario == "capped" and
                          day in meta["capped_identical_episode_and_forecast_days"] and
                          label in checkpoint["horizon_original"].get(f"observed:{day}", {})):
                        result = dict(checkpoint["horizon_original"][f"observed:{day}"][label])
                        result["source"] = "identical_capped_episode_and_forecast"
                    else:
                        result = run_policy(config, episode, prior, spot,
                                            responses[(scenario, day)], horizon=steps)
                        result["source"] = "computed"
                    checkpoint["horizon_original"][key][label] = result
                    _save(checkpoint, output)
                    print("horizon", key, label, _metric(result), flush=True)
    if stage in ("robustness", "all"):
        for start_day in TUNE_WINDOWS:
            prior, episode, spot = episodes[("observed", start_day)]
            ml = responses[("observed", start_day)]
            checkpoint["tuning_terminal"].setdefault(start_day, {})
            for value in TERMINAL_VALUES:
                label = str(value)
                if label not in checkpoint["tuning_terminal"][start_day]:
                    result = run_policy(config, episode, prior, spot, ml,
                                        internal_value=value)
                    checkpoint["tuning_terminal"][start_day][label] = result
                    _save(checkpoint, output)
                    print("tuning terminal", start_day, label, _metric(result), flush=True)
            checkpoint["tuning_horizon"].setdefault(start_day, {})
            for hours in HORIZON_HOURS:
                label = str(hours)
                if label not in checkpoint["tuning_horizon"][start_day]:
                    if hours == 12:
                        result = checkpoint["tuning_terminal"][start_day][str(INTERNAL_TERMINAL_VALUE)]
                    else:
                        result = run_policy(config, episode, prior, spot, ml,
                                            horizon=hours * 12)
                    checkpoint["tuning_horizon"][start_day][label] = result
                    _save(checkpoint, output)
                    print("tuning horizon", start_day, label, _metric(result), flush=True)
        if not checkpoint["frozen_selection"]:
            checkpoint["frozen_selection"] = {
                "terminal_only": _best_tuning(checkpoint["tuning_terminal"], TERMINAL_VALUES),
                "horizon_only": _best_tuning(checkpoint["tuning_horizon"], HORIZON_HOURS)}
            _save(checkpoint, output)
            print("frozen selection", checkpoint["frozen_selection"], flush=True)
        for start_day in EVALUATE_WINDOWS:
            prior, episode, spot = episodes[("observed", start_day)]
            ml = responses[("observed", start_day)]
            checkpoint["evaluation"].setdefault(start_day, {})
            cases = {
                "decision_self": lambda: _rule_result(config, episode, prior, spot,
                                                       last_observed_self_consumption),
                "decision_threshold": lambda: _rule_result(config, episode, prior, spot,
                                                            last_observed_threshold),
                "original_12h_020": lambda: run_policy(config, episode, prior, spot, ml),
                "selected_terminal_only": lambda: run_policy(
                    config, episode, prior, spot, ml,
                    internal_value=checkpoint["frozen_selection"]["terminal_only"]["selected"]),
                "selected_horizon_only": lambda: run_policy(
                    config, episode, prior, spot, ml,
                    horizon=checkpoint["frozen_selection"]["horizon_only"]["selected"] * 12),
            }
            for name, compute in cases.items():
                if name not in checkpoint["evaluation"][start_day]:
                    if (name == "selected_terminal_only" and
                            checkpoint["frozen_selection"]["terminal_only"]["selected"] == 0.20):
                        result = checkpoint["evaluation"][start_day]["original_12h_020"]
                    elif (name == "selected_horizon_only" and
                          checkpoint["frozen_selection"]["horizon_only"]["selected"] == 12):
                        result = checkpoint["evaluation"][start_day]["original_12h_020"]
                    else:
                        result = compute()
                    checkpoint["evaluation"][start_day][name] = result
                    _save(checkpoint, output)
                    print("evaluation", start_day, name, _metric(result), flush=True)
    checkpoint["runtime_s"] += perf_counter() - start
    _save(checkpoint, output)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("ablation", "terminal", "horizon", "robustness", "all"),
                        default="all")
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    run(args.output, args.stage)


if __name__ == "__main__":
    main()
