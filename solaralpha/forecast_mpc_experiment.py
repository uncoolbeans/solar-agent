"""Offline, matched 144-step forecast-to-MPC financial diagnostic.

Run: python -m solaralpha.forecast_mpc_experiment
Only this diagnostic opens realised development data. Saved forecasters receive
feature history through ForecastRequest; the MPC provider receives predictions
and a filtered DecisionView, never future settlement observations.
"""

import argparse
import csv
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from solaralpha.decision_time import last_observed_self_consumption, last_observed_threshold
from solaralpha.forecasting import persistence_forecast
from solaralpha.historical_pipeline import PROCESSED, ROOT, STEP, _write_json_atomic, sydney_zone
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action, mpc_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.perfect_foresight import optimize_episode
from solaralpha.price_forecasting.features import (
    FEATURE_DIR, FEATURE_FIELDS, ROLL_MINUTES, _assert_month_integrity,
    _feature_values, load_training_validation_points, read_feature_rows, trailing_stats,
)
from solaralpha.price_forecasting.full_horizon_dataset import HORIZONS
from solaralpha.price_forecasting.full_horizon_direct import OUTPUT_DIR
from solaralpha.price_forecasting.full_horizon_interface import (
    ForecastRequest, FullHorizonForecaster, assemble_response, validate_request,
)
from solaralpha.price_forecasting.ml_dataset import verify_feature_files
from solaralpha.price_forecasting.multi_horizon import LATEST_INDEX
from solaralpha.solar_sim import Config, Observation
from solaralpha.tariffs import ILLUSTRATIVE_SPOT_LINKED


DAYS = ("2025-07-04", "2025-09-20", "2025-11-26")
SCENARIOS = ("observed", "capped")
PRICE_POLICIES = ("persistence_mpc", "direct", "hybrid_fixed", "hybrid_tuned", "tcn")
HORIZON = 144
INTERNAL_TERMINAL_VALUE = 0.20
EVALUATION_TERMINAL_VALUE = 0.20
CAP = 1.10
OUTPUT = ROOT / "data/derived/forecast_mpc_v1/results.json"


def _utc(value):
    return value.astimezone(timezone.utc)


def load_day(day, cap=None, processed_dir=PROCESSED):
    """Return previous completed reading and one Sydney day of settlement truth."""
    selected = date.fromisoformat(day)
    path = processed_dir / f"{selected:%Y-%m}_realised.csv"
    _assert_month_integrity(path)
    start = datetime.combine(selected, datetime.min.time(), sydney_zone()).astimezone(timezone.utc)
    end = (datetime.combine(selected + timedelta(days=1), datetime.min.time(),
                            sydney_zone())).astimezone(timezone.utc)
    chosen = []
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            t = datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00"))
            if start - STEP <= t < end:
                chosen.append(row)
    if len(chosen) != 289 or end - start != 288 * STEP:
        raise ValueError("Selected episode lacks a complete ordinary Sydney day and prior reading")
    if any(datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00"))
           != start + (i - 1) * STEP for i, row in enumerate(chosen)):
        raise ValueError("Episode timestamps are not a consecutive five-minute UTC grid")
    observations, original_spot = [], []
    for row in chosen:
        spot = float(row["realised_spot_aud_per_kwh"])
        used = min(spot, cap) if cap is not None else spot
        buy, sell = ILLUSTRATIVE_SPOT_LINKED.prices(used)
        if cap is None and (abs(buy - float(row["realised_illustrative_buy_aud_per_kwh"])) > 1e-10
                            or abs(sell - float(row["realised_illustrative_sell_aud_per_kwh"])) > 1e-10):
            raise ValueError("Processed settlement tariff changed")
        local = datetime.fromisoformat(row["interval_start_sydney"])
        if _utc(local) != datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00")):
            raise ValueError("Local and UTC episode timestamps differ")
        observations.append(Observation(local, float(row["realised_solar_proxy_kw"]),
                                        float(row["realised_modeled_household_load_kw"]), buy, sell))
        original_spot.append(spot)
    return observations[0], observations[1:], np.asarray(original_spot[1:])


def build_requests(points, days=DAYS, cap=None):
    """Build only selected 72-row windows using the frozen, past-only formula."""
    prices = [min(p.price_aud_per_kwh, cap) if cap is not None else p.price_aud_per_kwh
              for p in points]
    demands = [p.regional_demand_mw for p in points]
    rolling = {minutes: trailing_stats(prices, minutes // 5) for minutes in ROLL_MINUTES}
    first = points[0].time_utc
    result, sampled = {}, {}
    for day in days:
        local = datetime.combine(date.fromisoformat(day), datetime.min.time(), sydney_zone())
        start = local.astimezone(timezone.utc)
        first_index = int((start - first) / STEP)
        indices = range(first_index - 71, first_index + 288)
        if (first_index < 71 or points[first_index].time_utc != start or
                any(points[i].time_utc != first + i * STEP for i in indices)):
            raise ValueError("Selected feature windows lack contiguous history")
        features = np.asarray([[float(_feature_values(points, prices, demands, rolling, i)[field])
                                for field in FEATURE_FIELDS] for i in indices], dtype=np.float32)
        requests = []
        for position in range(288):
            i = first_index + position
            history = tuple(p.time_utc for p in points[i - 71:i + 1])
            request = ForecastRequest(points[i].time_utc, history,
                                      features[position:position + 72], FEATURE_FIELDS,
                                      points[i - 1].time_utc + STEP)
            validate_request(request)
            requests.append(request)
        result[day] = requests
        sampled.update({points[first_index + j].time_utc: features[71 + j].copy()
                        for j in (0, 144, 287)})
    return result, sampled


def verify_frozen_observed_features(samples):
    """Check reconstructed ordinary-market inputs against the immutable CSV."""
    verify_feature_files()
    found = set()
    for row in read_feature_rows(FEATURE_DIR / "validation_one_hour_price.csv.gz"):
        t = datetime.fromisoformat(row["decision_start_utc"].replace("Z", "+00:00"))
        if t in samples:
            recorded = np.asarray([float(row[field]) for field in FEATURE_FIELDS], dtype=np.float32)
            if not np.allclose(recorded, samples[t], rtol=1e-6, atol=1e-5):
                raise ValueError("Reconstructed decision features differ from frozen feature CSV")
            found.add(t)
    if found != set(samples):
        raise ValueError("Selected decision lacks a frozen feature row")


def frozen_hybrid_choices(output_dir=OUTPUT_DIR):
    path = output_dir / "selection.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    if tuple(selection["horizons_minutes"]) != HORIZONS:
        raise ValueError("Frozen hybrid horizons changed")
    choices = {"hybrid_tuned": tuple(selection["choices"]),
               "hybrid_fixed": tuple(selection["fixed_choices"])}
    for name, values in choices.items():
        if len(values) != HORIZON or any(v not in ("direct", "persistence") for v in values):
            raise ValueError(f"Invalid frozen {name} choices")
    return choices, sha256(path.read_bytes()).hexdigest()


def hybrid_prices(direct, persistence, choices):
    if len(direct) != HORIZON or len(choices) != HORIZON:
        raise ValueError("Hybrid trajectory length changed")
    return tuple(persistence if choice == "persistence" else direct[i]
                 for i, choice in enumerate(choices))


def safe_model_response(model, request):
    """A failed or stale model gives an explicit fallback signal."""
    try:
        response = model.forecast(request)
        if (not response.input_valid or response.decision_start_utc != request.decision_start_utc or
                len(response.predicted_wholesale_aud_per_kwh) != HORIZON):
            return None, "invalid_or_stale"
        return response, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def prepare_predictions(requests, direct_model, tcn_model, choices):
    """Run model inference once per decision; apply frozen hybrids to direct."""
    predictions = {name: {} for name in PRICE_POLICIES}
    failures = {name: [] for name in ("direct", "tcn")}
    start = perf_counter()
    for request in requests:
        latest = float(request.feature_history[-1, LATEST_INDEX])
        persistence = assemble_response(request, "persistence_mpc", [latest] * HORIZON)
        responses = {"persistence_mpc": persistence}
        for name, model in (("direct", direct_model), ("tcn", tcn_model)):
            response, error = safe_model_response(model, request)
            responses[name] = response
            if error is not None:
                failures[name].append({"decision_utc": request.decision_start_utc.isoformat(),
                                       "error": error})
        for name in ("hybrid_fixed", "hybrid_tuned"):
            direct = responses["direct"]
            responses[name] = (None if direct is None else assemble_response(
                request, name, hybrid_prices(direct.predicted_wholesale_aud_per_kwh,
                                             latest, choices[name])))
        for name, response in responses.items():
            predictions[name][request.decision_start_utc] = response
    return predictions, failures, perf_counter() - start


class PriceForecastProvider:
    """MPC adapter: price forecasts plus identical solar/load persistence."""

    def __init__(self, predictions, tariff=ILLUSTRATIVE_SPOT_LINKED):
        self.predictions = predictions
        self.tariff = tariff
        self.fallbacks = 0

    def forecast(self, view, config, horizon):
        baseline = persistence_forecast(view, config, horizon)
        if not baseline:
            self.fallbacks += 1
            return []
        t = _utc(view.time)
        response = self.predictions.get(t)
        expected = tuple(t + timedelta(minutes=5 * i) for i in range(horizon))
        if (response is None or not response.input_valid or response.unit != "AUD/kWh" or
                response.decision_start_utc != t or response.target_interval_starts_utc[:horizon] != expected or
                len(response.predicted_wholesale_aud_per_kwh) < horizon or
                not all(np.isfinite(v) for v in response.predicted_wholesale_aud_per_kwh)):
            self.fallbacks += 1
            return baseline
        return [replace(prior, buy_price=self.tariff.prices(spot)[0],
                        sell_price=self.tariff.prices(spot)[1])
                for prior, spot in zip(baseline,
                                       response.predicted_wholesale_aud_per_kwh[:horizon])]


def evening_schedule(view, config):
    """Decision-time version of the fixed evening discharge schedule."""
    if 17 <= view.time.hour < 20:
        return -config.discharge_kw
    return last_observed_self_consumption(view, config)


def _accuracy(predictions, requests, points, cap):
    first = points[0].time_utc
    actual = np.asarray([p.price_aud_per_kwh for p in points], dtype=np.float64)
    if cap is not None:
        actual = np.minimum(actual, cap)
    result = {}
    for name, lookup in predictions.items():
        errors, first_errors = [], []
        for request in requests:
            response = lookup[request.decision_start_utc]
            if response is None:
                continue
            i = int((request.decision_start_utc - first) / STEP)
            truth = actual[i:i + HORIZON]
            if len(truth) != HORIZON:
                raise ValueError("Forecast accuracy crosses available development data")
            delta = np.asarray(response.predicted_wholesale_aud_per_kwh) - truth
            errors.append(float(np.abs(delta).mean()))
            first_errors.append(abs(float(delta[0])))
        result[name] = {"trajectory_mae_aud_per_kwh": mean(errors) if errors else None,
                        "first_interval_mae_aud_per_kwh": mean(first_errors) if first_errors else None,
                        "forecast_count": len(errors)}
    return result


def _enrich(metrics, rows, original_spot, config):
    result = dict(metrics)
    result["equivalent_full_cycles"] = result["throughput_kwh"] / (2 * config.capacity_kwh)
    result["solar_generation_kwh"] = sum(obs.solar_kw * config.dt for obs, _, _ in rows)
    # Attribution convention: discharge serves net load first; remaining solar
    # serves load/charging, then exports or curtails. Exact PV/battery provenance
    # cannot be recovered from the one-bus simulator.
    result["solar_self_consumed_kwh"] = sum(
        min(obs.solar_kw, max(0.0, obs.load_kw + info["power_kw"])) * config.dt
        for obs, info, _ in rows)
    result["solar_self_consumption_fraction"] = (
        result["solar_self_consumed_kwh"] / result["solar_generation_kwh"]
        if result["solar_generation_kwh"] else None)
    result["ordinary_interval_net_profit_aud"] = sum(
        reward for spot, (_, _, reward) in zip(original_spot, rows) if spot <= CAP)
    result["extreme_interval_net_profit_aud"] = sum(
        reward for spot, (_, _, reward) in zip(original_spot, rows) if spot > CAP)
    return result


def _trace(rows, config):
    cumulative = 0.0
    trace = []
    for obs, info, reward in rows:
        cumulative += reward
        trace.append({"soc": info["soc"], "action_kw": info["power_kw"],
                      "import_kw": info["import_kwh"] / config.dt,
                      "export_kw": info["export_kwh"] / config.dt,
                      "cumulative_net_aud": cumulative})
    return trace


def evaluate_day(config, episode, previous, original_spot, predictions, *,
                 include_optimum=True):
    """Replay every controller on identical truth and initial battery state."""
    results = {}
    rules = (("decision_self", last_observed_self_consumption),
             ("decision_threshold", last_observed_threshold),
             ("evening_schedule", evening_schedule))
    for name, rule in rules:
        metrics, rows = run_episode(config, episode,
                                    lambda view, c, index, f=rule: f(view, c),
                                    EVALUATION_TERMINAL_VALUE, previous)
        results[name] = {"metrics": _enrich(metrics, rows, original_spot, config),
                         "trace": _trace(rows, config), "fallbacks": 0}
    metrics, rows = run_episode(config, episode,
                                lambda view, c, index: mpc_action(
                                    view, c, horizon=HORIZON,
                                    energy_bin_kwh=DEFAULT_ENERGY_BIN_KWH,
                                    terminal_value_per_kwh=INTERNAL_TERMINAL_VALUE),
                                EVALUATION_TERMINAL_VALUE, previous)
    results["persistence_mpc"] = {"metrics": _enrich(metrics, rows, original_spot, config),
                                  "trace": _trace(rows, config), "fallbacks": 0}
    for name in ("direct", "hybrid_fixed", "hybrid_tuned", "tcn"):
        provider = PriceForecastProvider(predictions[name])
        metrics, rows = run_episode(config, episode,
                                    lambda view, c, index: forecast_action(
                                        view, c, provider, HORIZON,
                                        DEFAULT_ENERGY_BIN_KWH, INTERNAL_TERMINAL_VALUE),
                                    EVALUATION_TERMINAL_VALUE, previous)
        results[name] = {"metrics": _enrich(metrics, rows, original_spot, config),
                         "trace": _trace(rows, config), "fallbacks": provider.fallbacks}
    if include_optimum:
        optimum = optimize_episode(config, episode, time_limit_s=120.0)
        results["perfect_foresight"] = {
            "metrics": _enrich(optimum.metrics, optimum.rows, original_spot, config),
            "trace": _trace(optimum.rows, config), "fallbacks": 0,
            "solver": {"status": optimum.status, "relative_gap": optimum.relative_gap,
                       "objective_bound_aud": optimum.objective_bound,
                       "proven_optimal": optimum.proven_optimal,
                       "replay_agrees": optimum.replay_agrees,
                       "runtime_s": optimum.total_runtime_s}}
    self_profit = results["decision_self"]["metrics"]["adjusted_reward"]
    threshold_profit = results["decision_threshold"]["metrics"]["adjusted_reward"]
    for entry in results.values():
        m = entry["metrics"]
        m["incremental_vs_self_aud"] = m["adjusted_reward"] - self_profit
        m["incremental_vs_threshold_aud"] = m["adjusted_reward"] - threshold_profit
    return results


def run(output=OUTPUT, days=DAYS, *, smoke_only=False):
    """Frozen design; each completed scenario/day is saved before the next."""
    if tuple(days) != DAYS:
        raise ValueError("This first financial comparison has three prespecified days")
    start = perf_counter()
    config = Config()
    points = load_training_validation_points()
    observed_requests, samples = build_requests(points, days)
    verify_frozen_observed_features(samples)
    capped_requests, _ = build_requests(points, days, CAP)
    choices, selection_sha = frozen_hybrid_choices()
    direct = FullHorizonForecaster("direct")
    tcn = FullHorizonForecaster("tcn")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"design": {"days": list(days), "scenarios": list(SCENARIOS),
                          "horizon_steps": HORIZON, "energy_bin_kwh": DEFAULT_ENERGY_BIN_KWH,
                          "internal_terminal_value_aud_per_kwh": INTERNAL_TERMINAL_VALUE,
                          "evaluation_terminal_value_aud_per_kwh": EVALUATION_TERMINAL_VALUE,
                          "cap_aud_per_kwh": CAP, "config": repr(config),
                          "hybrid_selection_sha256": selection_sha,
                          "development_status": "reused development evaluation; not independent test",
                          "held_out": "December 2025-February 2026 not accessed"},
               "smoke": {}, "results": {}}
    if output.exists():
        prior = json.loads(output.read_text(encoding="utf-8"))
        if prior.get("design") != payload["design"]:
            raise ValueError("Existing financial checkpoint belongs to another design")
        payload = prior
    # Check full inference and first-action execution on a 12-decision slice.
    smoke_requests = observed_requests[days[0]][:12]
    smoke_preds, smoke_failures, smoke_infer_s = prepare_predictions(
        smoke_requests, direct, tcn, choices)
    if any(smoke_failures.values()):
        raise RuntimeError(f"Forecast smoke test failed: {smoke_failures}")
    previous, full_episode, original_spot = load_day(days[0])
    smoke_provider = PriceForecastProvider(smoke_preds["hybrid_tuned"])
    smoke_metrics, smoke_rows = run_episode(
        config, full_episode[:12],
        lambda view, c, index: forecast_action(view, c, smoke_provider, HORIZON,
                                               DEFAULT_ENERGY_BIN_KWH, INTERNAL_TERMINAL_VALUE),
        EVALUATION_TERMINAL_VALUE, previous)
    if len(smoke_rows) != 12 or smoke_provider.fallbacks:
        raise RuntimeError("First-action-only or forecast smoke test failed")
    payload["smoke"] = {"decisions": 12, "inference_runtime_s": smoke_infer_s,
                        "simulation_runtime_s": smoke_metrics["simulation_runtime_s"],
                        "fallbacks": smoke_provider.fallbacks}
    _write_json_atomic(output, payload)
    if smoke_only:
        payload["total_runtime_s"] = perf_counter() - start
        _write_json_atomic(output, payload)
        return payload
    for scenario in SCENARIOS:
        payload["results"].setdefault(scenario, {})
        cap = CAP if scenario == "capped" else None
        requests_by_day = capped_requests if cap is not None else observed_requests
        for day in days:
            if day in payload["results"][scenario]:
                print(f"{scenario} {day}: retained validated checkpoint", flush=True)
                continue
            print(f"{scenario} {day}: forecasting and matched backtests", flush=True)
            previous, episode, original_spot = load_day(day, cap)
            requests = requests_by_day[day]
            if any(_utc(obs.time) != request.decision_start_utc
                   for obs, request in zip(episode, requests)):
                raise ValueError("Settlement and forecast decision timestamps differ")
            completed = [previous, *episode[:-1]]
            if any(not np.isclose(request.feature_history[-1, LATEST_INDEX],
                                  prior.buy_price - ILLUSTRATIVE_SPOT_LINKED.import_base,
                                  rtol=0, atol=1e-6)
                   for prior, request in zip(completed, requests)):
                raise ValueError("Feature price lag and completed settlement reading differ")
            predictions, failures, inference_s = prepare_predictions(requests, direct, tcn, choices)
            if any(failures.values()):
                raise RuntimeError(f"Model inference failed on {scenario} {day}: {failures}")
            accuracy = _accuracy(predictions, requests, points, cap)
            policies = evaluate_day(config, episode, previous, original_spot, predictions)
            payload["results"][scenario][day] = {
                "market": {"original_wholesale_above_cap_intervals": int((original_spot > CAP).sum()),
                           "original_wholesale_negative_intervals": int((original_spot < 0).sum()),
                           "original_wholesale_max_aud_per_kwh": float(original_spot.max()),
                           "settlement_wholesale_aud_per_kwh":
                               np.minimum(original_spot, CAP).tolist() if cap is not None
                               else original_spot.tolist()},
                "forecast_accuracy": accuracy, "inference_runtime_s": inference_s,
                "forecast_h0": {name: [float(predictions[name][r.decision_start_utc]
                                                    .predicted_wholesale_aud_per_kwh[0])
                                       for r in requests] for name in PRICE_POLICIES},
                "policies": policies}
            _write_json_atomic(output, payload)
    payload["total_runtime_s"] = perf_counter() - start
    _write_json_atomic(output, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--smoke-only", action="store_true",
                        help="validate twelve decisions before the full comparison")
    args = parser.parse_args()
    result = run(args.output, smoke_only=args.smoke_only)
    print(f"Wrote {args.output}; runtime {result['total_runtime_s']:.1f}s")
    for scenario, days in result["results"].items():
        for day, entry in days.items():
            print(f"{scenario} {day}")
            for name, policy in entry["policies"].items():
                m = policy["metrics"]
                print(f"  {name:<20} adjusted ${m['adjusted_reward']:8.3f} "
                      f"vs self ${m['incremental_vs_self_aud']:8.3f} "
                      f"runtime {m['simulation_runtime_s']:6.1f}s")


if __name__ == "__main__":
    main()
