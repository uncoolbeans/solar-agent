"""Offline solar-forecast financial diagnostic; future solar exists only in oracle runner.

Run: python -m solaralpha.solar_mpc_experiment --stage smoke|days|windows|all
The ordinary provider receives validated solar responses and frozen price predictions.
"""

import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.dynamic_terminal_experiment import _prepare as prepare_prior
from solaralpha.forecast_mpc_experiment import (
    CAP, DAYS, HORIZON, PriceForecastProvider, _enrich, _trace, load_day,
)
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.mpc_bottleneck import EVALUATE_WINDOWS, TUNE_WINDOWS, load_window
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_forecasting.dataset import (
    baseline_predictions, load_data, target_matrix,
)
from solaralpha.solar_forecasting.interface import (
    SolarForecaster, SolarRequest, assemble_response, target_times,
)
from solaralpha.solar_sim import Observation, battery_transition
from solaralpha.dynamic_terminal_experiment import _extra_import_metrics


SPEC = ROOT / "data/SOLAR_MPC_EXPERIMENT_SPEC.md"
SOLAR_RESULTS = ROOT / "data/models/solar_forecast_v1/results.json"
SOLAR_MODEL = ROOT / "data/models/solar_forecast_v1/solar_xgb.json"
PRIOR_RESULTS = ROOT / "data/derived/dynamic_terminal_v1/results.json"
SELECTION = ROOT / "data/derived/solar_mpc_v1/hybrid_selection.json"
RESULT = ROOT / "data/derived/solar_mpc_v1/results.json"
INTERNAL_VALUE = 0.15
EVALUATOR_VALUE = 0.20
SOLAR_METHODS = ("solar_persistence_masked", "solar_clear_adjusted", "solar_xgb_v1")
BASE_POLICIES = ("solar_persistence_original", "decision_threshold", "decision_self")


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def choose_crossover(tuning_metrics):
    """Prespecified minimum pooled MAE, 0.002 kW improvement over both parents."""
    clear = np.asarray(tuning_metrics["clear_adjusted_persistence"]["per_horizon_mae_kw"],
                       dtype=np.float64)
    xgb = np.asarray(tuning_metrics["solar_xgb_v1"]["per_horizon_mae_kw"], dtype=np.float64)
    if clear.shape != (HORIZON,) or xgb.shape != (HORIZON,):
        raise ValueError("Saved solar tuning horizon vector changed")
    scores = [float((clear[:k].sum() + xgb[k:].sum()) / HORIZON)
              for k in range(HORIZON + 1)]
    k = min(range(HORIZON + 1), key=lambda i: (scores[i], i))
    permitted = scores[k] <= min(float(clear.mean()), float(xgb.mean())) - .002
    return {"constructed": bool(permitted), "crossover_steps": k,
            "crossover_minutes": k * 5, "selected_mae_kw": scores[k],
            "all_clear_mae_kw": float(clear.mean()), "all_xgb_mae_kw": float(xgb.mean()),
            "improvement_required_kw": .002,
            "rule": "smallest k minimizing mean of 144 January-June tuning horizon MAEs; "
                    "require at least 0.002 kW improvement over both parents"}


def freeze_crossover(output=SELECTION):
    saved = json.loads(SOLAR_RESULTS.read_text(encoding="utf-8"))
    decision = choose_crossover(saved["tuning"]["metrics"])
    record = {"decision": decision, "solar_results_sha256": sha(SOLAR_RESULTS),
              "solar_model_sha256": sha(SOLAR_MODEL), "spec_sha256": sha(SPEC),
              "data_used": "January-June 2025 tuning per-horizon MAE only"}
    if output.exists():
        old = json.loads(output.read_text(encoding="utf-8"))
        if old != record:
            raise ValueError("Frozen solar crossover or its inputs changed")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(output, record)
    return record


def validated_solar(response, decision, expected_identifier, horizon=HORIZON):
    """Validate a precomputed response before it can enter ordinary MPC."""
    expected = target_times(decision)
    if response is None or response.decision_start_utc != decision:
        return None
    if (response.model_identifier != expected_identifier or response.unit != "kW AC modeled solar proxy"
            or not response.input_valid or response.input_status != "fresh"
            or response.input_reading_age_minutes != 0
            or response.target_interval_starts_utc != expected
            or len(response.predicted_solar_kw) != HORIZON):
        return None
    values = np.asarray(response.predicted_solar_kw, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 10):
        return None
    return values[:horizon]


class SolarPriceProvider:
    """Validated solar trajectory plus the frozen hybrid price and persisted load."""

    def __init__(self, price_responses, solar_responses, identifier):
        self.price_responses = price_responses
        self.solar_responses = solar_responses
        self.identifier = identifier
        self.solar_fallbacks = 0
        self.price_fallbacks = 0

    def forecast(self, view, config, horizon):
        prices = PriceForecastProvider(self.price_responses)
        base = prices.forecast(view, config, horizon)
        self.price_fallbacks += prices.fallbacks
        if not base:
            return []
        t = view.time.astimezone(timezone.utc)
        values = validated_solar(self.solar_responses.get(t), t, self.identifier, horizon)
        if values is None:
            self.solar_fallbacks += 1
            return base  # Original completed-reading persistence solar.
        if len(base) != len(values):
            raise ValueError("Price and solar forecast horizons differ")
        return [replace(obs, solar_kw=float(solar)) for obs, solar in zip(base, values)]


class OfflineSolarOracleProvider:
    """Only the diagnostic runner may access recorded future episode solar."""

    def __init__(self, price_responses, episode, index):
        self.price_responses = price_responses
        self.episode = episode
        self.index = index

    def forecast(self, view, config, horizon):
        prices = PriceForecastProvider(self.price_responses)
        base = prices.forecast(view, config, horizon)
        if prices.fallbacks or len(base) != horizon:
            raise ValueError("Offline oracle requires the frozen valid price response")
        mixed = []
        for offset, predicted in enumerate(base):
            at = self.index + offset
            if at < len(self.episode):
                actual = self.episode[at]
                if actual.time != predicted.time:
                    raise ValueError("Oracle solar target is misaligned")
                mixed.append(replace(predicted, solar_kw=actual.solar_kw))
            else:
                mixed.append(predicted)  # Explicit original-persistence episode-edge fallback.
        return mixed


def _solar_request(data, index):
    t = data.times[index]
    return SolarRequest(t, data.times[index - 300],
                        tuple(float(v) for v in data.solar[index - 300:index]), t)


def prepare_solar_responses(episodes, selection):
    """Build all practical predictions once; ordinary providers see responses only."""
    data = load_data()
    wanted = sorted({obs.time.astimezone(timezone.utc)
                     for _, episode, _ in episodes.values() for obs in episode})
    index = {t: i for i, t in enumerate(data.times)}
    if any(t not in index or index[t] < 300 for t in wanted):
        raise ValueError("Solar decision lacks 25 hours of completed source history")
    origins = np.asarray([index[t] for t in wanted], dtype=np.int32)
    allowed = {int(i) for part in ("train", "tune", "evaluate") for i in data.eligible[part]}
    if any(int(i) not in allowed for i in origins):
        raise ValueError("Solar decision crosses a target or development-week boundary")
    baseline = baseline_predictions(data, origins)
    forecaster = SolarForecaster.from_saved()
    if not np.allclose(forecaster.profile, data.profile, atol=1e-6, rtol=0):
        raise ValueError("Saved training profile differs from processed source")
    methods = list(SOLAR_METHODS)
    if selection["decision"]["constructed"]:
        methods.append("solar_hybrid_tuned")
    output = {name: {} for name in methods}
    clear_predictions = baseline["clear_adjusted_persistence"]
    mask_predictions = baseline["latest_persistence"]
    k = selection["decision"]["crossover_steps"]
    start = perf_counter()
    for first in range(0, len(wanted), 64):
        last = min(first + 64, len(wanted))
        requests = [_solar_request(data, int(i)) for i in origins[first:last]]
        models = forecaster.forecast_many(requests)
        for row in range(first, last):
            t = wanted[row]
            request = requests[row-first]
            model = models[row-first]
            mask = assemble_response(request, mask_predictions[row], "solar_persistence_masked")
            clear = assemble_response(request, clear_predictions[row], "solar_clear_adjusted")
            for name, response in (("solar_persistence_masked", mask),
                                   ("solar_clear_adjusted", clear), ("solar_xgb_v1", model)):
                if validated_solar(response, t, name) is None:
                    raise ValueError(f"Invalid {name} solar response at {t}")
                output[name][t] = response
            if "solar_hybrid_tuned" in output:
                joined = np.concatenate((clear_predictions[row, :k],
                                         np.asarray(model.predicted_solar_kw[k:], dtype=np.float32)))
                output["solar_hybrid_tuned"][t] = assemble_response(
                    request, joined, "solar_hybrid_tuned")
    raw_vs_masked = np.broadcast_to(data.solar[origins - 1, None], mask_predictions.shape)
    changed = np.abs(raw_vs_masked - mask_predictions) > 1e-5
    digest = {}
    for name, table in output.items():
        h = sha256()
        for t, response in sorted(table.items()):
            h.update(t.isoformat().encode())
            h.update(np.asarray(response.predicted_solar_kw, dtype=np.float32).tobytes())
        digest[name] = h.hexdigest()
    return data, output, {"decision_count": len(wanted),
                          "masked_differs_from_original_pairs": int(changed.sum()),
                          "masked_differs_from_original_decisions": int(changed.any(axis=1).sum()),
                          "generation_runtime_s": perf_counter() - start,
                          "response_sha256": digest}


def run_new_policy(config, previous, episode, original_spot, price_responses,
                   solar_responses, name):
    provider = None if name == "solar_oracle_offline" else SolarPriceProvider(
        price_responses, solar_responses[name], name)
    requests = []

    def controller(view, c, index):
        forecaster = (OfflineSolarOracleProvider(price_responses, episode, index)
                      if provider is None else provider)
        request = forecast_action(view, c, forecaster, HORIZON,
                                  DEFAULT_ENERGY_BIN_KWH, INTERNAL_VALUE)
        requests.append(request)
        return request

    metrics, rows = run_episode(config, episode, controller, EVALUATOR_VALUE, previous)
    if provider is not None and (provider.price_fallbacks or provider.solar_fallbacks):
        raise ValueError("Full-development episode unexpectedly used a fallback")
    return {"metrics": _enrich(_extra_import_metrics(metrics, rows, config), rows,
                                original_spot, config),
            "trace": _trace(rows, config), "requested_actions_kw": requests,
            "solar_fallbacks": 0 if provider is None else provider.solar_fallbacks,
            "price_fallbacks": 0 if provider is None else provider.price_fallbacks,
            "source": "offline_solar_oracle" if provider is None else "validated_solar_response"}


def _prior_entry(prior, group, scenario, day, name):
    prior_name = {"solar_persistence_original": "fixed_015",
                  "decision_threshold": "decision_threshold",
                  "decision_self": "decision_self"}[name]
    key = f"{scenario}:{day}" if group == "original" else day
    return prior[group][key][prior_name]


def _solar_accuracy(data, episode, response_table, methods):
    index = {t: i for i, t in enumerate(data.times)}
    rows = np.asarray([index[obs.time.astimezone(timezone.utc)] for obs in episode], dtype=np.int32)
    result = {}
    for name in methods:
        errors, near, long = [], [], []
        for position, i in enumerate(rows):
            remaining = min(HORIZON, len(rows) - position)
            truth = data.solar[i:i + remaining].astype(np.float64)
            if name == "solar_persistence_original":
                values = np.full(remaining, data.solar[i-1], dtype=np.float64)
            elif name == "solar_oracle_offline":
                values = truth
            else:
                values = np.asarray(response_table[name][data.times[i]].predicted_solar_kw[:remaining],
                                    dtype=np.float64)
            e = np.abs(values - truth)
            errors.extend(e)
            near.extend(e[:min(12, remaining)])
            long.extend(e[12:])
        result[name] = {"available_pairs": len(errors),
                        "mae_kw": float(np.mean(errors)),
                        "first_hour_mae_kw": float(np.mean(near)),
                        "later_hours_mae_kw": float(np.mean(long)) if long else None}
    return result


def zero_solar_grid_charge(entry, episode, config):
    """Incremental grid draw for charging while the proxy records zero solar."""
    value = 0.0
    for obs, trace in zip(episode, entry["trace"]):
        if obs.solar_kw <= .01 and trace["action_kw"] > 1e-9:
            imported = trace["import_kw"] * config.dt
            without_charge = max(0.0, obs.load_kw-obs.solar_kw) * config.dt
            value += max(0.0, imported-without_charge)
    return value


def immediate_spike_export_headroom(entry, episode, original_spot, config):
    """One-step full-discharge counterfactual; no claim about later SOC value."""
    extra_export = extra_reward = 0.0
    intervals = 0
    for i, (obs, spot, trace) in enumerate(zip(episode, original_spot, entry["trace"])):
        if spot <= CAP:
            continue
        start_energy = (config.initial_soc * config.capacity_kwh if i == 0 else
                        entry["trace"][i-1]["soc"] * config.capacity_kwh)
        _, actual = battery_transition(config, start_energy, obs, trace["action_kw"])
        _, discharge = battery_transition(config, start_energy, obs, -config.discharge_kw)
        gain = max(0.0, discharge["export_kwh"]-actual["export_kwh"])
        if gain > 1e-9 and discharge["reward"] > actual["reward"]:
            extra_export += gain
            extra_reward += discharge["reward"]-actual["reward"]
            intervals += 1
    return {"spike_export_headroom_kwh": extra_export,
            "spike_one_step_gain_aud": extra_reward,
            "spike_headroom_intervals": intervals}


def morning_capacity_headroom(entry, episode, config):
    """Free battery capacity at each Sydney-local 06:00 decision."""
    values = []
    for i, obs in enumerate(episode):
        if obs.time.strftime("%H:%M") == "06:00":
            before_soc = config.initial_soc if i == 0 else entry["trace"][i-1]["soc"]
            values.append((1-before_soc)*config.capacity_kwh)
    return sum(values)/len(values) if values else None


def same_state_decisions(config, previous, episode, price_responses, solar_responses,
                         original_entry, clocks):
    """Counterfactual first steps from the original policy's identical starting SOC."""
    result = {}
    for clock in clocks:
        at = next(i for i, obs in enumerate(episode)
                  if obs.time.strftime("%H:%M") == clock)
        obs = episode[at]
        energy = (config.initial_soc * config.capacity_kwh if at == 0 else
                  original_entry["trace"][at-1]["soc"] * config.capacity_kwh)
        prior = previous if at == 0 else episode[at-1]
        view = decision_view(obs.time, energy/config.capacity_kwh, prior, config)
        choices = {}
        for name in ("solar_persistence_original", *solar_responses, "solar_oracle_offline"):
            provider = (OfflineSolarOracleProvider(price_responses, episode, at)
                        if name == "solar_oracle_offline" else
                        PriceForecastProvider(price_responses)
                        if name == "solar_persistence_original" else
                        SolarPriceProvider(price_responses, solar_responses[name], name))
            forecast = provider.forecast(view, config, HORIZON)
            request = forecast_action(view, config, provider, HORIZON,
                                      DEFAULT_ENERGY_BIN_KWH, INTERNAL_VALUE)
            _, info = battery_transition(config, energy, obs, request)
            available = min(HORIZON, len(episode)-at)
            actual = np.asarray([episode[at+i].solar_kw for i in range(available)])
            predicted = np.asarray([item.solar_kw for item in forecast[:available]])
            choices[name] = {"requested_kw": request, "executed_kw": info["power_kw"],
                             "immediate_net_aud": info["reward"],
                             "immediate_import_kwh": info["import_kwh"],
                             "immediate_export_kwh": info["export_kwh"],
                             "immediate_curtailed_kwh": info["curtailed_kwh"],
                             "forecast_solar_h0_kw": forecast[0].solar_kw,
                             "forecast_solar_1h_mean_kw": float(np.mean(predicted[:12])),
                             "forecast_solar_available_mae_kw": float(np.abs(predicted-actual).mean()),
                             "forecast_solar_available_energy_kwh": float(predicted.sum()/12),
                             "realised_available_energy_kwh": float(actual.sum()/12)}
        if abs(choices["solar_persistence_original"]["executed_kw"] -
               original_entry["trace"][at]["action_kw"]) > 1e-7:
            raise ValueError("Same-state original first action differs from saved control")
        result[clock] = {"decision_local": obs.time.isoformat(),
                         "soc_before": energy/config.capacity_kwh,
                         "realised_solar_h0_kw": obs.solar_kw,
                         "realised_load_h0_kw": obs.load_kw,
                         "buy_aud_per_kwh": obs.buy_price,
                         "sell_aud_per_kwh": obs.sell_price,
                         "choices": choices}
    return result


def smoke(config, episode_record, price_responses, solar_responses):
    previous, episode, spots = episode_record
    base = PriceForecastProvider(price_responses)
    def original(view, c, index):
        return forecast_action(view, c, base, HORIZON, DEFAULT_ENERGY_BIN_KWH,
                               INTERNAL_VALUE)
    m0, r0 = run_episode(config, episode[:12], original, EVALUATOR_VALUE, previous)
    if base.fallbacks:
        raise ValueError("Smoke price response fell back")
    combined = run_new_policy(config, previous, episode[:12], spots[:12], price_responses,
                              solar_responses, "solar_persistence_masked")
    t = episode[0].time.astimezone(timezone.utc)
    response = solar_responses["solar_xgb_v1"][t]
    if validated_solar(response, t, "solar_xgb_v1") is None:
        raise ValueError("Smoke solar response invalid")
    reconstructed = (sum(row[2] for row in r0) +
                     (m0["final_soc"]-config.initial_soc) * config.capacity_kwh *
                     config.eta_discharge * EVALUATOR_VALUE)
    if abs(m0["adjusted_reward"] - reconstructed) > 1e-9:
        raise ValueError("Smoke reward accounting changed")
    return {"decisions": 12, "original_adjusted_aud": m0["adjusted_reward"],
            "masked_adjusted_aud": combined["metrics"]["adjusted_reward"],
            "masked_fallbacks": combined["solar_fallbacks"],
            "first_xgb_solar_kw": response.predicted_solar_kw[0]}


def run(stage="all", output=RESULT):
    selection = freeze_crossover()
    config, episodes, prices, _original, _bottleneck, _histories, prior_meta = prepare_prior()
    del _original, _bottleneck, _histories
    prior = json.loads(PRIOR_RESULTS.read_text(encoding="utf-8"))
    if prior["metadata"] != prior_meta:
        raise ValueError("Previously verified fixed-$0.15 checkpoint inputs changed")
    data, solar, solar_meta = prepare_solar_responses(episodes, selection)
    policies = [*BASE_POLICIES, *SOLAR_METHODS]
    if selection["decision"]["constructed"]:
        policies.append("solar_hybrid_tuned")
    policies.append("solar_oracle_offline")
    generation_runtime_s = solar_meta.pop("generation_runtime_s")
    meta = {"spec_sha256": sha(SPEC), "selection_sha256": sha(SELECTION),
            "prior_sha256": sha(PRIOR_RESULTS), "prior_metadata": prior_meta,
            "solar_results_sha256": sha(SOLAR_RESULTS), "solar_model_sha256": sha(SOLAR_MODEL),
            "solar_source_sha256": data.source_hashes,
            "solar_response": solar_meta, "internal_terminal_value": INTERNAL_VALUE,
            "evaluation_terminal_value": EVALUATOR_VALUE,
            "energy_bin_kwh": DEFAULT_ENERGY_BIN_KWH, "horizon_steps": HORIZON,
            "policies": policies,
            "episode_edge_oracle_solar": "original_latest_completed_persistence",
            "held_out": "December 2025-February 2026 untouched"}
    if stage == "smoke":
        value = smoke(config, episodes[("observed", DAYS[0])],
                      prices[("observed", DAYS[0])], solar)
        print(json.dumps(value, indent=2), flush=True)
        return value
    if output.exists():
        record = json.loads(output.read_text(encoding="utf-8"))
        if record["metadata"] != meta:
            raise ValueError("Solar-MPC checkpoint identity differs")
    else:
        record = {"metadata": meta, "selection": selection,
                  "solar_preparation_runtime_s": generation_runtime_s,
                  "solar_accuracy": {}, "episodes": {}, "same_state": {},
                  "smoke": None, "runtime_s": 0.0}
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(output, record)
    if record["smoke"] is None:
        record["smoke"] = smoke(config, episodes[("observed", DAYS[0])],
                                prices[("observed", DAYS[0])], solar)
        _write_json_atomic(output, record)
        print("smoke", record["smoke"], flush=True)
    groups = []
    if stage in ("days", "all"):
        groups += [("original", scenario, day) for scenario in ("observed", "capped")
                   for day in DAYS]
    if stage in ("windows", "all"):
        groups += [("tuning", "observed", day) for day in TUNE_WINDOWS]
        groups += [("evaluation", "observed", day) for day in EVALUATE_WINDOWS]
    start = perf_counter()
    for group, scenario, day in groups:
        key = f"{scenario}:{day}" if group == "original" else day
        if key not in record["episodes"]:
            record["episodes"][key] = {"group": group, "scenario": scenario,
                                        "day": day, "policies": {}}
        entry = record["episodes"][key]
        previous, episode, spots = episodes[(scenario, day)]
        price_responses = prices[(scenario, day)]
        if key not in record["solar_accuracy"]:
            scored_methods = ["solar_persistence_original", *solar]
            scored_methods.append("solar_oracle_offline")
            record["solar_accuracy"][key] = _solar_accuracy(data, episode, solar, scored_methods)
            _write_json_atomic(output, record)
        for name in policies:
            if name in entry["policies"]:
                continue
            policy_start = perf_counter()
            if name in BASE_POLICIES:
                result = _prior_entry(prior, group, scenario, day, name)
                result = {"metrics": dict(result["metrics"]), "trace": result["trace"],
                          "source": "verified_dynamic_terminal_checkpoint"}
            else:
                result = run_new_policy(config, previous, episode, spots, price_responses,
                                        solar, name)
            result["metrics"]["zero_solar_grid_charge_kwh"] = zero_solar_grid_charge(
                result, episode, config)
            result["wall_runtime_s"] = perf_counter()-policy_start
            entry["policies"][name] = result
            _write_json_atomic(output, record)
            print(group, key, name, round(result["metrics"]["adjusted_reward"], 5),
                  round(result["wall_runtime_s"], 2), flush=True)
        base = entry["policies"]["solar_persistence_original"]["metrics"]
        threshold = entry["policies"]["decision_threshold"]["metrics"]
        self_use = entry["policies"]["decision_self"]["metrics"]
        oracle = entry["policies"]["solar_oracle_offline"]["metrics"]
        denominator = oracle["adjusted_reward"]-base["adjusted_reward"]
        for value in entry["policies"].values():
            m = value["metrics"]
            m["adjusted_delta_vs_original_aud"] = m["adjusted_reward"]-base["adjusted_reward"]
            m["net_delta_vs_original_aud"] = m["reward"]-base["reward"]
            m["cash_delta_vs_original_aud"] = m["cash_flow"]-base["cash_flow"]
            m["adjusted_delta_vs_threshold_aud"] = m["adjusted_reward"]-threshold["adjusted_reward"]
            m["adjusted_delta_vs_self_aud"] = m["adjusted_reward"]-self_use["adjusted_reward"]
            m["oracle_opportunity_capture"] = (
                (m["adjusted_reward"]-base["adjusted_reward"])/denominator
                if denominator > .10 else None)
        _write_json_atomic(output, record)
    if stage in ("days", "all"):
        for scenario in ("observed", "capped"):
            for day, clocks in (("2025-09-20", ("18:45",)),
                                ("2025-11-26", ("12:00",))):
                key = f"{scenario}:{day}"
                if key in record["same_state"]:
                    continue
                previous, episode, _ = episodes[(scenario, day)]
                record["same_state"][key] = same_state_decisions(
                    config, previous, episode, prices[(scenario, day)], solar,
                    record["episodes"][key]["policies"]["solar_persistence_original"], clocks)
                _write_json_atomic(output, record)
    record["runtime_s"] += perf_counter()-start
    _write_json_atomic(output, record)
    return record


def finalize_checkpoint(output=RESULT):
    """Enrich a complete checkpoint using episode truth, without redoing forecasts."""
    record = json.loads(output.read_text(encoding="utf-8"))
    if len(record["episodes"]) != 11:
        raise ValueError("Expected six original scenarios and five 48-hour windows")
    config = __import__("solaralpha.solar_sim", fromlist=["Config"]).Config()
    for key, case in record["episodes"].items():
        if set(case["policies"]) != set(record["metadata"]["policies"]):
            raise ValueError(f"Incomplete episode {key}")
        if case["group"] == "original":
            _, episode, original_spot = load_day(
                case["day"], CAP if case["scenario"] == "capped" else None)
        else:
            _, episode, original_spot = load_window(case["day"])
        base = case["policies"]["solar_persistence_original"]["metrics"]
        threshold = case["policies"]["decision_threshold"]["metrics"]
        self_use = case["policies"]["decision_self"]["metrics"]
        oracle = case["policies"]["solar_oracle_offline"]["metrics"]
        denominator = oracle["adjusted_reward"]-base["adjusted_reward"]
        for entry in case["policies"].values():
            m = entry["metrics"]
            m["zero_solar_grid_charge_kwh"] = zero_solar_grid_charge(entry, episode, config)
            m["morning_06_capacity_headroom_kwh"] = morning_capacity_headroom(
                entry, episode, config)
            m.update(immediate_spike_export_headroom(entry, episode, original_spot, config))
            m["cash_delta_vs_original_aud"] = m["cash_flow"]-base["cash_flow"]
            m["net_delta_vs_original_aud"] = m["reward"]-base["reward"]
            m["adjusted_delta_vs_original_aud"] = m["adjusted_reward"]-base["adjusted_reward"]
            m["adjusted_delta_vs_threshold_aud"] = m["adjusted_reward"]-threshold["adjusted_reward"]
            m["adjusted_delta_vs_self_aud"] = m["adjusted_reward"]-self_use["adjusted_reward"]
            m["oracle_opportunity_capture"] = (m["adjusted_delta_vs_original_aud"]/denominator
                                                if denominator > .10 else None)
    _write_json_atomic(output, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "days", "windows", "all"), default="all")
    parser.add_argument("--output", type=Path, default=RESULT)
    parser.add_argument("--finalize", action="store_true",
                        help="enrich a completed checkpoint without rerunning forecasts")
    args = parser.parse_args()
    if args.finalize:
        finalize_checkpoint(args.output)
    else:
        run(args.stage, args.output)


if __name__ == "__main__":
    main()
