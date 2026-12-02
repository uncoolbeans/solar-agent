"""Offline five-window perfect-foresight and trading-economics audit."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_bottleneck import EVALUATE_WINDOWS, TUNE_WINDOWS, load_window
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.perfect_foresight import optimize_episode
from solaralpha.solar_sim import Config


SOURCE = ROOT / "data/derived/solar_mpc_v1/results.json"
OUTPUT = ROOT / "data/derived/economic_opportunity_v1/results.json"
SPEC = ROOT / "data/ECONOMIC_DEMAND_EXPERIMENT_SPEC.md"
POLICIES = ("decision_self", "decision_threshold", "solar_persistence_original",
            "solar_clear_adjusted", "solar_xgb_v1", "solar_hybrid_tuned",
            "solar_oracle_offline")
WINDOWS = TUNE_WINDOWS + EVALUATE_WINDOWS


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def no_battery(episode, config):
    totals = dict(cash_flow=0.0, import_kwh=0.0, export_kwh=0.0,
                  curtailed_kwh=0.0, import_cost=0.0, export_revenue=0.0)
    for obs in episode:
        deficit = obs.load_kw - obs.solar_kw
        imp = max(0.0, deficit)*config.dt
        exp = min(config.export_kw, max(0.0, -deficit))*config.dt
        curt = max(0.0, -deficit-config.export_kw)*config.dt
        totals["import_kwh"] += imp
        totals["export_kwh"] += exp
        totals["curtailed_kwh"] += curt
        totals["import_cost"] += imp*obs.buy_price
        totals["export_revenue"] += exp*obs.sell_price
    totals["cash_flow"] = totals["export_revenue"]-totals["import_cost"]
    totals["wear"] = totals["throughput_kwh"] = 0.0
    totals["reward"] = totals["adjusted_reward"] = totals["cash_flow"]
    totals["final_soc"] = None
    return totals


def validate_saved_policy(config, episode, entry):
    actions = [row["action_kw"] for row in entry["trace"]]
    if len(actions) != len(episode):
        raise ValueError("Saved policy trace length differs")
    replay, rows = run_episode(config, episode, lambda _v, _c, i: actions[i],
                               terminal_value_per_kwh=.20)
    for key in ("cash_flow", "reward", "adjusted_reward", "import_kwh",
                "export_kwh", "curtailed_kwh", "wear", "final_soc"):
        if abs(replay[key]-entry["metrics"][key]) > 2e-5:
            raise ValueError(f"Saved policy replay differs: {key}")
    if max(abs(row[1]["power_kw"]-actions[i]) for i, row in enumerate(rows)) > 2e-5:
        raise ValueError("Saved actions cannot be executed")
    return replay


def screen_opportunities(episode, spot, config):
    eta = config.eta_charge*config.eta_discharge
    buy = np.asarray([x.buy_price for x in episode])
    sell = np.asarray([x.sell_price for x in episode])
    solar = np.asarray([x.solar_kw for x in episode])
    load = np.asarray([x.load_kw for x in episode])
    # Ex-post, unconstrained 12-hour resale screen, not executable dispatch.
    steps = round(12/config.dt)
    best_future = np.asarray([sell[i+1:min(len(sell), i+steps+1)].max()
                              if i+1 < len(sell) else np.nan
                              for i in range(len(sell))])
    best_future_avoided_buy = np.asarray([
        buy[i+1:min(len(buy),i+steps+1)][(load-solar)[i+1:min(len(buy),i+steps+1)] > 0].max()
        if i+1 < len(buy) and np.any((load-solar)[i+1:min(len(buy),i+steps+1)] > 0)
        else np.nan for i in range(len(buy))])
    grid_margin = eta*(best_future-config.wear_per_kwh)-buy
    solar_margin = eta*(best_future-config.wear_per_kwh)-sell
    grid_avoid_margin = eta*(best_future_avoided_buy-config.wear_per_kwh)-buy
    solar_avoid_margin = eta*(best_future_avoided_buy-config.wear_per_kwh)-sell
    headroom = np.maximum(0, solar-load-config.export_kw)*config.dt
    return {
        "eta_round_trip": eta,
        "grid_charge_screen_intervals": int(np.count_nonzero(grid_margin > 1e-9)),
        "grid_charge_screen_max_margin_aud_per_input_kwh": float(np.nanmax(grid_margin)),
        "solar_store_screen_intervals": int(np.count_nonzero((solar > load) & (solar_margin > 1e-9))),
        "grid_import_avoidance_screen_intervals": int(np.count_nonzero(grid_avoid_margin > 1e-9)),
        "solar_import_avoidance_screen_intervals": int(np.count_nonzero((solar > load) & (solar_avoid_margin > 1e-9))),
        "negative_spot_intervals": int(np.count_nonzero(np.asarray(spot) < 0)),
        "export_saturation_without_battery_intervals": int(np.count_nonzero(headroom > 1e-9)),
        "export_saturation_without_battery_kwh": float(headroom.sum()),
        "solar_kwh": float(solar.sum()*config.dt),
        "load_kwh": float(load.sum()*config.dt),
        "buy_price_quantiles": np.quantile(buy, [0, .1, .5, .9, 1]).tolist(),
        "sell_price_quantiles": np.quantile(sell, [0, .1, .5, .9, 1]).tolist(),
        "grid_resale_break_even_future_sell_at_median_buy":
            float(np.median(buy)/eta+config.wear_per_kwh),
        "solar_resale_break_even_future_sell_at_median_sell":
            float(np.median(sell)/eta+config.wear_per_kwh),
    }


def run(output=OUTPUT, *, time_limit_s=900):
    saved = json.loads(SOURCE.read_text(encoding="utf-8"))
    if saved["metadata"]["internal_terminal_value"] != .15 or saved["metadata"]["evaluation_terminal_value"] != .20:
        raise ValueError("Saved MPC economics changed")
    meta = {"source_sha256": file_hash(SOURCE), "spec_sha256": file_hash(SPEC),
            "optimizer_sha256": file_hash(ROOT/"solaralpha/perfect_foresight.py"),
            "runner_sha256": file_hash(ROOT/"solaralpha/economic_opportunity.py"),
            "windows": WINDOWS, "terminal_value_aud_per_kwh": .20,
            "held_out": "December 2025-February 2026 untouched"}
    if output.exists():
        result = json.loads(output.read_text(encoding="utf-8"))
        if result["metadata"] != meta:
            raise ValueError("Economic audit checkpoint identity differs")
    else:
        result = {"metadata": meta, "windows": {}}
    config = Config()
    for day in WINDOWS:
        if day in result["windows"]:
            continue
        start = perf_counter()
        _prior, episode, spot = load_window(day)
        policies = {name: validate_saved_policy(config, episode,
                    saved["episodes"][day]["policies"][name]) for name in POLICIES}
        solved = optimize_episode(config, episode, time_limit_s=time_limit_s,
                                  terminal_value_per_kwh=.20)
        if not solved.proven_optimal or solved.relative_gap > 1e-7 or not solved.replay_agrees:
            raise RuntimeError(f"Uncertified whole-episode solve {day}: {solved.status}, gap={solved.relative_gap}, replay={solved.max_replay_error}")
        no_batt = no_battery(episode, config)
        optimum = solved.metrics["adjusted_reward"]
        original = policies["solar_persistence_original"]["adjusted_reward"]
        threshold = policies["decision_threshold"]["adjusted_reward"]
        spot = np.asarray(spot)
        screen = screen_opportunities(episode, spot, config)
        result["windows"][day] = {
            "group": saved["episodes"][day]["group"],
            "labels": {"negative_price": bool(np.any(spot < 0)),
                       "ordinary_nonnegative": bool(np.all((spot >= 0)&(spot <= 1))),
                       "low_solar": screen["solar_kwh"] < screen["load_kwh"]},
            "spot_min_max_aud_per_kwh": [float(spot.min()), float(spot.max())],
            "policies": policies, "no_battery": no_batt,
            "milp": {"metrics": solved.metrics, "status": solved.status,
                     "objective": solved.objective, "objective_bound": solved.objective_bound,
                     "relative_gap": solved.relative_gap, "replay_agrees": solved.replay_agrees,
                     "max_replay_error": solved.max_replay_error,
                     "solver_runtime_s": solved.solver_runtime_s,
                     "total_runtime_s": solved.total_runtime_s,
                     "solver_version": solved.solver_version,
                     "actions_kw": solved.actions_kw},
            "opportunity_above_provisional_aud": optimum-original,
            "opportunity_above_threshold_aud": optimum-threshold,
            "opportunity_above_no_battery_aud": optimum-no_batt["adjusted_reward"],
            "economic_screen": screen,
            "audit_runtime_s": perf_counter()-start,
        }
        _write_json_atomic(output, result)
        print(day, solved.status, round(solved.relative_gap, 9),
              round(optimum, 4), round(optimum-original, 4), flush=True)
    return result


if __name__ == "__main__":
    run()
