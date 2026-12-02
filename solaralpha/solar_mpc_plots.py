"""Scientific figures for the frozen solar-forecast/MPC development comparison."""

import json
import os

from solaralpha.historical_pipeline import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
(ROOT / ".cache/matplotlib").mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.forecast_mpc_experiment import load_day
from solaralpha.solar_mpc_experiment import RESULT


PLOT_DIR = ROOT / "plots/forecasting/solar_mpc_v1"
COLORS = {"solar_persistence_original": "#bf7900",
          "solar_persistence_masked": "#9467bd",
          "solar_clear_adjusted": "#198754",
          "solar_xgb_v1": "#2563a6",
          "solar_hybrid_tuned": "#d63384",
          "solar_oracle_offline": "#222222",
          "decision_threshold": "#8b5e3c",
          "decision_self": "#7f8c8d"}
NAMES = {"solar_persistence_original": "Original persistence",
         "solar_persistence_masked": "Night-masked persistence",
         "solar_clear_adjusted": "Clear-sky adjusted",
         "solar_xgb_v1": "Solar XGBoost",
         "solar_hybrid_tuned": "Tuning hybrid",
         "solar_oracle_offline": "Offline solar oracle",
         "decision_threshold": "Threshold",
         "decision_self": "Self-consumption"}


def _solar_trajectories(day, methods):
    """Read only the saved model and completed history for a displayed 07:00 issue."""
    from datetime import datetime, timezone
    from solaralpha.solar_forecasting.dataset import baseline_predictions, load_data
    from solaralpha.solar_forecasting.interface import SolarForecaster, SolarRequest
    from solaralpha.solar_mpc_experiment import SELECTION
    data = load_data()
    zone = __import__("solaralpha.historical_pipeline", fromlist=["sydney_zone"]).sydney_zone()
    t = datetime.fromisoformat(day).replace(hour=7, tzinfo=zone).astimezone(timezone.utc)
    index = data.times.index(t)
    request = SolarRequest(t, data.times[index-300],
                           tuple(float(v) for v in data.solar[index-300:index]), t)
    baseline = baseline_predictions(data, np.asarray([index]))
    xgb = SolarForecaster.from_saved().forecast(request).predicted_solar_kw
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))["decision"]
    predictions = {"solar_persistence_original": np.full(144, data.solar[index-1]),
                   "solar_persistence_masked": baseline["latest_persistence"][0],
                   "solar_clear_adjusted": baseline["clear_adjusted_persistence"][0],
                   "solar_xgb_v1": np.asarray(xgb),
                   "solar_oracle_offline": data.solar[index:index+144]}
    if selection["constructed"]:
        k = selection["crossover_steps"]
        predictions["solar_hybrid_tuned"] = np.concatenate(
            (predictions["solar_clear_adjusted"][:k], predictions["solar_xgb_v1"][k:]))
    return predictions


def make_plots(results_path=RESULT, plot_dir=PLOT_DIR):
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    plot_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scenario, day in (("observed", "2025-07-04"),
                          ("observed", "2025-09-20"),
                          ("observed", "2025-11-26"),
                          ("capped", "2025-11-26")):
        key = f"{scenario}:{day}"
        case = payload["episodes"][key]
        _, episode, _ = load_day(day, 1.10 if scenario == "capped" else None)
        hours = np.arange(len(episode))/12
        trajectories = _solar_trajectories(day, payload["metadata"]["policies"])
        fig, axes = plt.subplots(6, 1, figsize=(14, 17), sharex=True,
                                 constrained_layout=True)
        actual = np.asarray([obs.solar_kw for obs in episode])
        axes[0].plot(hours, actual, color="black", linewidth=1.6,
                     label="Realised modeled solar proxy")
        issue = 7*12
        for name, values in trajectories.items():
            if name == "solar_oracle_offline":
                continue
            axes[0].plot(hours[issue:issue+144], values, label=NAMES[name],
                         color=COLORS[name], linewidth=1.1, alpha=.8)
        axes[0].set_ylabel("Solar kW\n07:00 issued forecast")
        axes[0].legend(ncol=3, fontsize=8)
        fields = (("soc", "Battery SOC %", 100),
                  ("action_kw", "Executed battery kW", 1),
                  ("import_kw", "Grid import kW", 1),
                  ("export_kw", "Grid export kW", 1),
                  ("cumulative_net_aud", "Cumulative net AUD", 1))
        for axis, (field, label, factor) in zip(axes[1:], fields):
            for name, entry in case["policies"].items():
                axis.plot(hours, [point[field]*factor for point in entry["trace"]],
                          color=COLORS[name], label=NAMES[name], linewidth=1,
                          linestyle="--" if name in ("decision_threshold", "decision_self") else "-",
                          alpha=.85)
            axis.set_ylabel(label)
            axis.grid(alpha=.2)
        axes[-1].legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel("Sydney local hour")
        axes[-1].set_xlim(0, 24)
        fig.suptitle(f"Solar forecast into fixed 12-hour MPC: {day}, {scenario}\n"
                     "Price hybrid, load, tariff and battery settings are matched")
        path = plot_dir/f"{scenario}_{day}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    cases = payload["episodes"]
    labels = ("Observed three days", "Capped three days",
              "Three tuning windows", "Two reused eval windows")
    keys = (("observed:2025-07-04", "observed:2025-09-20", "observed:2025-11-26"),
            ("capped:2025-07-04", "capped:2025-09-20", "capped:2025-11-26"),
            ("2025-02-10", "2025-02-20", "2025-05-21"),
            ("2025-08-08", "2025-10-11"))
    methods = payload["metadata"]["policies"]
    matrix = np.asarray([[sum(cases[key]["policies"][name]["metrics"]["adjusted_reward"]
                              for key in group) for name in methods] for group in keys])
    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    x = np.arange(len(labels))
    width = .8/len(methods)
    for j, name in enumerate(methods):
        ax.bar(x-.4+(j+.5)*width, matrix[:, j], width, label=NAMES[name],
               color=COLORS[name])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Terminal-adjusted reward AUD per episode group")
    ax.set_title("Matched solar-input comparisons; development episodes only")
    ax.legend(ncol=4, fontsize=8)
    path = plot_dir/"group_adjusted_reward.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(path)
    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    difference = matrix - matrix[:, [methods.index("solar_persistence_original")]]
    compared = [name for name in methods if name not in
                ("solar_persistence_original", "decision_self")]
    width = .8/len(compared)
    for j, name in enumerate(compared):
        ax.bar(x-.4+(j+.5)*width, difference[:, methods.index(name)], width,
               label=NAMES[name], color=COLORS[name])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Adjusted reward difference from original persistence AUD")
    ax.set_title("Incremental solar-input value; development episodes only\n"
                 "Self-consumption is omitted here for scale; full values are in the report")
    ax.legend(ncol=4, fontsize=8)
    path = plot_dir/"group_delta_vs_original.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(path)
    return paths


if __name__ == "__main__":
    for path in make_plots():
        print(path)
