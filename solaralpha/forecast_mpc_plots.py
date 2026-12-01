"""Matplotlib plots for the frozen offline forecast/MPC comparison."""

import json
import os
from pathlib import Path

from solaralpha.historical_pipeline import ROOT

# Keep Matplotlib's font cache inside the writable project workspace.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
(ROOT / ".cache/matplotlib").mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.forecast_mpc_experiment import OUTPUT


PLOT_DIR = ROOT / "plots/forecasting/forecast_mpc_v1"
COLORS = {"decision_self": "#7f8c8d", "decision_threshold": "#198754",
          "evening_schedule": "#b07d3c", "persistence_mpc": "#d18a00",
          "direct": "#2563a6", "hybrid_fixed": "#8b5cf6",
          "hybrid_tuned": "#db2777", "tcn": "#e45826",
          "perfect_foresight": "#202b40"}
DISPLAY = {"decision_self": "Self-consumption", "decision_threshold": "Threshold",
           "evening_schedule": "Evening schedule", "persistence_mpc": "Persistence MPC",
           "direct": "Direct XGBoost", "hybrid_fixed": "Fixed hybrid",
           "hybrid_tuned": "Tuned hybrid", "tcn": "144-output TCN",
           "perfect_foresight": "Perfect foresight"}


def make_plots(results_path=OUTPUT, plot_dir=PLOT_DIR):
    payload = json.loads(Path(results_path).read_text(encoding="utf-8"))
    plot_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scenario, days in payload["results"].items():
        for day, result in days.items():
            prices = np.asarray(result["market"]["settlement_wholesale_aud_per_kwh"])
            hours = np.arange(len(prices)) / 12.0
            fig, axes = plt.subplots(6, 1, figsize=(14, 17), sharex=True,
                                     constrained_layout=True)
            axes[0].plot(hours, prices, color="black", linewidth=1.5, label="Realised wholesale")
            for name, values in result["forecast_h0"].items():
                axes[0].plot(hours, values, color=COLORS[name], alpha=0.78,
                             linewidth=0.95, label=DISPLAY[name])
            if prices.max() > 1.1:
                axes[0].set_yscale("symlog", linthresh=0.1)
            axes[0].set_ylabel("Realised and issued +0\nwholesale AUD/kWh")
            axes[0].legend(ncol=3, fontsize=8, loc="upper left")
            fields = (("soc", "Battery SOC", 100.0),
                      ("action_kw", "Battery action kW", 1.0),
                      ("import_kw", "Grid import kW", 1.0),
                      ("export_kw", "Grid export kW", 1.0),
                      ("cumulative_net_aud", "Cumulative net AUD", 1.0))
            for axis, (field, ylabel, factor) in zip(axes[1:], fields):
                for name, policy in result["policies"].items():
                    style = "--" if name in ("decision_self", "decision_threshold",
                                            "evening_schedule", "perfect_foresight") else "-"
                    axis.plot(hours, [row[field] * factor for row in policy["trace"]],
                              label=DISPLAY[name], color=COLORS[name], alpha=0.8,
                              linewidth=1.05, linestyle=style)
                axis.set_ylabel(ylabel)
                axis.grid(alpha=0.18)
            axes[-1].set_xlabel("Sydney local hour")
            axes[-1].set_xlim(0, 24)
            axes[-1].legend(ncol=3, fontsize=8, loc="upper left")
            fig.suptitle(f"Forecast-driven MPC: {day} Sydney, {scenario} wholesale prices\n"
                         "All actions settle at realised illustrative tariffs; internal terminal value $0.20/kWh")
            path = plot_dir / f"{scenario}_{day}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            paths.append(path)
    return paths


if __name__ == "__main__":
    for path in make_plots():
        print(path)
