"""Matplotlib figures and readable solar-proxy forecasting comparison."""

import json
import os
from pathlib import Path

_cache=Path(__file__).resolve().parents[2]/".cache/matplotlib"
_cache.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(_cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dataset import HORIZONS
from .evaluation import METHODS, OUTPUT, PLOTS, REPORT


def table(headers,rows):
    return "| "+" | ".join(headers)+" |\n| "+" | ".join("---" for _ in headers)+" |\n"+"\n".join(
        "| "+" | ".join(str(v) for v in row)+" |" for row in rows)+"\n"


def figures(result):
    PLOTS.mkdir(parents=True,exist_ok=True)
    meta=json.loads((OUTPUT/"model_metadata.json").read_text(encoding="utf-8"))
    curves=meta["learning_curve"]
    fig,ax=plt.subplots(figsize=(9,4))
    for key,label in (("validation_0","training"),("validation_1","Jan-Jun sampled tuning")):
        ax.plot(curves[key]["mae"],label=label)
    ax.axvline(meta["best_iteration"],color="black",linestyle="--",label="selected tree")
    ax.set(xlabel="Boosting iteration",ylabel="Raw MAE (kW)",title="Solar XGBoost learning curve")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(PLOTS/"learning_curve.png",dpi=150);plt.close(fig)

    scores=result["reused_evaluation"]["metrics"]
    for key,ylabel,file in (("per_horizon_mae_kw","MAE (kW)","horizon_mae.png"),
                             ("per_horizon_rmse_kw","RMSE (kW)","horizon_rmse.png")):
        fig,ax=plt.subplots(figsize=(10,5))
        for name in METHODS:
            ax.plot(HORIZONS,scores[name][key],label=name)
        ax.set(xlabel="Forecast offset (minutes)",ylabel=ylabel,
               title="Reused development solar-proxy errors, identical origins")
        ax.grid(alpha=.2);ax.legend(ncol=2)
        fig.tight_layout();fig.savefig(PLOTS/file,dpi=150);plt.close(fig)

    # Representative previously selected development days, one 07:00 local issue each.
    for day,example in result["examples"].items():
        fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
        x=np.arange(144)/12+7
        axes[0].plot(x,example["actual_kw"],color="black",linewidth=2,label="realised proxy")
        for name in METHODS:
            axes[0].plot(x,example["predicted_kw"][name],label=name,alpha=.85)
        axes[0].set(ylabel="Modeled solar AC kW",title=f"{day}: forecasts issued 07:00 Sydney")
        axes[0].legend(ncol=3,fontsize=8);axes[0].grid(alpha=.2)
        axes[1].plot(x,example["cloud_pct"],color="grey")
        axes[1].set(xlabel="Sydney local hour",ylabel="Retrospective ERA5 cloud (%)")
        axes[1].grid(alpha=.2);fig.tight_layout()
        fig.savefig(PLOTS/f"day_{day}.png",dpi=150);plt.close(fig)

    # The three stored trajectories show physical distributions without saving
    # millions of overlapping per-origin predictions as Git artifacts.
    actual=np.concatenate([np.asarray(e["actual_kw"]) for e in result["examples"].values()])
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].hist(actual,bins=np.arange(0,10.5,.25),histtype="step",label="realised")
    for name in ("previous_local_day","training_profile","solar_xgb_v1"):
        predicted=np.concatenate([np.asarray(e["predicted_kw"][name]) for e in result["examples"].values()])
        axes[0].hist(predicted,bins=np.arange(0,10.5,.25),histtype="step",label=name)
        axes[1].hist(predicted-actual,bins=np.arange(-8,8.25,.25),histtype="step",label=name)
    axes[0].set(xlabel="Modeled solar power (kW)",ylabel="Count",title="Three displayed trajectories")
    axes[1].set(xlabel="Prediction − realised (kW)",ylabel="Count",title="Displayed residuals")
    for ax in axes:ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(PLOTS/"displayed_distributions.png",dpi=150);plt.close(fig)


def render(result):
    audit=result["source_audit"]
    selection=result["selection"]["selected"]
    lines=["# Initial solar-proxy forecasting benchmark", "",
           "This is an **offline development comparison**. The output is a modeled AC solar proxy, "
           "not the home's metered generation. [Fixed experiment design](SOLAR_FORECAST_EXPERIMENT_SPEC.md) "
           "and [feature dictionary](SOLAR_FEATURE_DICTIONARY.md). "
           "No solar forecast was connected to MPC, and the December 2025–February 2026 held-out "
           "period was not read.", "",
           "## Source audit and availability", "",
           f"The January 2023–November 2025 processed history contains {audit['intervals']:,} "
           "ordered five-minute UTC interval starts. All 35 monthly quality reports have zero "
           "missing, duplicate and invalid source intervals. The proxy spans "
           f"{audit['minimum_kw']:.3f}–{audit['maximum_kw']:.3f} kW; "
           f"{audit['zero_fraction']:.1%} of rows are zero. It is "
           "`min(10 kW, 10 kW × 0.83 × ERA5 shortwave_W/m² / 1000)`, with an hourly "
           "preceding-hour irradiance mean repeated in 12 five-minute rows. "
           f"Within-hour power changes in the processed proxy: {audit['hourly_proxy_changes_within_hour']}. "
           "A 10 kW panel/inverter cap and 0.83 irradiance derate are hypothetical; tilt, "
           "shade, temperature response and inverter clipping details are absent. "
           "The weather is retrospective ERA5 reanalysis, not an archived issued forecast; "
           "the actual household telemetry is not present. The historical proxy is used "
           "as an optimistic stand-in for completed telemetry at `t−5 min`, while future "
           "weather never enters model inputs. Its real-time publication delay is unverified.", "",
           "UTC orders the intervals. Sydney local month/hour and the previous local day "
           "use `Australia/Sydney` daylight-saving rules; a missing or ambiguous previous-day "
           f"wall-clock source falls back to a completed UTC-minus-24-hour source "
           f"({audit['dst_previous_day_fallback_intervals']} source intervals). "
           "Approximate deterministic solar geometry uses Sydney latitude −33.87°, longitude "
           "151.21°E and the target UTC hour midpoint, matching the proxy's hourly mean. "
           "The deterministic night mask can disagree with hourly ERA5 averages near dawn/dusk.", "",
           "## Methods and mathematical roles", "",
           "Each forecast issues 144 values for exact five-minute starts `t` through `t+715 min`. "
           "Persistence repeats the completed `t−5 min` reading; previous-day persistence uses "
           "the same target local clock from a completed prior day; the month/hour profile "
           "is a median fitted only on 2023–2024. The clear-sky-adjusted baseline uses "
           "`clip(solar_last / clear_last, 0, 1.5) × clear_target`, and falls back to "
           "the training profile when the latest clear-sky denominator is under 0.5 kW. "
           "These baselines encode increasing seasonal/physical structure but no future weather.", "",
           "One XGBoost model learns `solar_hat = f(completed solar lags and rolling summaries, "
           "previous-day target solar, training profile, target solar geometry/calendar, "
           "horizon minutes)`. It uses 20 ordered numerical features and direct absolute-error "
           "regression. Each tree adds a correction to the prior ensemble; MAE loss targets "
           "the conditional median more than rare high-output extremes. Its raw output is "
           "clipped to [0,10] kW and zeroed at deterministic night. Training selected one "
           "rotating five-minute phase per hour to bound memory, while all eligible five-minute "
           "origins are compared in tuning and reused evaluation. The current interval's "
           "proxy and all target-time irradiance/cloud/temperature are labels or retrospective "
           "diagnostics only.", "",
           "## Matched scores", "",
           f"Tuning-only provisional selection: **{selection}**, by lowest mean MAE "
           "across 144 horizons on the same eligible five-minute origins. July–November was "
           "examined in earlier project work and is reused development evaluation, not a fresh test.", ""]
    for part,label in (("tuning","January–June tuning"),("reused_evaluation","July–November reused evaluation")):
        section=result[part]
        rows=[]
        for name in METHODS:
            m=section["metrics"][name]
            rows.append((name,f"{m['mae_kw']:.4f}",f"{m['rmse_kw']:.4f}",
                         f"{m['bias_kw']:.4f}",f"{m['daylight']['mae_kw']:.4f}",
                         f"{m['clear']['mae_kw']:.4f}",f"{m['cloudy']['mae_kw']:.4f}",
                         f"{m['daily_energy']['mae_kwh']:.3f}",
                         f"{m['daily_energy']['bias_kwh']:.3f}",
                         f"{m['sunrise_first_hour']['mae_kw']:.3f}",
                         f"{m['sunset_last_hour']['mae_kw']:.3f}",
                         f"{m['ramp_up']['mae_kw']:.3f}",f"{m['ramp_down']['mae_kw']:.3f}"))
        lines += [f"### {label}","",
                  f"Common origins: {section['origins']:,}; forecast/target pairs: "
                  f"{section['origins']*144:,}. Daylight is deterministic positive solar elevation. "
                  "Cloud groups use **realised** ERA5 cloud only for retrospective scoring; "
                  "ramp groups require actual five-minute change of at least ±0.5 kW. "
                  "Daily energy pairs 00:00 and 12:00 local forecasts on complete 24-hour "
                  "Sydney days; DST transition days are excluded.","",
                  table(("Method","MAE kW","RMSE kW","Bias kW","Daylight MAE",
                         "Clear MAE","Cloudy MAE","Daily energy MAE kWh",
                         "Daily bias kWh","Sunrise MAE","Sunset MAE",
                         "Ramp-up MAE","Ramp-down MAE"),rows),""]
    section=result["reused_evaluation"]["metrics"]
    lines += ["### Every forecast horizon: reused evaluation","",
              "All methods use the same 43,909 origins at every offset. Full numeric "
              "tuning and evaluation vectors, including per-horizon bias, are also saved "
              "in `models/solar_forecast_v1/results.json`.","",
              table(("Offset min",)+tuple(f"{n} MAE/RMSE kW" for n in METHODS),
                    [(h,)+tuple(f"{section[n]['per_horizon_mae_kw'][i]:.3f}/"
                                 f"{section[n]['per_horizon_rmse_kw'][i]:.3f}"
                                 for n in METHODS)
                     for i,h in enumerate(HORIZONS)]),""]
    rows=[]
    for name in METHODS:
        m=section[name]
        rows.append((name,m["night_actual_positive_intervals"],
                     m["night_forecast_positive_intervals"],
                     m["ramp_up"]["count"],f"{m['ramp_up_direction_hit']:.1%}",
                     m["ramp_down"]["count"],f"{m['ramp_down_direction_hit']:.1%}"))
    times=result["reused_evaluation"]["runtime"]
    lines += ["### Night, ramps and computational cost","",
              table(("Method","Actual positive at geometric night","Forecast positive at night",
                     "Up-ramp labels","Up direction hit","Down-ramp labels","Down direction hit"),rows),"",
              f"XGBoost fit: {result['model']['training_runtime_s']:.1f} s; "
              f"selected iteration {result['model']['best_iteration']}; "
              f"saved model {result['model']['model_bytes']:,} bytes. "
              f"Prepared-input inference on {result['reused_evaluation']['origins']:,} "
              f"144-point decisions: {times['model_inference_s']:.2f} s total, "
              f"{1000*times['model_inference_s']/result['reused_evaluation']['origins']:.2f} ms/decision; "
              f"feature construction {times['feature_construction_s']:.2f} s and "
              f"four baseline constructions together {times['baselines_s']:.2f} s. "
              "These are offline batch timings, not end-to-end live latency. The best tree "
              "reached the 250-tree budget, so the curve does not establish a fully converged fit.","",
              "## Figures and interpretation","",
              "[Learning curve](../plots/forecasting/solar_v1/learning_curve.png), "
              "[MAE by horizon](../plots/forecasting/solar_v1/horizon_mae.png), "
              "[RMSE by horizon](../plots/forecasting/solar_v1/horizon_rmse.png), "
              "[displayed prediction/residual distributions](../plots/forecasting/solar_v1/displayed_distributions.png), "
              "and [July](../plots/forecasting/solar_v1/day_2025-07-04.png), "
              "[September](../plots/forecasting/solar_v1/day_2025-09-20.png), "
              "[November](../plots/forecasting/solar_v1/day_2025-11-26.png) "
              "07:00 Sydney trajectories. The distribution plot contains only these three "
              "displayed trajectories, not the full evaluation distribution.","",
              "**Measured comparison.** XGBoost improves tuning MAE from 0.307 kW for "
              "clear-sky-adjusted persistence to 0.288 kW; the ordering persists on "
              "reused evaluation at 0.320 versus 0.299 kW. Reused daylight MAE is "
              "0.650 versus 0.608 kW, and cloudy-target MAE is 0.897 versus "
              "0.821 kW. The clear-condition MAEs are nearly tied (0.470 baseline "
              "versus 0.475 XGBoost). The simpler clear-sky baseline has a slightly "
              "better 152-day daily-energy MAE, 4.53 versus 4.67 kWh. Thus lower "
              "five-minute MAE does not imply better whole-day energy prediction. "
              "Raw latest-reading persistence is weak at longer horizons because "
              "a night or morning reading does not describe midday generation.","",
              "**What the plots reveal.** The September trajectory is an easy, fairly "
              "clear day: several methods follow the deterministic daily shape. "
              "On 26 November the realised proxy drops and recovers within the "
              "afternoon while the 07:00 forecasts remain smoother; the model had "
              "no future cloud forecast. This is a qualitative example, not a causal "
              "ablation. The apparent high ramp-direction hit rates largely reflect "
              "predictable hour-boundary steps in an hourly repeated proxy; they do "
              "not demonstrate five-minute cloud-ramp skill. The all-origin scores "
              "contain many overlapping trajectories, so millions of forecast/target "
              "pairs are strongly dependent observations.","",
              "The target remains an **hourly repeated proxy**. A 144-point forecast has "
              "five-minute timestamps but no independent sub-hourly information in its label. "
              "A strong score here cannot validate fast cloud ramps or rooftop generation. "
              "Historical ERA5 revision/publication timing, simplified clear-sky geometry, "
              "local-day DST fallbacks and the synthetic 10 kW panel assumption limit transfer. "
              "The provisional model is a forecasting comparison only; financial value and "
              "household telemetry performance have not been established.",""]
    return "\n".join(lines)


def write_report(result):
    figures(result)
    REPORT.write_text(render(result),encoding="utf-8")
    print("Wrote",REPORT,flush=True)
