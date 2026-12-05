"""Matplotlib diagnostics for the bounded advanced price experiment."""

import json
import os

from solaralpha.historical_pipeline import ROOT, sydney_zone

_cache=ROOT/".cache/matplotlib"
_cache.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(_cache))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .advanced_price_experiment import HORIZONS,OUT


PLOTS=ROOT/"plots/forecasting/advanced_price_v1"
COLORS={"direct":"#3569ab","full":"#dd7c20","mean":"#53a251",
        "quantile_median":"#9a60a4","bayesian_online":"#c34f51"}


def _load(part):
    path=OUT/f"{part}_scores.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    tune=_load("tune")
    evaluate=_load("evaluate")
    if tune is None:
        raise ValueError("Score the tuning partition first")
    PLOTS.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    for name in COLORS:
        for part,report,style in (("tuning",tune,"-"),("reused evaluation",evaluate,"--")):
            if report is None:
                continue
            y=[report["horizons"][str(h)]["point"][name]["mae"] for h in HORIZONS]
            ax.plot(HORIZONS,y,style,marker="o",color=COLORS[name],label=f"{name} {part}")
    ax.set(xlabel="Target offset from decision (minutes)",ylabel="MAE (AUD/kWh)",
           title="Matched sparse-horizon point forecast errors")
    ax.legend(fontsize=7,ncol=2)
    fig.savefig(PLOTS/"mae_by_horizon.png",dpi=160)
    plt.close(fig)

    for part,report in (("tune",tune),("evaluate",evaluate)):
        if report is None:
            continue
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
        for name,label in (("quantile","XGBoost quantiles"),
                           ("bayesian_frozen_quantiles","Bayesian frozen"),
                           ("bayesian_online_quantiles","Bayesian online")):
            scores=[report["horizons"][str(h)]["distribution"][name] for h in HORIZONS]
            axes[0].plot(HORIZONS,[s["coverage_10_90"] for s in scores],marker="o",label=label)
            axes[1].plot(HORIZONS,[s["width_10_90"] for s in scores],marker="o",label=label)
        axes[0].axhline(.8,ls=":",color="black",label="Nominal 80%")
        axes[0].set(xlabel="Target offset (minutes)",ylabel="Empirical 10–90 coverage",ylim=(0,1))
        axes[1].set(xlabel="Target offset (minutes)",ylabel="Mean 10–90 width (AUD/kWh)")
        axes[0].legend(fontsize=8)
        label="tuning" if part=="tune" else "reused development evaluation"
        fig.suptitle(f"Marginal predictive intervals: {label}")
        fig.savefig(PLOTS/f"interval_calibration_{part}.png",dpi=160)
        plt.close(fig)

    if evaluate is None:
        return
    with np.load(OUT/"evaluate_pred_h060.npz") as saved:
        actual=saved["actual"].copy()
        epoch=saved["origin_epoch_s"].copy()
        direct=saved["direct"].copy()
        full=saved["full"].copy()
        quantile=saved["quantile"].copy()
    from datetime import datetime,timezone
    local=[datetime.fromtimestamp(int(t),timezone.utc).astimezone(sydney_zone())
           for t in epoch]
    dates=np.asarray([t.date().isoformat() for t in local])
    negative_day=max(np.unique(dates),key=lambda day:int(np.count_nonzero((dates==day)&(actual<0))))
    days=("2025-08-08",negative_day,"2025-11-26")
    labels=("fixed ordinary/reused financial day","retrospectively most negative-price origins",
            "fixed previously studied spike day")
    for day,label in zip(days,labels):
        mask=dates==day
        if not mask.any():
            continue
        x=np.asarray([t.hour+t.minute/60 for t,use in zip(local,mask) if use])
        fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
        ax.fill_between(x,quantile[mask,0],quantile[mask,4],color="gray",alpha=.25,
                        label="XGBoost 10–90% marginal band")
        ax.plot(x,actual[mask],color="black",lw=1,label="Realised +60m price")
        ax.plot(x,direct[mask],color=COLORS["direct"],lw=1,label="Frozen direct median")
        ax.plot(x,full[mask],color=COLORS["full"],lw=1,label="Six-feature median")
        ax.set(xlabel="Sydney local decision hour",ylabel="Price (AUD/kWh)",
               title=f"+60-minute forecasts from {day}: {label}")
        ax.legend(fontsize=8)
        fig.savefig(PLOTS/f"day_{day}.png",dpi=160)
        plt.close(fig)


if __name__=="__main__":
    main()
