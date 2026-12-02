"""Matplotlib figures for the offline opportunity and demand milestones."""

import json
import os

from solaralpha.historical_pipeline import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.mpc_bottleneck import load_window
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_sim import Config


OUT = ROOT/"plots/economic_demand_v1"


def economic_plots():
    records=json.loads((ROOT/"data/derived/economic_opportunity_v1/results.json").read_text(encoding="utf-8"))["windows"]
    OUT.mkdir(parents=True,exist_ok=True)
    days=list(records)
    names=("no_battery","decision_threshold","solar_persistence_original",
           "solar_clear_adjusted","solar_xgb_v1","solar_hybrid_tuned",
           "solar_oracle_offline","milp")
    labels=("No battery","Threshold","Provisional MPC","Clear solar MPC",
            "Solar XGB MPC","Solar hybrid MPC","Solar oracle MPC","Whole-episode MILP")
    x=np.arange(len(days));fig,ax=plt.subplots(figsize=(13,6))
    width=.095
    for j,(name,label) in enumerate(zip(names,labels)):
        values=[records[d][name]["metrics"]["adjusted_reward"] if name=="milp" else
                records[d]["no_battery"]["adjusted_reward"] if name=="no_battery" else
                records[d]["policies"][name]["adjusted_reward"] for d in days]
        ax.bar(x+(j-3.5)*width,values,width,label=label)
    ax.set_xticks(x,days);ax.set_ylabel("48-hour adjusted reward (AUD)")
    ax.set_title("Development windows: common equipment except no-battery reference")
    ax.axhline(0,color="black",lw=.6);ax.legend(ncol=2,fontsize=8)
    fig.tight_layout();fig.savefig(OUT/"opportunity_by_window.png",dpi=160);plt.close(fig)
    for day in ("2025-08-08","2025-10-11"):
        record=records[day]
        _,episode,_=load_window(day)
        actions=record["milp"]["actions_kw"]
        _,rows=run_episode(Config(),episode,lambda _v,_c,i:actions[i],terminal_value_per_kwh=.20)
        milp={"soc":np.asarray([r[1]["soc"] for r in rows]),
              "action":np.asarray(actions),
              "cumulative":np.cumsum([r[1]["reward"] for r in rows]),
              "import":np.asarray([r[1]["import_kwh"] for r in rows])}
        fig,axes=plt.subplots(4,1,figsize=(12,9),sharex=True)
        # The checkpoint stores verified metrics; original traces live in source.
        source=json.loads((ROOT/"data/derived/solar_mpc_v1/results.json").read_text(encoding="utf-8"))
        for name,label in (("solar_persistence_original","Provisional MPC"),
                           ("solar_xgb_v1","Solar XGB MPC")):
            trace=source["episodes"][day]["policies"][name]["trace"]
            axes[0].plot([r["soc"] for r in trace],label=label)
            axes[1].plot([r["action_kw"] for r in trace],label=label,alpha=.8)
            axes[2].plot([r["import_kw"] for r in trace],label=label,alpha=.8)
            axes[3].plot([r["cumulative_net_aud"] for r in trace],label=label)
        axes[0].plot(milp["soc"],label="Whole-episode MILP",ls="--")
        axes[1].plot(milp["action"],label="Whole-episode MILP",ls="--")
        axes[2].plot(milp["import"]*12,label="Whole-episode MILP",ls="--")
        axes[3].plot(milp["cumulative"],label="Whole-episode MILP",ls="--")
        for ax,ylabel in zip(axes,("SOC fraction","Action kW (+ charge)","Grid import kW","Cumulative net AUD")):
            ax.set_ylabel(ylabel);ax.grid(alpha=.2)
        axes[0].legend(ncol=3,fontsize=8);axes[-1].set_xlabel("Five-minute interval")
        fig.suptitle(f"{day}: terminal adjustment applies only at episode end")
        fig.tight_layout();fig.savefig(OUT/f"dispatch_{day}.png",dpi=160);plt.close(fig)


def demand_plots():
    directory=ROOT/"data/models/demand_forecast_v1"
    meta=json.loads((directory/"model_metadata.json").read_text(encoding="utf-8"))
    result=json.loads((directory/"results.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4))
    curve=meta["learning_curve"]
    ax.plot(curve["validation_0"]["mae"],label="Training")
    ax.plot(curve["validation_1"]["mae"],label="Tuning")
    ax.axvline(meta["best_iteration"],color="black",ls="--",label="Selected iteration")
    ax.set(xlabel="Boosting iteration",ylabel="MAE kW",title="Demand XGBoost learning curves")
    ax.legend();fig.tight_layout();fig.savefig(OUT/"demand_learning.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for name,label in (("latest_persistence","Latest"),("previous_local_day","Previous day"),
                       ("previous_local_week","Previous week"),
                       ("training_calendar_profile","Train calendar profile"),
                       ("demand_xgb_v1","Demand XGB")):
        for ax,part in zip(axes,("tune","evaluate")):
            scores=result[part]["methods"][name]["per_horizon"]
            ax.plot(range(0,720,5),[x["mae_kw"] for x in scores],label=label)
            ax.set_ylabel(f"{part} MAE kW");ax.grid(alpha=.2)
    axes[0].legend(ncol=3,fontsize=8)
    axes[-1].set_xlabel("Forecast horizon minutes")
    fig.suptitle("Matched 144-point modeled-demand forecast errors")
    fig.tight_layout();fig.savefig(OUT/"demand_horizon_mae.png",dpi=160);plt.close(fig)
    for j,sample in enumerate(result["evaluate"]["samples"][:3]):
        fig,ax=plt.subplots(figsize=(10,4))
        ax.plot(range(0,720,5),sample["actual_kw"],label="Realised modeled load",color="black")
        for name,label in (("previous_local_day","Previous day"),
                           ("training_calendar_profile","Calendar profile"),
                           ("demand_xgb_v1","Demand XGB")):
            ax.plot(range(0,720,5),sample["predicted_kw"][name],label=label,alpha=.85)
        ax.set(xlabel="Forecast horizon minutes",ylabel="Modeled demand kW",
               title=f"Issued {sample['origin_utc']} UTC")
        ax.legend();fig.tight_layout();fig.savefig(OUT/f"demand_trajectory_{j+1}.png",dpi=160);plt.close(fig)


if __name__=="__main__":
    economic_plots();demand_plots()
