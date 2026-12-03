"""Matplotlib development figures for combined MPC and noise robustness."""

import json
import os

from solaralpha.historical_pipeline import ROOT

os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT=ROOT/"plots/combined_mpc_v1"


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    combined=json.loads((ROOT/"data/derived/combined_mpc_v1/results.json").read_text(encoding="utf-8"))
    net=json.loads((ROOT/"data/derived/combined_mpc_v1/net_demand.json").read_text(encoding="utf-8"))
    alt_fin=json.loads((ROOT/"data/derived/demand_noise_v1/financial_results.json").read_text(encoding="utf-8"))
    original_dem=json.loads((ROOT/"data/models/demand_forecast_v1/results.json").read_text(encoding="utf-8"))
    alt_dem=json.loads((ROOT/"data/models/demand_forecast_independent_noise_v1/results.json").read_text(encoding="utf-8"))
    cases=combined["episodes"]
    days=("2025-02-10","2025-02-20","2025-05-21","2025-08-08","2025-10-11")
    names=("decision_threshold","original","solar_only","demand_only","combined","all_oracle","milp")
    labels=("Threshold","Provisional","Solar only","Demand only","Combined","All oracle","MILP")
    x=np.arange(len(days));width=.11
    fig,ax=plt.subplots(figsize=(12,5))
    for j,(name,label) in enumerate(zip(names,labels)):
        values=[cases[d]["certified_milp"]["metrics"]["adjusted_reward"] if name=="milp" else
                cases[d]["policies"][name]["metrics"]["adjusted_reward"] for d in days]
        ax.bar(x+(j-3)*width,values,width,label=label)
    ax.set_xticks(x,days);ax.set_ylabel("48-hour adjusted reward AUD")
    ax.set_title("Matched development windows; MILP uses full-episode foresight")
    ax.axhline(0,color="black",lw=.7);ax.legend(ncol=4,fontsize=8)
    fig.tight_layout();fig.savefig(OUT/"reward_by_case.png",dpi=160);plt.close(fig)

    day="2025-08-08"
    fig,axes=plt.subplots(4,1,figsize=(12,9),sharex=True)
    for name,label in (("original","Provisional"),("solar_only","Solar only"),
                       ("demand_only","Demand only"),("combined","Combined"),
                       ("all_oracle","All oracle")):
        trace=cases[day]["policies"][name]["trace"]
        axes[0].plot([r["soc"] for r in trace],label=label)
        axes[1].plot([r["action_kw"] for r in trace],label=label)
        axes[2].plot([r["import_kw"] for r in trace],label=label)
        axes[3].plot([r["cumulative_net_aud"] for r in trace],label=label)
    for ax,ylabel in zip(axes,("SOC fraction","Action kW (+ charge)",
                               "Grid import kW","Cumulative net AUD")):
        ax.set_ylabel(ylabel);ax.grid(alpha=.2)
    axes[0].legend(ncol=3,fontsize=8)
    axes[-1].set_xlabel("Five-minute interval")
    fig.suptitle("8–9 August 2025: terminal adjustment occurs after plotted intervals")
    fig.tight_layout();fig.savefig(OUT/"dispatch_2025-08-08.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for name,label in (("original","Persistent fields"),("solar_only","Solar hybrid"),
                       ("demand_only","Demand XGB"),("combined","Combined"),
                       ("calendar_demand","Calendar demand")):
        for ax,group in zip(axes,("tuning","reused_evaluation")):
            values=net["groups"][group][name]["per_horizon"]
            ax.plot([v["horizon_minutes"] for v in values],
                    [v["mae_kw"] for v in values],label=label)
            ax.set_ylabel(group+" MAE kW");ax.grid(alpha=.2)
    axes[0].legend(ncol=3,fontsize=8)
    axes[-1].set_xlabel("Forecast horizon minutes")
    fig.suptitle("Matched net-demand target starts inside episode")
    fig.tight_layout();fig.savefig(OUT/"net_horizon_mae.png",dpi=160);plt.close(fig)

    candidates=[s for s in net["samples"] if s["day"]=="2025-08-08"]
    sample=candidates[0] if candidates else net["samples"][0]
    fig,ax=plt.subplots(figsize=(10,4))
    h=np.arange(len(sample["actual_net_kw"]))*5
    ax.plot(h,sample["actual_net_kw"],label="Actual modeled net demand",color="black")
    for name,label in (("original","Persistence"),("solar_only","Solar only"),
                       ("demand_only","Demand only"),("combined","Combined")):
        ax.plot(h,sample["predicted_net_kw"][name],label=label,alpha=.8)
    ax.axhline(0,color="gray",lw=.7)
    ax.set(xlabel="Horizon minutes",ylabel="Demand minus solar kW",
           title=f"Forecast issued {sample['origin_utc']} UTC")
    ax.legend(ncol=3,fontsize=8);fig.tight_layout()
    fig.savefig(OUT/"net_trajectories.png",dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4))
    labels=[];values=[]
    for path,data in (("Repeated",original_dem),("Independent",alt_dem)):
        for part in ("tune","evaluate"):
            for method,short in (("training_calendar_profile","Calendar"),
                                 ("demand_xgb_v1","XGB")):
                labels.append(f"{path}\n{part}\n{short}")
                values.append(data[part]["methods"][method]["mae_kw"])
    ax.bar(range(len(values)),values)
    ax.set_xticks(range(len(values)),labels,fontsize=8)
    ax.set_ylabel("144-horizon mean MAE kW")
    ax.set_title("Separate demand paths; each method is scored on its own path")
    fig.tight_layout();fig.savefig(OUT/"noise_forecast_comparison.png",dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4))
    labels=[];gains=[];bounds=[]
    for path,result in (("Repeated",combined),("Independent",alt_fin)):
        for day in ("2025-02-20","2025-08-08"):
            case=result["episodes"][day]
            p=case["policies"]
            original=p["original"]["metrics"]["adjusted_reward"]
            joint=p["combined"]["metrics"]["adjusted_reward"]
            milp=(case["certified_milp"]["metrics"]["adjusted_reward"]
                  if path=="Repeated" else p["milp"]["metrics"]["adjusted_reward"])
            labels.append(f"{path}\n{day}")
            gains.append(joint-original);bounds.append(milp-joint)
    x=np.arange(4)
    ax.bar(x-.18,gains,.36,label="Combined − original")
    ax.bar(x+.18,bounds,.36,label="MILP − combined")
    ax.axhline(0,color="black",lw=.7)
    ax.set_xticks(x,labels,fontsize=8);ax.set_ylabel("Within-path adjusted reward difference AUD")
    ax.set_title("Financial sensitivity: matched policies within each demand path")
    ax.legend();fig.tight_layout();fig.savefig(OUT/"noise_financial_comparison.png",dpi=160);plt.close(fig)


if __name__=="__main__":
    run()
