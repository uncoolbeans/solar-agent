"""Reproducible plots for the bounded forecast-driven MILP-MPC audit."""

import json
import os
from pathlib import Path

_cache=Path(__file__).resolve().parents[1]/"data/derived/forecast_milp_mpc_v1/.mplconfig"
_cache.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(_cache))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.forecast_milp_experiment import OUT, PRIOR, WINDOWS, _episode
from solaralpha.forecast_milp_financial import RESULT, ORACLE
from solaralpha.forecast_milp_audit import AUDIT


def main():
    financial=json.loads(RESULT.read_text(encoding="utf-8"))
    prior=json.loads(PRIOR.read_text(encoding="utf-8"))
    audit=json.loads(AUDIT.read_text(encoding="utf-8"))
    plot_dir=OUT/"plots"
    plot_dir.mkdir(exist_ok=True)

    for key in WINDOWS:
        if key not in financial["cases"]:
            continue
        saved=financial["cases"][key]
        with np.load(OUT/f"trace_48h_{key}.npz") as milp:
            epoch=milp["epoch_s"].copy()
            action=milp["action_kw"].copy()
            soc=milp["soc"].copy()
            imports=milp["import_kwh"].copy()
            exports=milp["export_kwh"].copy()
            net=milp["cumulative_net_aud"].copy()
        dp=prior["episodes"][key]["policies"]["combined"]["trace"]
        _,episode,_=_episode(key)
        x=(epoch-epoch[0])/3600
        fig,ax=plt.subplots(5,1,sharex=True,figsize=(11,11),layout="constrained")
        ax[0].plot(x,[o.buy_price for o in episode],label="Buy",lw=.8)
        ax[0].plot(x,[o.sell_price for o in episode],label="Sell",lw=.8)
        ax[0].set(ylabel="Realised tariff (AUD/kWh)")
        ax[0].legend(loc="best")
        ax[1].plot(x,[v["soc"] for v in dp],label="Combined DP",lw=1)
        ax[1].plot(x,soc,label="Forecast MILP",lw=1)
        ax[1].set(ylabel="Battery SOC",ylim=(.18,1.02))
        ax[1].legend(loc="best")
        ax[2].plot(x,[v["action_kw"] for v in dp],label="Combined DP",lw=.8)
        ax[2].plot(x,action,label="Forecast MILP",lw=.8,alpha=.8)
        ax[2].set(ylabel="Executed action (kW)")
        ax[3].plot(x,imports*12,label="Imports",lw=.8)
        ax[3].plot(x,-exports*12,label="Exports",lw=.8)
        ax[3].set(ylabel="MILP grid flow (kW)")
        ax[3].legend(loc="best")
        ax[4].plot(x,[v["cumulative_net_aud"] for v in dp],label="Combined DP",lw=1)
        ax[4].plot(x,net,label="Forecast MILP",lw=1)
        ax[4].set(xlabel="Hours from episode start",ylabel="Cumulative net (AUD)")
        ax[4].legend(loc="best")
        fig.suptitle(f"Matched 48-hour development replay: {key}")
        fig.savefig(plot_dir/f"window_{key}.png",dpi=150)
        plt.close(fig)

    cases=audit["cases"]
    labels=list(cases)
    variants=("dp_0.125","dp_0.05","expanded","two_survivors")
    fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
    x=np.arange(len(labels))
    width=.16
    for j,name in enumerate((*variants,"milp")):
        values=[]
        for key in labels:
            case=cases[key]
            original=case["methods"]["dp_0.25"]["predicted"]["predicted_objective_aud"]
            other=(case["milp"]["objective_aud"] if name=="milp" else
                   case["methods"][name]["predicted"]["predicted_objective_aud"])
            values.append(other-original)
        ax.bar(x+(j-2)*width,values,width,label=name)
    ax.set(xticks=x,xticklabels=labels,ylabel="Predicted objective gain versus original DP (AUD)")
    ax.tick_params(axis="x",rotation=35)
    ax.legend(ncol=3)
    fig.savefig(plot_dir/"same_state_ablations.png",dpi=150)
    plt.close(fig)

    if ORACLE.exists():
        oracle=json.loads(ORACLE.read_text(encoding="utf-8"))
        keys=list(oracle["cases"])
        if keys:
            fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
            x=np.arange(len(keys))
            labels={"dp_combined":"Combined DP","milp_combined":"Combined MILP",
                    "dp_oracle":"Oracle DP","milp_oracle":"Oracle MILP"}
            for j,name in enumerate(labels):
                vals=[]
                for key in keys:
                    entry=oracle["cases"][key][name]
                    vals.append((entry["metrics"] if name=="milp_oracle" else entry)["reward"])
                ax.bar(x+(j-1.5)*.2,vals,.2,label=labels[name])
            ax.set(xticks=x,xticklabels=keys,ylabel="Realised 48-hour net return (AUD)")
            ax.legend(ncol=2)
            fig.savefig(plot_dir/"forecast_optimiser_2x2.png",dpi=150)
            plt.close(fig)


if __name__=="__main__":
    main()
