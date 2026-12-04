"""Matplotlib cash, battery energy and paired-policy development figures."""

import json
import os

from solaralpha.historical_pipeline import ROOT

os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solaralpha.continuous_financial import EPISODES, OUT, POLICIES, RESULT, sha


PLOT=ROOT/"plots/continuous_financial_v1"
SELECT=("decision_self","decision_threshold","original","combined")
LABELS={"decision_self":"Self-consumption","decision_threshold":"Threshold",
        "original":"Provisional MPC","combined":"Combined MPC",
        "calendar_demand":"Calendar demand MPC"}
COLORS={"decision_self":"#497ba8","decision_threshold":"#ee8f37",
        "original":"#2aa879","combined":"#aa54b0"}


def run():
    PLOT.mkdir(parents=True,exist_ok=True)
    cases=json.loads(RESULT.read_text(encoding="utf-8"))["episodes"]
    fig,axes=plt.subplots(4,2,figsize=(13,11))
    for row,key in enumerate(EPISODES):
        case=cases[key]
        for name in SELECT:
            daily=list(case["policies"][name]["daily"].values())
            x=np.arange(1,len(daily)+1)
            axes[row,0].plot(x,np.cumsum([d["cash_aud"] for d in daily]),
                             label=LABELS[name],color=COLORS[name])
            axes[row,1].plot(x,np.cumsum([d["net_aud"] for d in daily]),
                             label=LABELS[name],color=COLORS[name])
        for col,title in enumerate(("Cash","Net after wear")):
            axes[row,col].set(title=f"{key.upper()} — {title}",ylabel="Cumulative AUD")
            axes[row,col].grid(alpha=.25)
            axes[row,col].axhline(0,color="black",lw=.6)
    for ax in axes[-1]:ax.set_xlabel("Completed local day (continuous SOC)")
    axes[0,0].legend(ncol=4,fontsize=8)
    fig.tight_layout();fig.savefig(PLOT/"daily_cumulative.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(4,1,figsize=(12,10))
    for ax,key in zip(axes,EPISODES):
        case=cases[key]
        for name in SELECT:
            entry=case["policies"][name]
            path=ROOT/entry["trace_file"]
            if sha(path)!=entry["trace_sha256"]:raise ValueError("Trace changed")
            with np.load(path) as saved:
                soc=saved["soc"].copy()
            ax.plot(np.arange(len(soc))/288,soc,label=LABELS[name],
                    color=COLORS[name],lw=.8)
        ax.set(title=f"{key.upper()} — natural 14-day battery path",ylabel="SOC fraction")
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Elapsed local days")
    axes[0].legend(ncol=4,fontsize=8)
    fig.tight_layout();fig.savefig(PLOT/"soc_paths.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4))
    x=np.arange(len(EPISODES));width=.22
    names=("original","combined","calendar_demand")
    for j,name in enumerate(names):
        cash=[];net=[]
        for key in EPISODES:
            p=cases[key]["policies"]
            cash.append(p[name]["metrics"]["cash_flow"]-
                        p["decision_self"]["metrics"]["cash_flow"])
            net.append(p[name]["metrics"]["reward"]-
                       p["decision_self"]["metrics"]["reward"])
        axes[0].bar(x+(j-1)*width,cash,width,label=LABELS[name])
        axes[1].bar(x+(j-1)*width,net,width,label=LABELS[name])
    for ax,title in zip(axes,("Cash savings","Net gain after wear")):
        ax.set_xticks(x,list(EPISODES));ax.set_ylabel("AUD versus self-consumption")
        ax.set_title(title);ax.axhline(0,color="black",lw=.7)
    axes[0].legend(fontsize=8)
    fig.tight_layout();fig.savefig(PLOT/"paired_differences.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for j,name in enumerate(SELECT):
        natural=[cases[k]["policies"][name]["end_energy_kwh"] for k in EPISODES]
        closing=[cases[k]["policies"][name].get("closing",{}).get("extension_cash_aud",np.nan)
                 for k in EPISODES]
        axes[0].plot(list(EPISODES),natural,marker="o",label=LABELS[name],color=COLORS[name])
        axes[1].plot(list(EPISODES),closing,marker="o",label=LABELS[name],color=COLORS[name])
    axes[0].axhline(15,color="black",lw=.7)
    axes[0].set(title="Natural ending stored energy",ylabel="kWh")
    axes[1].set(title="48-hour closing cash",ylabel="AUD")
    axes[0].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(PLOT/"closing_costs.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(4,3,figsize=(15,11),sharex=True)
    for row,key in enumerate(EPISODES):
        case=cases[key]
        for name in ("original","combined"):
            entry=case["policies"][name]
            path=ROOT/entry["trace_file"]
            if sha(path)!=entry["trace_sha256"]:
                raise ValueError("Trace changed")
            with np.load(path) as saved:
                action=saved["action_kw"].copy().reshape(-1,12).mean(axis=1)
                imports=saved["import_kwh"].copy().reshape(-1,12).sum(axis=1)
                exports=saved["export_kwh"].copy().reshape(-1,12).sum(axis=1)
            hours=np.arange(len(action))/24
            for column,series in enumerate((action,imports,exports)):
                axes[row,column].plot(hours,series,label=LABELS[name],
                                      color=COLORS[name],lw=.75)
        for column,title in enumerate(("Mean battery action (kW)",
                                       "Grid imports (kWh/hour)",
                                       "Grid exports (kWh/hour)")):
            axes[row,column].set(title=f"{key.upper()} - {title}")
            axes[row,column].grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed local days")
    axes[0,0].legend(fontsize=8)
    fig.tight_layout();fig.savefig(PLOT/"actions_grid_flows.png",dpi=160);plt.close(fig)

    sensitivity_path=OUT/"start_energy_sensitivity.json"
    if sensitivity_path.exists():
        sensitivity=json.loads(sensitivity_path.read_text(encoding="utf-8"))["cases"]
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for key in ("feb","aug"):
            for ax,field in zip(axes,("cash_flow","reward")):
                differences=[]
                for soc in (.3,.5,.7):
                    suffix=f"{key}:{soc:.1f}"
                    differences.append(sensitivity[f"{suffix}:combined"]["metrics"][field]-
                                       sensitivity[f"{suffix}:original"]["metrics"][field])
                ax.plot((30,50,70),differences,marker="o",label=key.upper())
        for ax,title in zip(axes,("Cash gain","Net gain after wear")):
            ax.set(title=title,
                   xlabel="Starting SOC (%)",ylabel="AUD over first 48 hours")
            ax.axhline(0,color="black",lw=.7);ax.grid(alpha=.2)
        axes[0].legend()
        fig.suptitle("Combined MPC minus provisional MPC by starting energy")
        fig.tight_layout();fig.savefig(PLOT/"start_energy_sensitivity.png",dpi=160)
        plt.close(fig)


if __name__=="__main__":
    run()
