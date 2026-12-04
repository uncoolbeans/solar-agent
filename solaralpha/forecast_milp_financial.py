"""Matched five-window financial replay and isolated 2×2 oracle diagnostic."""

import argparse
from dataclasses import replace
from datetime import timedelta,timezone
import gzip
import json
from math import ceil
import numpy as np
from time import perf_counter

from solaralpha.continuous_financial import _spot_split,save_trace
from solaralpha.dynamic_terminal_experiment import _extra_import_metrics
from solaralpha.forecast_milp_audit import BUDGET
from solaralpha.forecast_milp_experiment import (
    DAY,OUT,PRIOR,SPEC,WINDOWS,TUNE_WINDOWS,EVALUATE_WINDOWS,
    _episode,_verify_baseline,digest,load_cache,verify_manifest,
)
from solaralpha.forecast_milp_mpc import ForecastMilpMPC,HORIZON
from solaralpha.forecast_mpc_experiment import CAP,_enrich
from solaralpha.historical_pipeline import ROOT,_write_json_atomic
from solaralpha.mpc_agent import forecast_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_sim import Config,Observation
from solaralpha.terminal_sensitivity import episode_hash


RESULT=OUT/"financial_48h.json"
ORACLE=OUT/"oracle_2x2.json"
ORACLE_KEYS=(TUNE_WINDOWS[0],EVALUATE_WINDOWS[0])


def _base_result():
    verify_manifest()
    budget=json.loads(BUDGET.read_text(encoding="utf-8"))
    if budget["spec_sha256"]!=digest(SPEC):
        raise ValueError("Solver budget was not frozen for this design")
    sources={"spec_sha256":digest(SPEC),"forecast_manifest_sha256":
             digest(OUT/"forecast_manifest.json"),
             "prior_results_sha256":digest(PRIOR),
             "solver_budget_sha256":digest(BUDGET)}
    if RESULT.exists():
        saved=json.loads(RESULT.read_text(encoding="utf-8"))
        if saved["sources"]!=sources:
            raise ValueError("Financial replay source or budget changed")
        return saved,budget
    saved={"sources":sources,"cases":{},"gate":None}
    _write_json_atomic(RESULT,saved)
    return saved,budget


def _save_records(path,records):
    with gzip.open(path,"wt",encoding="utf-8",compresslevel=6) as stream:
        json.dump(records,stream,separators=(",",":"),allow_nan=False)
    return digest(path)


def _runtime(records):
    times=np.asarray([r["decision_total_s"] for r in records])
    lookup=np.asarray([r["forecast_lookup_s"] for r in records])
    model=np.asarray([r["model_runtime_s"] for r in records])
    solver=np.asarray([r["solver_runtime_s"] for r in records])
    gaps=[r["absolute_gap_aud"] for r in records
          if r["absolute_gap_aud"] is not None]
    return {"decisions":len(records),"forecast_lookup_total_s":float(lookup.sum()),
            "forecast_lookup_median_ms":float(np.median(lookup)*1000),
            "model_total_s":float(model.sum()),"solver_total_s":float(solver.sum()),
            "decision_total_s":float(times.sum()),
            "decision_median_s":float(np.median(times)),
            "decision_p95_s":float(np.quantile(times,.95)),
            "decision_p99_s":float(np.quantile(times,.99)),
            "decision_max_s":float(times.max()),
            "timeouts":sum(r["status"]=="kTimeLimit" for r in records),
            "missing_incumbents":sum(r.get("fallback_reason")=="no_feasible_incumbent"
                                     for r in records),
            "fallbacks":sum(r["fallback"] for r in records),
            "fallback_reasons":{reason:sum(r.get("fallback_reason")==reason for r in records)
                                for reason in sorted({r.get("fallback_reason") for r in records
                                                      if r.get("fallback_reason")})},
            "max_solver_gap_aud":max(gaps) if gaps else None,
            "solver_gap_p95_aud":float(np.quantile(gaps,.95)) if gaps else None}


def _settlement_extra(rows,spot,config):
    return {"expensive_import_kwh":sum(info["import_kwh"] for obs,info,_ in rows
                                        if obs.buy_price>=.30),
            "negative_spot_export_kwh":sum(info["export_kwh"] for s,(_,info,_) in
                                            zip(spot,rows) if s<0),
            "negative_spot_export_cash_aud":sum(info["export_revenue"] for s,(_,info,_)
                                                 in zip(spot,rows) if s<0)}


def run_windows():
    saved,budget=_base_result()
    config=Config()
    for key in WINDOWS:
        if key in saved["cases"]:
            continue
        previous,episode,spot=_episode(key)
        baseline=_verify_baseline(key,previous,episode)
        provider=load_cache(key)
        agent=ForecastMilpMPC(provider,
            time_limit_s=budget["selected_time_limit_s"],
            monetary_gap_aud=budget["mip_abs_gap_aud"],threads=budget["solver_threads"])
        start=perf_counter()
        metrics,rows=run_episode(config,episode,agent,.20,previous)
        wall=perf_counter()-start
        if provider.missing or len(agent.records)!=len(episode):
            raise ValueError("Missing decision-safe combined forecast")
        metrics=_enrich(_extra_import_metrics(metrics,rows,config),rows,spot,config)
        trace_path=OUT/f"trace_48h_{key}.npz"
        trace_hash=save_trace(trace_path,rows,config.initial_soc*config.capacity_kwh,config)
        record_path=OUT/f"decisions_48h_{key}.json.gz"
        record_hash=_save_records(record_path,agent.records)
        entry={"episode_hash":episode_hash(episode),
               "partition":"tuning" if key in TUNE_WINDOWS else "reused_development",
               "metrics":metrics,"spot_split":_spot_split(rows,spot),
               "extra":_settlement_extra(rows,spot,config),
               "runtime":_runtime(agent.records),"wall_runtime_s":wall,
               "actual_action_clips":sum(abs(r[1]["power_kw"]-agent.records[i]["request_kw"])>2e-5
                                         for i,r in enumerate(rows)),
               "trace_file":trace_path.relative_to(ROOT).as_posix(),
               "trace_sha256":trace_hash,
               "decision_file":record_path.relative_to(ROOT).as_posix(),
               "decision_sha256":record_hash,
               "combined_reference":{"cash_flow":baseline["metrics"]["cash_flow"],
                                     "reward":baseline["metrics"]["reward"],
                                     "adjusted_reward":baseline["metrics"]["adjusted_reward"]}}
        saved["cases"][key]=entry
        _write_json_atomic(RESULT,saved)
        print("financial",key,round(metrics["cash_flow"],4),
              round(metrics["reward"],4),"fallbacks",entry["runtime"]["fallbacks"],
              "wall_s",round(wall,1),flush=True)
    return saved


def select_gate():
    saved,budget=_base_result()
    if saved["gate"] is not None:
        return saved["gate"]
    if set(saved["cases"])!=set(WINDOWS):
        raise ValueError("Complete five 48-hour windows before freezing gate")
    prior=json.loads(PRIOR.read_text(encoding="utf-8"))
    def delta(key,field):
        return (saved["cases"][key]["metrics"][field]-
                prior["episodes"][key]["policies"]["combined"]["metrics"][field])
    tuning_net=sum(delta(k,"reward") for k in TUNE_WINDOWS)
    tuning_adjusted=sum(delta(k,"adjusted_reward") for k in TUNE_WINDOWS)
    reused_net=sum(delta(k,"reward") for k in EVALUATE_WINDOWS)
    fallback=sum(saved["cases"][k]["runtime"]["fallbacks"] for k in WINDOWS)
    all_times=[]
    for key in WINDOWS:
        path=ROOT/saved["cases"][key]["decision_file"]
        if digest(path)!=saved["cases"][key]["decision_sha256"]:
            raise ValueError("Saved decision trace changed")
        with gzip.open(path,"rt",encoding="utf-8") as stream:
            all_times.extend(r["decision_total_s"] for r in json.load(stream))
    median=float(np.median(all_times))
    pass_gate=(tuning_net>=1. and tuning_adjusted>=1. and
               all(delta(k,"reward")>=-1. for k in TUNE_WINDOWS) and
               reused_net>=0. and fallback/len(all_times)<=.01 and median<=.5)
    saved["gate"]={"proceed_to_14day":pass_gate,
        "tuning_net_delta_aud":tuning_net,
        "tuning_adjusted_delta_aud":tuning_adjusted,
        "tuning_net_by_window_aud":{k:delta(k,"reward") for k in TUNE_WINDOWS},
        "reused_net_delta_aud":reused_net,
        "reused_net_by_window_aud":{k:delta(k,"reward") for k in EVALUATE_WINDOWS},
        "fallback_count":fallback,"decisions":len(all_times),
        "fallback_fraction":fallback/len(all_times),
        "median_decision_s":median,
        "rule":"fixed spec: tuning net and adjusted >=$1, each tuning net >=-$1, reused net >=0, fallbacks <=1%, median <=0.5s"}
    _write_json_atomic(RESULT,saved)
    return saved["gate"]


class _OfflineOracle:
    """Future truth exists only inside this diagnostic runner."""
    def __init__(self,ordinary,episode):
        self.ordinary=ordinary
        self.episode=episode
        self.index={int(obs.time.timestamp()):i for i,obs in enumerate(episode)}
        self.edge_steps=0

    def forecast(self,view,config,horizon):
        base=self.ordinary.forecast(view,config,horizon)
        i=self.index.get(int(view.time.timestamp()))
        if i is None or len(base)!=horizon:
            raise ValueError("Offline oracle decision/ordinary forecast misaligned")
        output=[]
        for offset,predicted in enumerate(base):
            if i+offset<len(self.episode):
                actual=self.episode[i+offset]
                if actual.time!=predicted.time:
                    raise ValueError("Offline oracle target timestamp differs")
                output.append(actual)
            else:
                output.append(predicted)
                self.edge_steps+=1
        return output


def run_oracle():
    gate=select_gate()
    saved,budget=_base_result()
    source={"spec_sha256":digest(SPEC),"financial_sha256":digest(RESULT),
            "budget_sha256":digest(BUDGET),"prior_sha256":digest(PRIOR)}
    if ORACLE.exists():
        result=json.loads(ORACLE.read_text(encoding="utf-8"))
        if result["sources"]!=source:
            raise ValueError("Oracle diagnostic source changed")
    else:
        result={"sources":source,"cases":{}}
    prior=json.loads(PRIOR.read_text(encoding="utf-8"))
    economic=json.loads((ROOT/"data/derived/economic_opportunity_v1/results.json").read_text(encoding="utf-8"))
    config=Config()
    for key in ORACLE_KEYS:
        if key in result["cases"]:
            continue
        previous,episode,spot=_episode(key)
        ordinary=load_cache(key)
        oracle=_OfflineOracle(ordinary,episode)
        agent=ForecastMilpMPC(oracle,
            time_limit_s=budget["selected_time_limit_s"],
            monetary_gap_aud=budget["mip_abs_gap_aud"],threads=1)
        metrics,rows=run_episode(config,episode,agent,.20,previous)
        if ordinary.missing:
            raise ValueError("Offline oracle practical edge forecast missing")
        # The old DP all-oracle used the same actual-inside/practical-beyond-edge rule.
        old=prior["episodes"][key]["policies"]["all_oracle"]
        replay,_=run_episode(config,episode,
            lambda _v,_c,i:old["trace"][i]["action_kw"],.20,previous)
        for field in ("cash_flow","reward","adjusted_reward","final_soc"):
            if abs(replay[field]-old["metrics"][field])>1e-7:
                raise ValueError("Frozen all-oracle DP result changed")
        trace=OUT/f"trace_oracle_milp_{key}.npz"
        decision=OUT/f"decisions_oracle_milp_{key}.json.gz"
        result["cases"][key]={"dp_combined":saved["cases"][key]["combined_reference"],
            "milp_combined":{name:saved["cases"][key]["metrics"][name]
                              for name in ("cash_flow","reward","adjusted_reward")},
            "dp_oracle":{name:old["metrics"][name]
                         for name in ("cash_flow","reward","adjusted_reward","final_soc")},
            "milp_oracle":{"metrics":_enrich(metrics,rows,spot,config),
                           "runtime":_runtime(agent.records),
                           "edge_fallback_steps":oracle.edge_steps,
                           "trace_file":trace.relative_to(ROOT).as_posix(),
                           "trace_sha256":save_trace(trace,rows,15.,config),
                           "decision_file":decision.relative_to(ROOT).as_posix(),
                           "decision_sha256":_save_records(decision,agent.records)},
            "whole_episode_milp_adjusted_aud":
                economic["windows"][key]["milp"]["metrics"]["adjusted_reward"]}
        _write_json_atomic(ORACLE,result)
        print("oracle",key,round(metrics["reward"],4),
              "fallbacks",sum(r["fallback"] for r in agent.records),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("windows","gate","oracle"))
    stage=parser.parse_args().stage
    if stage=="windows":
        run_windows()
    elif stage=="gate":
        print(json.dumps(select_gate(),indent=2))
    else:
        run_oracle()


if __name__=="__main__":
    main()
