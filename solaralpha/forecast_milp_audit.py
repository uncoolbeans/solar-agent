"""Same-state DP/MILP audit, short restricted reference and solver budget."""

from dataclasses import replace
import json
from math import isfinite
from time import perf_counter

import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.forecast_milp_experiment import (
    DAY, OUT, SPEC, _episode, _verify_baseline, digest, load_cache, sample_states,
)
from solaralpha.forecast_milp_mpc import ForecastMilpMPC, HORIZON
from solaralpha.historical_pipeline import _write_json_atomic
from solaralpha.mpc_agent import forecast_action
from solaralpha.mpc_numerical_audit import trace_plan
from solaralpha.perfect_foresight import optimize_episode
from solaralpha.solar_sim import Config, battery_transition


AUDIT=OUT/"numerical_audit.json"
BUDGET=OUT/"solver_budget.json"
SPACINGS=(.25,.125,.05)
EXTRA_ACTIONS=(-2.5,2.5)
BENCHMARK_LABELS=("negative_spot","high_solar","near_reserve","first_spike")
LIMITS=(.25,.5,1.,2.)


def replay_dp(config,energy,forecast,requests):
    total={name:0. for name in ("export_revenue","import_cost","wear",
                                  "import_kwh","export_kwh","curtailed_kwh")}
    first_power=None
    for obs,request in zip(forecast,requests):
        energy,info=battery_transition(config,energy,obs,request)
        if first_power is None:
            first_power=info["power_kw"]
        for name in total:
            total[name]+=info[name]
    total["predicted_objective_aud"]=(total["export_revenue"]-
        total["import_cost"]-total["wear"]+config.eta_discharge*.15*energy)
    total["terminal_soc"]=energy/config.capacity_kwh
    total["first_executed_kw"]=first_power
    return total


def restricted_exact(config,energy,forecast):
    """Exhaust the four original requests over six steps without state merging."""
    if len(forecast)!=6:
        raise ValueError("Restricted reference is deliberately six steps")
    best=(-float("inf"),None)
    def visit(step,stored,reward,first):
        nonlocal best
        if step==len(forecast):
            score=reward+config.eta_discharge*.15*stored
            if score>best[0]:
                best=(score,first)
            return
        obs=forecast[step]
        choices=tuple(dict.fromkeys((0.,obs.solar_kw-obs.load_kw,
                                     -config.discharge_kw,config.charge_kw)))
        for request in choices:
            next_energy,info=battery_transition(config,stored,obs,request)
            visit(step+1,next_energy,reward+info["reward"],
                  request if step==0 else first)
    visit(0,energy,0.,None)
    return {"objective_aud":best[0],"first_request_kw":best[1]}


def _view_for(state):
    key=state["episode"]
    previous,episode,_spot=_episode(key)
    i=state["index"]
    obs=episode[i]
    view=decision_view(obs.time,state["soc"],
                       previous if i==0 else episode[i-1],Config())
    provider=load_cache(key)
    forecast=provider.forecast(view,Config(),HORIZON)
    return view,forecast,provider


def audit():
    states=sample_states()
    if AUDIT.exists():
        saved=json.loads(AUDIT.read_text(encoding="utf-8"))
        if saved["spec_sha256"]!=digest(SPEC):
            raise ValueError("Numerical audit design changed")
        if set(saved["cases"])=={state["label"] for state in states}:
            return saved
        output=saved
    else:
        output={"spec_sha256":digest(SPEC),"cases":{},"restricted_six_step":{}}
    config=Config()
    for state in states:
        if state["label"] in output["cases"]:
            continue
        view,forecast,provider=_view_for(state)
        energy=view.soc*config.capacity_kwh
        original=forecast_action(view,config,provider,HORIZON,.25,.15)
        methods={}
        for spacing in SPACINGS:
            plan=trace_plan(config,energy,forecast,spacing,None)
            replay=replay_dp(config,energy,forecast,plan["action_path_kw"])
            if abs(plan["predicted_objective_normalized_aud"]-
                   replay["predicted_objective_aud"])>1e-7:
                raise ValueError("DP backpointer path does not replay")
            if spacing==.25 and abs(plan["requested_kw"]-original)>1e-9:
                raise ValueError("Diagnostic DP path differs from unchanged controller")
            methods[f"dp_{spacing}"]={"plan":plan,"predicted":replay}
        for label,kwargs in (("expanded",{"extra_requests":EXTRA_ACTIONS}),
                             ("two_survivors",{"pruning":"top2"})):
            plan=trace_plan(config,energy,forecast,.25,None,**kwargs)
            replay=replay_dp(config,energy,forecast,plan["action_path_kw"])
            if abs(plan["predicted_objective_normalized_aud"]-
                   replay["predicted_objective_aud"])>1e-7:
                raise ValueError("Ablated DP plan does not replay")
            methods[label]={"plan":plan,"predicted":replay}
        start=perf_counter()
        solved=optimize_episode(replace(config,initial_soc=view.soc),forecast,
            time_limit_s=10.,mip_rel_gap=1e-9,mip_abs_gap=.001,threads=1,
            terminal_value_per_kwh=.15)
        audit_total=perf_counter()-start
        normalizer=energy*config.eta_discharge*.15
        milp_obj=solved.objective+normalizer
        milp_bound=solved.objective_bound+normalizer
        dp_obj=methods["dp_0.25"]["predicted"]["predicted_objective_aud"]
        if (solved.proven_optimal and milp_obj+1e-2<dp_obj or
                solved.replay_agrees and milp_bound+1e-2<dp_obj):
            raise ValueError("MILP optimum/bound below feasible DP action path")
        first_gap=None
        if abs(methods["dp_0.25"]["predicted"]["first_executed_kw"]-
               solved.rows[0][1]["power_kw"])>1e-6:
            dp_first=methods["dp_0.25"]["predicted"]["first_executed_kw"]
            fixed=optimize_episode(replace(config,initial_soc=view.soc),forecast,
                time_limit_s=10.,mip_rel_gap=1e-9,mip_abs_gap=.001,threads=1,
                terminal_value_per_kwh=.15,fixed_first_action_kw=dp_first)
            first_gap={"fixed_dp_first_objective_aud":fixed.objective+normalizer,
                       "milp_first_action_value_gap_aud":solved.objective-fixed.objective,
                       "fixed_status":fixed.status,"fixed_bound_gap_aud":
                           fixed.objective_bound-fixed.objective}
        output["cases"][state["label"]]={"state":state,"methods":methods,
            "milp":{"status":solved.status,"proven_optimal":solved.proven_optimal,
                    "replay_agrees":solved.replay_agrees,
                    "objective_aud":milp_obj,"bound_aud":milp_bound,
                    "absolute_gap_aud":solved.objective_bound-solved.objective,
                    "relative_gap":solved.relative_gap,
                    "first_requested_kw":solved.actions_kw[0],
                    "first_executed_kw":solved.rows[0][1]["power_kw"],
                    "terminal_soc":solved.metrics["final_soc"],
                    "predicted_import_expense_aud":solved.metrics["import_cost"],
                    "predicted_export_revenue_aud":solved.metrics["export_revenue"],
                    "predicted_wear_aud":solved.metrics["wear"],
                    "model_runtime_s":solved.model_runtime_s,
                    "solver_runtime_s":solved.solver_runtime_s,
                    "total_runtime_s":audit_total,
                    "advantage_over_original_dp_aud":milp_obj-dp_obj,
                    "first_action_value":first_gap}}
        if state["label"] in ("negative_spot","high_solar"):
            short=forecast[:6]
            exact=restricted_exact(config,energy,short)
            approximate=trace_plan(config,energy,short,.25,None)
            full=optimize_episode(replace(config,initial_soc=view.soc),short,
                time_limit_s=10.,mip_rel_gap=1e-9,mip_abs_gap=.001,threads=1,
                terminal_value_per_kwh=.15)
            output["restricted_six_step"][state["label"]]={
                "exact_four_action":exact,
                "dp_025_objective_aud":approximate["predicted_objective_normalized_aud"],
                "continuous_milp_objective_aud":full.objective+normalizer,
                "milp_status":full.status}
        _write_json_atomic(AUDIT,output)
        print("audit",state["label"],solved.status,
              round(milp_obj-dp_obj,5),round(solved.total_runtime_s,3),flush=True)
    return output


def budget():
    if BUDGET.exists():
        saved=json.loads(BUDGET.read_text(encoding="utf-8"))
        if saved["spec_sha256"]!=digest(SPEC):
            raise ValueError("Solver budget design changed")
        return saved
    states={s["label"]:s for s in sample_states()}
    cases={}
    for limit in LIMITS:
        records=[]
        for label in BENCHMARK_LABELS:
            view,_forecast,provider=_view_for(states[label])
            controller=ForecastMilpMPC(provider,time_limit_s=limit,
                                       monetary_gap_aud=.01,threads=1)
            action=controller(view,Config(),0)
            row=dict(controller.records[-1])
            row.update(label=label,time_limit_s=limit,action_kw=action)
            records.append(row)
        times=np.asarray([r["decision_total_s"] for r in records])
        cases[str(limit)]={"records":records,
            "valid_fraction":sum(not r["fallback"] for r in records)/len(records),
            "median_s":float(np.median(times)),
            "p95_s":float(np.quantile(times,.95)),
            "p99_s":float(np.quantile(times,.99)),
            "maximum_s":float(times.max()),
            "timeout_count":sum(r["status"]=="kTimeLimit" for r in records),
            "fallback_count":sum(r["fallback"] for r in records)}
        print("budget",limit,cases[str(limit)]["valid_fraction"],
              round(cases[str(limit)]["median_s"],3),flush=True)
    qualifying=[v for v in LIMITS if cases[str(v)]["valid_fraction"]>=.95]
    selected=min(qualifying) if qualifying else 2.
    result={"spec_sha256":digest(SPEC),"cases":cases,
            "selected_time_limit_s":selected,
            "selection_rule":"smallest tested limit with >=95% valid, replayable <=$0.01-gap first actions; else 2s bounded diagnostic",
            "solver_threads":1,"mip_abs_gap_aud":.01,"mip_rel_gap":1e-9,
            "projected_5_window_hours_at_limit":selected*576*5/3600,
            "projected_4_14day_hours_at_limit":selected*4032*4/3600}
    _write_json_atomic(BUDGET,result)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("audit","budget"))
    stage=parser.parse_args().stage
    audit() if stage=="audit" else budget()
