"""Offline combined price/solar/demand MPC and separately isolated oracle runner.

Run --stage tuning first, then --stage all. The ordinary provider in
`combined_forecasting` never receives episode truth.
"""

import argparse
from dataclasses import replace
from datetime import timezone
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from solaralpha.combined_forecasting import CombinedProvider, validated_demand
from solaralpha.demand_forecasting.dataset import load_data as load_demand_data
from solaralpha.demand_forecasting.interface import (
    DemandForecaster, DemandRequest, assemble_response, profile_forecast, target_times,
)
from solaralpha.dynamic_terminal_experiment import _extra_import_metrics, _prepare as prepare_prior
from solaralpha.economic_opportunity import (
    OUTPUT as ECONOMIC_RESULT, SOURCE as SOLAR_RESULT, WINDOWS, file_hash,
    validate_saved_policy,
)
from solaralpha.forecast_mpc_experiment import CAP, DAYS, _enrich, _trace
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.mpc_bottleneck import EVALUATE_WINDOWS, TUNE_WINDOWS
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_forecasting.interface import SolarForecaster
from solaralpha.solar_mpc_experiment import (
    EVALUATOR_VALUE, HORIZON, INTERNAL_VALUE, PRIOR_RESULTS, SELECTION,
    SOLAR_MODEL, SOLAR_RESULTS, freeze_crossover, prepare_solar_responses,
)
from solaralpha.solar_sim import Config


SPEC = ROOT/"data/COMBINED_MPC_EXPERIMENT_SPEC.md"
OUTPUT = ROOT/"data/derived/combined_mpc_v1/results.json"
DEMAND_DIR = ROOT/"data/models/demand_forecast_v1"
PRACTICAL = ("original", "solar_only", "demand_only", "combined")
NEW_PRACTICAL = ("demand_only", "combined", "calendar_demand")
ORACLES = ("demand_oracle", "joint_solar_demand_oracle", "all_oracle")


def demand_request(data,index):
    t=data.times[index]
    return DemandRequest(t,data.times[index-2028],
                         tuple(float(v) for v in data.demand[index-2028:index]),t)


def prepare_demand_responses(episodes, *, data=None, model_dir=DEMAND_DIR):
    """Build practical responses using completed-history interface only."""
    data=load_demand_data() if data is None else data
    wanted=sorted({obs.time.astimezone(timezone.utc)
                   for _,episode,_ in episodes.values() for obs in episode})
    index={t:i for i,t in enumerate(data.times)}
    allowed={int(i) for p in ("train","tune","evaluate") for i in data.eligible[p]}
    if any(t not in index or index[t] not in allowed for t in wanted):
        raise ValueError("Demand origin unavailable or crosses a protected partition")
    forecaster=DemandForecaster.from_saved(model_dir)
    if not np.allclose(forecaster.profile,data.profile,atol=1e-6,rtol=0):
        raise ValueError("Saved demand profile differs from source path")
    table={"demand_xgb_v1":{},"training_calendar_profile":{}}
    start=perf_counter()
    for first in range(0,len(wanted),64):
        subset=wanted[first:first+64]
        requests=[demand_request(data,index[t]) for t in subset]
        responses=forecaster.forecast_many(requests)
        for t,request,response in zip(subset,requests,responses):
            calendar=assemble_response(request,
                                       profile_forecast(target_times(t),forecaster.profile),
                                       "training_calendar_profile")
            for name,value in (("demand_xgb_v1",response),
                               ("training_calendar_profile",calendar)):
                if validated_demand(value,t,name) is None:
                    raise ValueError(f"Invalid demand response {name} at {t}")
                table[name][t]=value
    hashes={}
    for name,values in table.items():
        digest=sha256()
        for t,response in sorted(values.items()):
            digest.update(t.isoformat().encode())
            digest.update(np.asarray(response.predicted_demand_kw,dtype=np.float32).tobytes())
        hashes[name]=digest.hexdigest()
    return data,table,{"decision_count":len(wanted),"response_sha256":hashes,
                       "generation_runtime_s":perf_counter()-start}


def provider_for(name, prices, solar, demand):
    if name in ("original","demand_only","calendar_demand"):
        solar_table=solar_name=None
    else:
        solar_table=solar["solar_hybrid_tuned"]
        solar_name="solar_hybrid_tuned"
    if name in ("original","solar_only"):
        demand_table=demand_name=None
    elif name=="calendar_demand":
        demand_table=demand["training_calendar_profile"]
        demand_name="training_calendar_profile"
    else:
        demand_table=demand["demand_xgb_v1"]
        demand_name="demand_xgb_v1"
    return CombinedProvider(prices,solar_table,solar_name,demand_table,demand_name)


class OfflineEpisodeOracle:
    """Future truth exists only in this offline diagnostic wrapper."""

    def __init__(self,practical,episode,index,*,price=False,solar=False,demand=False):
        self.practical=practical
        self.episode=episode
        self.index=index
        self.price=price;self.solar=solar;self.demand=demand
        self.edge_steps=0

    def forecast(self,view,config,horizon):
        base=self.practical.forecast(view,config,horizon)
        if len(base)!=horizon or self.practical.price_fallbacks or self.practical.solar_fallbacks or self.practical.demand_fallbacks:
            raise ValueError("Oracle requires fresh matched practical inputs")
        output=[]
        for offset,predicted in enumerate(base):
            at=self.index+offset
            if at>=len(self.episode):
                self.edge_steps+=1
                output.append(predicted)  # Matched practical forecast beyond edge.
                continue
            actual=self.episode[at]
            if actual.time!=predicted.time:
                raise ValueError("Offline oracle target misaligned")
            output.append(replace(predicted,
                                  buy_price=actual.buy_price if self.price else predicted.buy_price,
                                  sell_price=actual.sell_price if self.price else predicted.sell_price,
                                  solar_kw=actual.solar_kw if self.solar else predicted.solar_kw,
                                  load_kw=actual.load_kw if self.demand else predicted.load_kw))
        return output


def run_new_policy(config,previous,episode,original_spot,prices,solar,demand,name):
    oracle=name in ORACLES
    practical_name=("demand_only" if name=="demand_oracle" else
                    "combined" if oracle else name)
    practical=provider_for(practical_name,prices,solar,demand)
    requests=[];edge_steps=0

    def controller(view,c,index):
        nonlocal edge_steps
        provider=practical
        if oracle:
            provider=OfflineEpisodeOracle(practical,episode,index,
                                          price=name=="all_oracle",
                                          solar=name!="demand_oracle",
                                          demand=True)
        action=forecast_action(view,c,provider,HORIZON,
                               DEFAULT_ENERGY_BIN_KWH,INTERNAL_VALUE)
        requests.append(action)
        if oracle:
            edge_steps+=provider.edge_steps
        return action

    metrics,rows=run_episode(config,episode,controller,EVALUATOR_VALUE,previous)
    if practical.price_fallbacks or practical.solar_fallbacks or practical.demand_fallbacks:
        raise ValueError("Complete development episode unexpectedly used a fallback")
    return {"metrics":_enrich(_extra_import_metrics(metrics,rows,config),rows,
                              original_spot,config),
            "trace":_trace(rows,config),"requested_actions_kw":requests,
            "fallbacks":{"price":0,"solar":0,"demand":0},
            "oracle_edge_practical_target_steps":edge_steps,
            "oracle_practical_control":practical_name if oracle else None,
            "source":"offline_episode_oracle" if oracle else "validated_combined_responses"}


def prepare():
    config,episodes,prices,_original,_bottleneck,_histories,prior_meta=prepare_prior()
    saved=json.loads(SOLAR_RESULT.read_text(encoding="utf-8"))
    if (saved["metadata"]["prior_sha256"]!=file_hash(PRIOR_RESULTS) or
            saved["metadata"]["prior_metadata"]!=prior_meta or
            saved["metadata"]["solar_model_sha256"]!=file_hash(SOLAR_MODEL) or
            saved["metadata"]["solar_results_sha256"]!=file_hash(SOLAR_RESULTS) or
            saved["metadata"]["selection_sha256"]!=file_hash(SELECTION)):
        raise ValueError("Frozen solar-MPC source changed")
    selection=freeze_crossover()
    solar_data,solar,solar_meta=prepare_solar_responses(episodes,selection)
    if (saved["metadata"]["solar_source_sha256"]!=solar_data.source_hashes or
            saved["metadata"]["solar_response"]["response_sha256"]!=solar_meta["response_sha256"]):
        raise ValueError("Frozen solar response fingerprint changed")
    demand_data,demand,demand_meta=prepare_demand_responses(episodes)
    economic=json.loads(ECONOMIC_RESULT.read_text(encoding="utf-8"))
    if (economic["metadata"]["source_sha256"]!=file_hash(SOLAR_RESULT) or
            set(economic["windows"])!=set(WINDOWS) or
            any(not economic["windows"][d]["milp"]["replay_agrees"] or
                economic["windows"][d]["milp"]["status"]!="kOptimal"
                for d in WINDOWS)):
        raise ValueError("Certified economic source changed")
    meta={"spec_sha256":file_hash(SPEC),"solar_result_sha256":file_hash(SOLAR_RESULT),
          "economic_result_sha256":file_hash(ECONOMIC_RESULT),
          "demand_model_sha256":file_hash(DEMAND_DIR/"demand_xgb.json"),
          "demand_design_sha256":file_hash(DEMAND_DIR/"design.json"),
          "demand_source_sha256":demand_data.source_hashes,
          "demand_response_sha256":demand_meta["response_sha256"],
          "solar_response_sha256":solar_meta["response_sha256"],
          "price_checkpoint_metadata":prior_meta,
          "internal_terminal_value":INTERNAL_VALUE,
          "evaluation_terminal_value":EVALUATOR_VALUE,
          "energy_bin_kwh":DEFAULT_ENERGY_BIN_KWH,"horizon_steps":HORIZON,
          "held_out":"December 2025-February 2026 untouched"}
    return (config,episodes,prices,solar,demand,saved,economic,meta,
            {"solar_s":solar_meta["generation_runtime_s"],
             "demand_s":demand_meta["generation_runtime_s"]})


def _case_keys(stage):
    if stage=="tuning":
        return [("observed",d) for d in TUNE_WINDOWS]
    if stage=="evaluation":
        return [("observed",d) for d in EVALUATE_WINDOWS]
    if stage=="original":
        return [(s,d) for s in ("observed","capped") for d in DAYS]
    if stage=="oracles":
        return [("observed",d) for d in WINDOWS]
    if stage=="all":
        return (_case_keys("tuning")+_case_keys("original")+
                _case_keys("evaluation"))
    raise ValueError(stage)


def _frozen_selection(result):
    if any(d not in result["episodes"] or
           not all(name in result["episodes"][d]["policies"] for name in PRACTICAL)
           for d in TUNE_WINDOWS):
        raise ValueError("All tuning practical results required before selection")
    scores={name:sum(result["episodes"][d]["policies"][name]["metrics"]["adjusted_reward"]
                     for d in TUNE_WINDOWS) for name in PRACTICAL}
    best=max(PRACTICAL,key=lambda name:scores[name])
    return {"rule":"highest three-window sum of adjusted reward among four fixed practical policies",
            "scores_aud":scores,"selected":best,
            "controller_status":"original remains provisional pending user review"}


def run(stage="all",output=OUTPUT):
    config,episodes,prices,solar,demand,saved,economic,meta,prep_time=prepare()
    if output.exists():
        result=json.loads(output.read_text(encoding="utf-8"))
        if result["metadata"]!=meta:
            raise ValueError("Combined MPC checkpoint identity differs")
    else:
        result={"metadata":meta,"preparation_runtime_s":prep_time,
                "episodes":{},"tuning_selection":None,"smoke":None}
        output.parent.mkdir(parents=True,exist_ok=True)
        _write_json_atomic(output,result)
    if stage=="smoke":
        key=("observed",DAYS[0]);previous,episode,spot=episodes[key]
        provider=provider_for("combined",prices[key],solar,demand)
        from solaralpha.decision_time import decision_view
        views=[decision_view(obs.time,.5,previous if i==0 else episode[i-1],config)
               for i,obs in enumerate(episode[:12])]
        actions=[forecast_action(v,config,provider,HORIZON,DEFAULT_ENERGY_BIN_KWH,INTERNAL_VALUE)
                 for v in views]
        summary={"actions_kw":actions,"fallbacks":
                 [provider.price_fallbacks,provider.solar_fallbacks,provider.demand_fallbacks]}
        result["smoke"]=summary;_write_json_atomic(output,result)
        return summary
    keys=_case_keys(stage)
    for scenario,day in keys:
        key=f"{scenario}:{day}" if day in DAYS else day
        previous,episode,spots=episodes[(scenario,day)]
        if key not in result["episodes"]:
            result["episodes"][key]={"group":"original" if day in DAYS else
                                     "tuning" if day in TUNE_WINDOWS else "evaluation",
                                     "scenario":scenario,"day":day,"policies":{}}
        entry=result["episodes"][key]
        for name,old in (("original","solar_persistence_original"),
                         ("solar_only","solar_hybrid_tuned"),
                         ("decision_threshold","decision_threshold"),
                         ("decision_self","decision_self")):
            if name not in entry["policies"]:
                prior=saved["episodes"][key]["policies"][old]
                validate_saved_policy(config,episode,prior)
                entry["policies"][name]={"metrics":dict(prior["metrics"]),"trace":prior["trace"],
                                          "source":"replay_verified_solar_mpc_v1",
                                          "wall_runtime_s":prior.get("wall_runtime_s",0.0)}
        for name in NEW_PRACTICAL:
            if name in entry["policies"]:
                continue
            clock=perf_counter()
            new=run_new_policy(config,previous,episode,spots,prices[(scenario,day)],
                               solar,demand,name)
            new["wall_runtime_s"]=perf_counter()-clock
            entry["policies"][name]=new
            _write_json_atomic(output,result)
            print(key,name,round(new["metrics"]["adjusted_reward"],4),
                  round(new["wall_runtime_s"],2),flush=True)
        _write_json_atomic(output,result)
        if all(d in result["episodes"] for d in TUNE_WINDOWS) and result["tuning_selection"] is None:
            result["tuning_selection"]=_frozen_selection(result)
            _write_json_atomic(output,result)
            print("frozen tuning selection",result["tuning_selection"],flush=True)
    if stage=="oracles":
        for day in WINDOWS:
            key=day;previous,episode,spots=episodes[("observed",day)]
            if key not in result["episodes"] or not all(n in result["episodes"][key]["policies"] for n in PRACTICAL):
                raise ValueError("Run practical window controls before oracles")
            entry=result["episodes"][key]
            for name in ORACLES:
                if name in entry["policies"]:
                    continue
                clock=perf_counter()
                new=run_new_policy(config,previous,episode,spots,prices[("observed",day)],
                                   solar,demand,name)
                new["wall_runtime_s"]=perf_counter()-clock
                entry["policies"][name]=new
                _write_json_atomic(output,result)
                print(day,name,round(new["metrics"]["adjusted_reward"],4),
                      round(new["wall_runtime_s"],2),flush=True)
            entry["certified_milp"]={k:v for k,v in economic["windows"][day]["milp"].items()
                                     if k!="actions_kw"}
            _write_json_atomic(output,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("smoke","tuning","original","evaluation",
                                           "oracles","all"),default="all")
    args=parser.parse_args()
    result=run(args.stage)
    print(json.dumps(result if args.stage=="smoke" else
                     {"completed_episodes":len(result["episodes"]),
                      "tuning_selection":result["tuning_selection"]},
                     indent=2),flush=True)


if __name__=="__main__":
    main()
