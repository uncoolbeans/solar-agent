"""Matched, ex-post net-demand diagnostics for the combined MPC inputs."""

import json
from math import sqrt

import numpy as np

from solaralpha.combined_mpc_experiment import OUTPUT, PRACTICAL, prepare, provider_for
from solaralpha.decision_time import decision_view
from solaralpha.historical_pipeline import ROOT, _write_json_atomic, sydney_zone
from solaralpha.forecast_mpc_experiment import DAYS
from solaralpha.mpc_bottleneck import EVALUATE_WINDOWS, TUNE_WINDOWS
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.solar_sim import battery_transition


RESULT = ROOT/"data/derived/combined_mpc_v1/net_demand.json"
METHODS = (*PRACTICAL,"calendar_demand")


def _new_accumulator():
    return {"n":np.zeros(144,dtype=np.int64),"abs":np.zeros(144),
            "sq":np.zeros(144),"signed":np.zeros(144),
            "surplus_tp":0,"surplus_fp":0,"surplus_fn":0,"surplus_tn":0,
            "expensive_n":0,"expensive_abs":0.,"expensive_sq":0.,
            "saturation_n":0,"saturation_abs":0.,"saturation_sq":0.,
            "solar_err_sum":0.,"load_err_sum":0.,"solar_sq":0.,
            "load_sq":0.,"cross":0.,"residual_n":0,
            "morning_peak_abs":[],"evening_peak_abs":[]}


def _score(acc):
    n=acc["n"]
    total=int(n.sum())
    tp=acc["surplus_tp"];fp=acc["surplus_fp"];fn=acc["surplus_fn"]
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    count=acc["residual_n"]
    covariance=acc["cross"]/count-(acc["solar_err_sum"]/count)*(acc["load_err_sum"]/count)
    var_s=acc["solar_sq"]/count-(acc["solar_err_sum"]/count)**2
    var_d=acc["load_sq"]/count-(acc["load_err_sum"]/count)**2
    corr=covariance/sqrt(var_s*var_d) if var_s>0 and var_d>0 else None
    return {"n":total,"mae_kw":float(acc["abs"].sum()/total),
            "rmse_kw":float(sqrt(acc["sq"].sum()/total)),
            "bias_kw":float(acc["signed"].sum()/total),
            "per_horizon":[{"horizon_minutes":h*5,"n":int(n[h]),
                            "mae_kw":float(acc["abs"][h]/n[h]),
                            "rmse_kw":float(sqrt(acc["sq"][h]/n[h])),
                            "bias_kw":float(acc["signed"][h]/n[h])}
                           for h in range(144)],
            "surplus_classification":{"tp":tp,"fp":fp,"fn":fn,"tn":acc["surplus_tn"],
                                      "precision":precision,"recall":recall,
                                      "f1":2*precision*recall/(precision+recall)
                                      if precision is not None and recall is not None and precision+recall else None},
            "expensive_import":{"n":acc["expensive_n"],
                                "mae_kw":acc["expensive_abs"]/acc["expensive_n"] if acc["expensive_n"] else None,
                                "rmse_kw":sqrt(acc["expensive_sq"]/acc["expensive_n"]) if acc["expensive_n"] else None},
            "near_export_saturation":{"n":acc["saturation_n"],
                                      "mae_kw":acc["saturation_abs"]/acc["saturation_n"] if acc["saturation_n"] else None,
                                      "rmse_kw":sqrt(acc["saturation_sq"]/acc["saturation_n"]) if acc["saturation_n"] else None},
            "solar_demand_residual_correlation":corr,
            "morning_peak_mae_kw":float(np.mean(acc["morning_peak_abs"])) if acc["morning_peak_abs"] else None,
            "evening_peak_mae_kw":float(np.mean(acc["evening_peak_abs"])) if acc["evening_peak_abs"] else None,
            "peak_days":len(acc["morning_peak_abs"])}


def _update(acc,actual,pred,solar_error,load_error,expensive,saturation,horizon):
    err=pred-actual
    acc["n"][:horizon]+=1
    acc["abs"][:horizon]+=np.abs(err)
    acc["sq"][:horizon]+=err*err
    acc["signed"][:horizon]+=err
    a=actual<0;p=pred<0
    acc["surplus_tp"]+=int(np.count_nonzero(a&p))
    acc["surplus_fp"]+=int(np.count_nonzero(~a&p))
    acc["surplus_fn"]+=int(np.count_nonzero(a&~p))
    acc["surplus_tn"]+=int(np.count_nonzero(~a&~p))
    for mask,prefix in ((expensive,"expensive"),(saturation,"saturation")):
        acc[f"{prefix}_n"]+=int(mask.sum())
        acc[f"{prefix}_abs"]+=float(np.abs(err[mask]).sum())
        acc[f"{prefix}_sq"]+=float(np.square(err[mask]).sum())
    acc["solar_err_sum"]+=float(solar_error.sum())
    acc["load_err_sum"]+=float(load_error.sum())
    acc["solar_sq"]+=float(np.square(solar_error).sum())
    acc["load_sq"]+=float(np.square(load_error).sum())
    acc["cross"]+=float(np.dot(solar_error,load_error))
    acc["residual_n"]+=horizon


def run(output=RESULT):
    config,episodes,prices,solar,demand,_saved,_economic,meta,_times=prepare()
    completed=json.loads(OUTPUT.read_text(encoding="utf-8"))
    if completed["metadata"]!=meta:
        raise ValueError("Combined MPC checkpoint differs from net-demand inputs")
    grouped={"tuning":{m:_new_accumulator() for m in METHODS},
             "reused_evaluation":{m:_new_accumulator() for m in METHODS}}
    samples=[]
    for day in (*TUNE_WINDOWS,*EVALUATE_WINDOWS,*DAYS):
        prior,episode,_spot=episodes[("observed",day)]
        group="tuning" if day in TUNE_WINDOWS else "reused_evaluation"
        n=len(episode)
        # A 24-hour local day needs both midnight/noon forecast origins.
        daily={m:{} for m in METHODS}
        for i,obs in enumerate(episode):
            t=obs.time.astimezone(__import__("datetime").timezone.utc)
            local=obs.time.astimezone(sydney_zone())
            previous=prior if i==0 else episode[i-1]
            k=min(144,n-i)
            truth_s=np.asarray([x.solar_kw for x in episode[i:i+k]])
            truth_d=np.asarray([x.load_kw for x in episode[i:i+k]])
            truth=truth_d-truth_s
            spot=np.asarray([x.buy_price for x in episode[i:i+k]])
            original_s=np.full(k,previous.solar_kw)
            original_d=np.full(k,previous.load_kw)
            hybrid_s=np.asarray(solar["solar_hybrid_tuned"][t].predicted_solar_kw[:k])
            xgb_d=np.asarray(demand["demand_xgb_v1"][t].predicted_demand_kw[:k])
            calendar_d=np.asarray(demand["training_calendar_profile"][t].predicted_demand_kw[:k])
            fields={"original":(original_s,original_d),
                    "solar_only":(hybrid_s,original_d),
                    "demand_only":(original_s,xgb_d),
                    "combined":(hybrid_s,xgb_d),
                    "calendar_demand":(original_s,calendar_d)}
            expensive=(truth>0)&(spot>=.30)
            saturation=truth<=-4.5
            for name,(solar_pred,load_pred) in fields.items():
                predicted=load_pred-solar_pred
                _update(grouped[group][name],truth,predicted,solar_pred-truth_s,
                        load_pred-truth_d,expensive,saturation,k)
                if local.hour in (0,12) and local.minute==0:
                    daily[name][(local.date().isoformat(),local.hour)]=(truth,predicted)
            if len(samples)<6 and day in ("2025-02-20","2025-08-08","2025-10-11") and local.hour==6 and local.minute==0:
                samples.append({"day":day,"origin_utc":t.isoformat(),
                                "actual_net_kw":truth.tolist(),
                                "predicted_net_kw":{name:(d-s).tolist()
                                    for name,(s,d) in fields.items()}})
        for name,by_day in daily.items():
            for local_day,_ in [key for key in by_day if key[1]==0]:
                pair=(local_day,12)
                if pair not in by_day:
                    continue
                a0,p0=by_day[(local_day,0)];a1,p1=by_day[pair]
                if len(a0)!=144 or len(a1)!=144:
                    continue
                a=np.concatenate((a0,a1));p=np.concatenate((p0,p1))
                grouped[group][name]["morning_peak_abs"].append(abs(float(p[72:120].max()-a[72:120].max())))
                grouped[group][name]["evening_peak_abs"].append(abs(float(p[204:264].max()-a[204:264].max())))
    same_state=[]
    for day in ("2025-02-20","2025-08-08","2025-10-11"):
        previous,episode,_=episodes[("observed",day)]
        case=completed["episodes"][day]["policies"]
        original=case["original"]["trace"]
        joint=case["combined"]["trace"]
        i=max(range(len(episode)),key=lambda at:
              abs(joint[at]["action_kw"]-original[at]["action_kw"]))
        obs=episode[i]
        past=previous if i==0 else episode[i-1]
        start_soc=config.initial_soc if i==0 else original[i-1]["soc"]
        view=decision_view(obs.time,start_soc,past,config)
        policies={}
        for name in PRACTICAL:
            provider=provider_for(name,prices[("observed",day)],solar,demand)
            predicted=provider.forecast(view,config,144)
            if len(predicted)!=144 or any((provider.price_fallbacks,provider.solar_fallbacks,
                                           provider.demand_fallbacks)):
                raise ValueError("Same-state practical forecast fallback")
            request=forecast_action(view,config,provider,144,
                                    DEFAULT_ENERGY_BIN_KWH,.15)
            _,info=battery_transition(config,start_soc*config.capacity_kwh,obs,request)
            policies[name]={"requested_kw":request,"executed_kw":info["power_kw"],
                            "immediate_actual_reward_aud":info["reward"],
                            "forecast_first_solar_kw":predicted[0].solar_kw,
                            "forecast_first_demand_kw":predicted[0].load_kw,
                            "forecast_mean_solar_kw":float(np.mean([x.solar_kw for x in predicted])),
                            "forecast_mean_demand_kw":float(np.mean([x.load_kw for x in predicted]))}
        same_state.append({"day":day,"index":i,"time_local":obs.time.astimezone(sydney_zone()).isoformat(),
                           "selected_post_hoc_by":"maximum realised-action difference: combined versus original",
                           "fixed_start_soc":start_soc,"last_completed_solar_kw":past.solar_kw,
                           "last_completed_demand_kw":past.load_kw,
                           "actual_current_solar_kw":obs.solar_kw,
                           "actual_current_demand_kw":obs.load_kw,
                           "policies":policies})
    result={"schema_version":1,"combined_metadata_sha256":__import__("hashlib").sha256(
                json.dumps(meta,sort_keys=True).encode()).hexdigest(),
            "conditions":{"expensive_import":"realised buy >= 0.30 AUD/kWh and actual net demand > 0",
                          "near_export_saturation":"actual net demand <= -4.5 kW",
                          "surplus":"net demand < 0 kW",
                          "target":"only exact target starts inside episode"},
            "groups":{g:{m:_score(acc) for m,acc in methods.items()}
                      for g,methods in grouped.items()},
            "samples":samples,"same_state":same_state}
    _write_json_atomic(output,result)
    print(json.dumps({g:{m:round(v["mae_kw"],4) for m,v in methods.items()}
                      for g,methods in result["groups"].items()},indent=2),flush=True)
    return result


if __name__=="__main__":
    run()
