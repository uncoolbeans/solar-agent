"""Continuous, development-only financial replay with frozen forecasts.

Stages: prepare, benchmark, run, close. Future observations are used for
settlement and offline diagnostics only, never by an ordinary controller.
"""

import argparse
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.combined_forecasting import CombinedProvider
from solaralpha.combined_mpc_experiment import prepare_demand_responses
from solaralpha.decision_time import last_observed_self_consumption, last_observed_threshold
from solaralpha.demand_forecasting.interface import DemandResponse
from solaralpha.dynamic_terminal_experiment import _extra_import_metrics
from solaralpha.forecast_mpc_experiment import CAP, _enrich, build_requests
from solaralpha.historical_pipeline import PROCESSED, ROOT, STEP, _write_json_atomic, sydney_zone
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.mpc_bottleneck import archive_responses
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.price_forecasting.features import _assert_month_integrity, load_training_validation_points
from solaralpha.price_forecasting.full_horizon_interface import ForecastResponse
from solaralpha.solar_forecasting.interface import SolarResponse
from solaralpha.solar_mpc_experiment import freeze_crossover, prepare_solar_responses
from solaralpha.solar_sim import Config, Observation, battery_transition
from solaralpha.tariffs import ILLUSTRATIVE_SPOT_LINKED
from solaralpha.terminal_sensitivity import episode_hash


SPEC = ROOT/"data/CONTINUOUS_FINANCIAL_EXPERIMENT_SPEC.md"
OUT = ROOT/"data/derived/continuous_financial_v1"
RESULT = OUT/"results.json"
EPISODES = {"feb":"2025-02-01", "may":"2025-05-01",
            "aug":"2025-08-01", "nov":"2025-11-01"}
TUNING = ("feb","may")
REUSED = ("aug","nov")
MAIN_DAYS = 14
CLOSING_DAYS = 2
HORIZON = 144
INTERNAL_VALUE = .15
EVALUATION_VALUE = .20
MPC = ("original","clear_solar","hybrid_solar","demand_xgb",
       "calendar_demand","combined")
PROVISIONAL_POLICY = "combined"  # User-reviewed promotion; simulation only.
PERSISTENCE_BENCHMARK_POLICY = "original"
POLICIES = ("no_battery","decision_self","decision_threshold",*MPC)
ARRAY_NAMES = ("price","solar_clear","solar_hybrid","demand_xgb","demand_calendar")


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def days_for(key, count=MAIN_DAYS):
    start=date.fromisoformat(EPISODES[key])
    return tuple((start+timedelta(days=i)).isoformat() for i in range(count))


def load_continuous(key):
    """Exact processed-CSV values across local month boundaries, plus prior reading."""
    start=date.fromisoformat(EPISODES[key])
    zone=sydney_zone()
    beginning=datetime.combine(start,datetime.min.time(),zone).astimezone(timezone.utc)
    end=datetime.combine(start+timedelta(days=MAIN_DAYS+CLOSING_DAYS),
                         datetime.min.time(),zone).astimezone(timezone.utc)
    expected=(MAIN_DAYS+CLOSING_DAYS)*288+1
    month_keys={((start-timedelta(days=1)).strftime("%Y-%m")),start.strftime("%Y-%m")}
    chosen=[];sources={}
    for month in sorted(month_keys):
        path=PROCESSED/f"{month}_realised.csv"
        _assert_month_integrity(path)
        sources[month]=sha(path)
        with path.open(encoding="utf-8",newline="") as stream:
            for row in csv.DictReader(stream):
                t=datetime.fromisoformat(row["interval_start_utc"].replace("Z","+00:00"))
                if beginning-STEP<=t<end:
                    chosen.append((t,row))
    chosen.sort(key=lambda pair:pair[0])
    if len(chosen)!=expected or any(t!=beginning+(i-1)*STEP
                                    for i,(t,_) in enumerate(chosen)):
        raise ValueError(f"Continuous episode {key} has a gap or duplicate")
    observations=[];spots=[]
    for t,row in chosen:
        local=t.astimezone(zone)
        if (row["local_date"]!=local.date().isoformat() or
                int(row["local_fold"])!=local.fold or
                row["partition"]!="validation" or row["is_development_week"]=="1"):
            raise ValueError("Episode source partition/local time is invalid")
        spot=float(row["realised_spot_aud_per_kwh"])
        buy,sell=ILLUSTRATIVE_SPOT_LINKED.prices(spot)
        if (abs(buy-float(row["realised_illustrative_buy_aud_per_kwh"]))>1e-10 or
                abs(sell-float(row["realised_illustrative_sell_aud_per_kwh"]))>1e-10):
            raise ValueError("Episode tariff differs from processed source")
        observations.append(Observation(local,float(row["realised_solar_proxy_kw"]),
                                        float(row["realised_modeled_household_load_kw"]),
                                        buy,sell))
        spots.append(spot)
    if len(observations[1:1+MAIN_DAYS*288])!=MAIN_DAYS*288:
        raise ValueError("Main episode is not 14 ordinary Sydney days")
    return observations[0],observations[1:1+MAIN_DAYS*288],observations[1+MAIN_DAYS*288:],np.asarray(spots[1:]),sources


def cache_identity():
    price_dir=ROOT/"data/models/price_full_horizon_v1"
    solar_dir=ROOT/"data/models/solar_forecast_v1"
    demand_dir=ROOT/"data/models/demand_forecast_v1"
    paths=(SPEC,price_dir/"tune_comparison.npz",price_dir/"evaluate_comparison.npz",
           price_dir/"selection.json",solar_dir/"solar_xgb.json",
           solar_dir/"results.json",ROOT/"data/derived/solar_mpc_v1/hybrid_selection.json",
           demand_dir/"demand_xgb.json",demand_dir/"design.json",
           demand_dir/"training_profile.json")
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def prepare_cache():
    OUT.mkdir(parents=True,exist_ok=True)
    identity=cache_identity()
    existing=OUT/"forecast_manifest.json"
    if existing.exists():
        manifest=json.loads(existing.read_text(encoding="utf-8"))
        if manifest["identity"]!=identity:
            raise ValueError("Forecast cache source identity changed")
        for key in EPISODES:
            prior,main,extra,_,sources=load_continuous(key)
            entry=manifest["episodes"][key]
            path=OUT/f"forecasts_{key}.npz"
            if (entry["main_hash"]!=episode_hash(main) or
                    entry["extension_hash"]!=episode_hash(extra) or
                    entry["processed_sha256"]!=sources or sha(path)!=entry["cache_sha256"]):
                raise ValueError(f"Forecast cache or settlement source changed: {key}")
        return manifest
    loaded={key:load_continuous(key) for key in EPISODES}
    episodes={("observed",key):(v[0],v[1],v[3][:MAIN_DAYS*288])
              for key,v in loaded.items()}
    points=load_training_validation_points()
    all_days=tuple(day for key in EPISODES for day in days_for(key))
    requests,samples=build_requests(points,all_days)
    price_by_day=archive_responses(points,requests)
    del requests,samples,points
    selection=freeze_crossover()
    solar_data,solar,solar_meta=prepare_solar_responses(episodes,selection)
    demand_data,demand,demand_meta=prepare_demand_responses(episodes)
    manifest={"schema":1,"identity":identity,"episodes":{},
              "solar_sources":solar_data.source_hashes,
              "demand_sources":demand_data.source_hashes,
              "solar_response_sha256":solar_meta["response_sha256"],
              "demand_response_sha256":demand_meta["response_sha256"],
              "forecast_targets_per_decision":HORIZON}
    for key,(prior,main,extra,spots,sources) in loaded.items():
        times=[obs.time.astimezone(timezone.utc) for obs in main]
        arrays={"epoch_s":np.asarray([int(t.timestamp()) for t in times],dtype=np.int64)}
        price={t:r for day in days_for(key) for t,r in price_by_day[day].items()}
        tables={"price":price,"solar_clear":solar["solar_clear_adjusted"],
                "solar_hybrid":solar["solar_hybrid_tuned"],
                "demand_xgb":demand["demand_xgb_v1"],
                "demand_calendar":demand["training_calendar_profile"]}
        fields={"price":"predicted_wholesale_aud_per_kwh",
                "solar_clear":"predicted_solar_kw","solar_hybrid":"predicted_solar_kw",
                "demand_xgb":"predicted_demand_kw","demand_calendar":"predicted_demand_kw"}
        for name,table in tables.items():
            if any(t not in table or not table[t].input_valid or
                   table[t].decision_start_utc!=t for t in times):
                raise ValueError(f"Incomplete or stale cached {name} input: {key}")
            arrays[name]=np.asarray([getattr(table[t],fields[name]) for t in times],
                                    dtype=np.float32)
            if arrays[name].shape!=(len(main),HORIZON) or not np.isfinite(arrays[name]).all():
                raise ValueError("Forecast cache shape or finite values differ")
        path=OUT/f"forecasts_{key}.npz"
        np.savez_compressed(path,**arrays)
        manifest["episodes"][key]={"start_local":EPISODES[key],
                                    "main_hash":episode_hash(main),
                                    "extension_hash":episode_hash(extra),
                                    "processed_sha256":sources,
                                    "cache_sha256":sha(path),
                                    "decisions":len(main),
                                    "end_forecast_target_utc":(times[-1]+143*STEP).isoformat()}
        print("cached",key,len(main),round(path.stat().st_size/2**20,2),"MiB",flush=True)
    _write_json_atomic(existing,manifest)
    return manifest


class CachedTable:
    """Exact-decision saved predictions; no realised future field is stored here."""
    def __init__(self,epochs,values,kind,identifier):
        self.values=values
        self.index={int(epoch):i for i,epoch in enumerate(epochs)}
        self.kind=kind;self.identifier=identifier

    def get(self,t,default=None):
        i=self.index.get(int(t.timestamp()))
        if i is None or t.utcoffset()!=timedelta(0):
            return default
        targets=tuple(t+j*STEP for j in range(HORIZON))
        values=tuple(float(x) for x in self.values[i])
        fields=(t,targets,values,self.identifier,0.0,True,"fresh")
        if self.kind=="price":
            return ForecastResponse(*fields)
        if self.kind=="solar":
            return SolarResponse(*fields)
        return DemandResponse(*fields)


def load_cache(key,manifest):
    path=OUT/f"forecasts_{key}.npz"
    if sha(path)!=manifest["episodes"][key]["cache_sha256"]:
        raise ValueError("Forecast cache bytes changed")
    with np.load(path) as saved:
        epoch=saved["epoch_s"]
        if (len(epoch)!=MAIN_DAYS*288 or np.any(np.diff(epoch)!=300) or
                any(saved[name].shape!=(len(epoch),HORIZON) or
                    not np.isfinite(saved[name]).all() for name in ARRAY_NAMES)):
            raise ValueError("Forecast cache coverage changed")
        arrays={name:saved[name].copy() for name in ARRAY_NAMES}
    return {"price":CachedTable(epoch,arrays["price"],"price","hybrid_tuned"),
            "solar_clear":CachedTable(epoch,arrays["solar_clear"],"solar","solar_clear_adjusted"),
            "solar_hybrid":CachedTable(epoch,arrays["solar_hybrid"],"solar","solar_hybrid_tuned"),
            "demand_xgb":CachedTable(epoch,arrays["demand_xgb"],"demand","demand_xgb_v1"),
            "demand_calendar":CachedTable(epoch,arrays["demand_calendar"],"demand","training_calendar_profile")}


def provider(name,tables):
    if name=="clear_solar":
        return CombinedProvider(tables["price"],tables["solar_clear"],
                                "solar_clear_adjusted")
    solar=tables["solar_hybrid"] if name in ("hybrid_solar","combined") else None
    solar_id="solar_hybrid_tuned" if solar is not None else None
    demand=(tables["demand_xgb"] if name in ("demand_xgb","combined") else
            tables["demand_calendar"] if name=="calendar_demand" else None)
    demand_id=("demand_xgb_v1" if name in ("demand_xgb","combined") else
               "training_calendar_profile" if name=="calendar_demand" else None)
    return CombinedProvider(tables["price"],solar,solar_id,demand,demand_id)


def _daily(rows,initial_energy,config):
    output={};energy=initial_energy
    for obs,info,_ in rows:
        day=obs.time.date().isoformat()
        if day not in output:
            output[day]={"start_energy_kwh":energy,"receipts_aud":0.,
                         "expense_aud":0.,"wear_aud":0.,"imports_kwh":0.,
                         "exports_kwh":0.,"curtailment_kwh":0.}
        line=output[day]
        for target,source in (("receipts_aud","export_revenue"),("expense_aud","import_cost"),
                              ("wear_aud","wear"),("imports_kwh","import_kwh"),
                              ("exports_kwh","export_kwh"),("curtailment_kwh","curtailed_kwh")):
            line[target]+=info[source]
        energy=None if info["soc"] is None else info["soc"]*config.capacity_kwh
        line["end_energy_kwh"]=energy
    for line in output.values():
        line["cash_aud"]=line["receipts_aud"]-line["expense_aud"]
        line["net_aud"]=line["cash_aud"]-line["wear_aud"]
    return output


def _trace_path(key,name,suffix=""):
    return OUT/f"trace_{key}_{name}{suffix}.npz"


def save_trace(path,rows,initial_energy,config):
    times=np.asarray([int(obs.time.timestamp()) for obs,_,_ in rows],dtype=np.int64)
    power=np.asarray([info["power_kw"] for _,info,_ in rows],dtype=np.float64)
    soc=np.asarray([info["soc"] for _,info,_ in rows],dtype=np.float64)
    imports=np.asarray([info["import_kwh"] for _,info,_ in rows],dtype=np.float64)
    exports=np.asarray([info["export_kwh"] for _,info,_ in rows],dtype=np.float64)
    cash=np.cumsum([info["export_revenue"]-info["import_cost"] for _,info,_ in rows])
    net=np.cumsum([info["reward"] for _,info,_ in rows])
    np.savez_compressed(path,epoch_s=times,action_kw=power,soc=soc,
                        import_kwh=imports,export_kwh=exports,
                        cumulative_cash_aud=cash,cumulative_net_aud=net,
                        initial_energy_kwh=np.asarray(initial_energy))
    return sha(path)


def _spot_split(rows,spot):
    if len(rows)!=len(spot):
        raise ValueError("Spot/settlement row mismatch")
    return {name:{"cash_aud":sum(info["export_revenue"]-info["import_cost"]
                                   for s,(_,info,_) in zip(spot,rows) if (s>CAP)==flag),
                  "net_aud":sum(info["reward"] for s,(_,info,_) in zip(spot,rows)
                                 if (s>CAP)==flag),
                  "intervals":int(np.count_nonzero(spot>CAP) if flag else
                                  np.count_nonzero(spot<=CAP))}
            for name,flag in (("ordinary",False),("spike_tagged",True))}


def run_one(key,name,manifest,*,steps=None):
    config=Config();previous,main,extra,spot,sources=load_continuous(key)
    spot=spot[:len(main)]
    if (episode_hash(main)!=manifest["episodes"][key]["main_hash"] or
            sources!=manifest["episodes"][key]["processed_sha256"]):
        raise ValueError("Policy settlement path differs from cached source")
    if steps is not None:
        main=main[:steps];spot=spot[:steps]
    if name=="no_battery":
        from solaralpha.economic_opportunity import no_battery
        metrics=no_battery(main,config)
        rows=[]
        for obs in main:
            net=obs.load_kw-obs.solar_kw
            imp=max(0.,net)*config.dt
            exp=min(config.export_kw,max(0.,-net))*config.dt
            curt=max(0.,-net-config.export_kw)*config.dt
            info={"power_kw":0.,"soc":None,"import_kwh":imp,"export_kwh":exp,
                  "curtailed_kwh":curt,"import_cost":imp*obs.buy_price,
                  "export_revenue":exp*obs.sell_price,"wear":0.,
                  "reward":exp*obs.sell_price-imp*obs.buy_price}
            rows.append((obs,info,info["reward"]))
        metrics.update(decision_mean_ms=0.,simulation_runtime_s=0.,
                       import_due_to_charging_kwh=0.)
        daily=_daily(rows,None,config)
        trace_hash=None
    else:
        tables=load_cache(key,manifest) if name in MPC else None
        forecaster=provider(name,tables) if tables is not None else None
        rule=(last_observed_self_consumption if name=="decision_self" else
              last_observed_threshold if name=="decision_threshold" else None)
        def controller(view,c,_i):
            return (rule(view,c) if rule is not None else
                    forecast_action(view,c,forecaster,HORIZON,
                                    DEFAULT_ENERGY_BIN_KWH,INTERNAL_VALUE))
        metrics,rows=run_episode(config,main,controller,EVALUATION_VALUE,previous)
        if forecaster is not None and any((forecaster.price_fallbacks,
                                           forecaster.solar_fallbacks,
                                           forecaster.demand_fallbacks)):
            raise ValueError("Unexpected ordinary forecast fallback")
        metrics=_enrich(_extra_import_metrics(metrics,rows,config),rows,spot,config)
        if (abs(metrics["cash_flow"]-(metrics["export_revenue"]-metrics["import_cost"]))>1e-8
                or abs(metrics["reward"]-(metrics["cash_flow"]-metrics["wear"]))>1e-8
                or abs(metrics["adjusted_reward"]-(metrics["reward"]+
                    config.eta_discharge*EVALUATION_VALUE*
                    (metrics["final_soc"]-config.initial_soc)*config.capacity_kwh))>1e-7):
            raise ValueError("Financial accounting changed")
        daily=_daily(rows,config.capacity_kwh*config.initial_soc,config)
        path=_trace_path(key,name,"_benchmark" if steps is not None else "")
        trace_hash=save_trace(path,rows,config.capacity_kwh*config.initial_soc,config)
    return {"metrics":metrics,"daily":daily,"spot_split":_spot_split(rows,spot),
            "trace_sha256":trace_hash,"trace_file":None if trace_hash is None else
            path.relative_to(ROOT).as_posix(),"source_hash":episode_hash(main),
            "start_energy_kwh":None if name=="no_battery" else
            config.capacity_kwh*config.initial_soc,
            "end_energy_kwh":None if name=="no_battery" else
            metrics["final_soc"]*config.capacity_kwh}


def benchmark(key="feb",steps=96):
    manifest=prepare_cache()
    start=perf_counter()
    result=run_one(key,"original",manifest,steps=steps)
    runtime=perf_counter()-start
    data={"episode":key,"decisions":steps,"wall_s":runtime,
          "mean_decision_ms":result["metrics"]["decision_mean_ms"],
          "projected_24_mpc_policy_episodes_h":runtime/steps*MAIN_DAYS*288*len(MPC)*len(EPISODES)/3600,
          "note":"Projection from one short sample; preparation, cache loading and machine load may differ"}
    _write_json_atomic(OUT/"runtime_benchmark.json",data)
    print(json.dumps(data,indent=2),flush=True)
    return data


def case_path(key):
    return OUT/f"episode_{key}.json"


def _load_case(key,manifest):
    path=case_path(key)
    if path.exists():
        case=json.loads(path.read_text(encoding="utf-8"))
        if (case["forecast_manifest_sha256"]!=sha(OUT/"forecast_manifest.json") or
                case["start_local"]!=EPISODES[key]):
            raise ValueError("Episode checkpoint source changed")
        return case
    return {"forecast_manifest_sha256":sha(OUT/"forecast_manifest.json"),
            "start_local":EPISODES[key],
            "partition":"tuning" if key in TUNING else "reused_evaluation",
            "policies":{}}


def run(keys=tuple(EPISODES),names=POLICIES):
    manifest=prepare_cache()
    for key in keys:
        case=_load_case(key,manifest)
        for name in names:
            if name in case["policies"]:
                continue
            start=perf_counter()
            entry=run_one(key,name,manifest)
            entry["wall_runtime_s"]=perf_counter()-start
            case["policies"][name]=entry
            _write_json_atomic(case_path(key),case)
            print(key,name,round(entry["metrics"]["cash_flow"],3),
                  round(entry["metrics"]["reward"],3),
                  round(entry["wall_runtime_s"],1),flush=True)
    return {key:_load_case(key,manifest) for key in keys}


def closing_request(view,config,target_energy_kwh):
    energy=view.soc*config.capacity_kwh
    delta=target_energy_kwh-energy
    if abs(delta)<=1e-8:
        return 0.
    if delta>0:
        return min(config.charge_kw,delta/(config.eta_charge*config.dt))
    return -min(config.discharge_kw,-delta*config.eta_discharge/config.dt)


def close(keys=tuple(EPISODES)):
    manifest=prepare_cache()
    config=Config();target=config.capacity_kwh*config.initial_soc
    for key in keys:
        previous,main,extra,spot,_=load_continuous(key)
        case=_load_case(key,manifest)
        if not all(n in case["policies"] for n in POLICIES):
            raise ValueError("Finish all natural policies before closing")
        for name in POLICIES:
            if name=="no_battery" or "closing" in case["policies"][name]:
                continue
            entry=case["policies"][name]
            with np.load(ROOT/entry["trace_file"]) as saved:
                actions=saved["action_kw"].copy()
                if len(actions)!=len(main) or sha(ROOT/entry["trace_file"])!=entry["trace_sha256"]:
                    raise ValueError("Natural trace changed before closing")
            def controller(view,c,i):
                return float(actions[i]) if i<len(main) else closing_request(view,c,target)
            metrics,rows=run_episode(config,main+extra,controller,EVALUATION_VALUE,previous)
            natural=entry["metrics"]
            prefix=rows[:len(main)]
            if (abs(sum(info["reward"] for _,info,_ in prefix)-natural["reward"])>1e-7 or
                    abs(prefix[-1][1]["soc"]-natural["final_soc"])>1e-8):
                raise ValueError("Continuous closing replay changed natural policy")
            final=metrics["final_soc"]*config.capacity_kwh
            reached=abs(final-target)<=1e-5
            extension=rows[len(main):]
            trace=_trace_path(key,name,"_closed")
            digest=save_trace(trace,rows,target,config)
            entry["closing"]={"full_cash_flow_aud":metrics["cash_flow"],
                              "full_net_reward_aud":metrics["reward"],
                              "full_adjusted_reward_aud":metrics["adjusted_reward"],
                              "end_energy_kwh":final,
                              "target_reached":reached,
                              "extension_cash_aud":sum(info["export_revenue"]-info["import_cost"]
                                                       for _,info,_ in extension),
                              "extension_wear_aud":sum(info["wear"] for _,info,_ in extension),
                              "extension_net_aud":sum(info["reward"] for _,info,_ in extension),
                              "extension_daily":_daily(extension,
                                                       natural["final_soc"]*config.capacity_kwh,config),
                              "trace_file":trace.relative_to(ROOT).as_posix(),
                              "trace_sha256":digest}
            _write_json_atomic(case_path(key),case)
            print("closed",key,name,round(metrics["cash_flow"],3),
                  round(metrics["reward"],3),flush=True)
    return {key:_load_case(key,manifest) for key in keys}


def merge():
    manifest=prepare_cache()
    episodes={key:_load_case(key,manifest) for key in EPISODES}
    if any(set(case["policies"])!=set(POLICIES) for case in episodes.values()):
        raise ValueError("Cannot merge incomplete continuous policies")
    result={"forecast_manifest_sha256":sha(OUT/"forecast_manifest.json"),
            "experiment_spec_sha256":sha(SPEC),"episodes":episodes}
    _write_json_atomic(RESULT,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","benchmark","run","close","merge"))
    parser.add_argument("--episode",choices=tuple(EPISODES),nargs="*")
    parser.add_argument("--policy",choices=POLICIES,nargs="*")
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare_cache()
    elif args.stage=="benchmark":
        benchmark(args.episode[0] if args.episode else "feb")
    elif args.stage=="run":
        run(tuple(args.episode) if args.episode else tuple(EPISODES),
            tuple(args.policy) if args.policy else POLICIES)
    elif args.stage=="close":
        close(tuple(args.episode) if args.episode else tuple(EPISODES))
    else:
        merge()


if __name__=="__main__":
    main()
