"""Offline fixed forecast cache and staged MILP-MPC optimisation experiment."""

import argparse
from datetime import timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.forecast_milp_mpc import HORIZON, validate_trajectory
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.mpc_bottleneck import EVALUATE_WINDOWS, TUNE_WINDOWS, load_window
from solaralpha.forecast_mpc_experiment import load_day
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_sim import Config, Observation
from solaralpha.terminal_sensitivity import episode_hash


SPEC=ROOT/"data/FORECAST_MILP_MPC_SPEC.md"
OUT=ROOT/"data/derived/forecast_milp_mpc_v1"
MANIFEST=OUT/"forecast_manifest.json"
PRIOR=ROOT/"data/derived/combined_mpc_v1/results.json"
DAY="2025-11-26"
WINDOWS=TUNE_WINDOWS+EVALUATE_WINDOWS
FIELDS=("solar_kw","load_kw","buy_price","sell_price")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _episode(key):
    return load_day(DAY) if key==DAY else load_window(key)


def _verify_baseline(key,previous,episode):
    source=json.loads(PRIOR.read_text(encoding="utf-8"))
    record=source["episodes"][key if key!=DAY else f"observed:{DAY}"]["policies"]["combined"]
    actions=[row["action_kw"] for row in record["trace"]]
    if len(actions)!=len(episode):
        raise ValueError("Saved combined trajectory length changed")
    replay,_=run_episode(Config(),episode,lambda _v,_c,i:actions[i],.20,previous)
    for name in ("cash_flow","reward","adjusted_reward","final_soc",
                 "throughput_kwh","wear"):
        if abs(replay[name]-record["metrics"][name])>1e-7:
            raise ValueError(f"Saved combined policy changed at {key}: {name}")
    return record


def prepare():
    from solaralpha.combined_mpc_experiment import prepare as old_prepare, provider_for
    OUT.mkdir(parents=True,exist_ok=True)
    if MANIFEST.exists():
        prior_manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
        if (prior_manifest["spec_sha256"]!=digest(SPEC) or
                prior_manifest["prior_results_sha256"]!=digest(PRIOR)):
            raise ValueError("Partial forecast cache source changed")
        for key,entry in prior_manifest["cases"].items():
            _,episode,_=_episode(key)
            path=OUT/f"forecasts_{key}.npz"
            if (episode_hash(episode)!=entry["episode_hash"] or
                    digest(path)!=entry["cache_sha256"]):
                raise ValueError(f"Partial forecast cache changed: {key}")
        if set(prior_manifest["cases"])==set((*WINDOWS,DAY)):
            return verify_manifest()
    start=perf_counter()
    config,episodes,prices,solar,demand,_old,_economic,meta,prep=old_prepare()
    manifest=prior_manifest if MANIFEST.exists() else {"schema":1,"spec_sha256":digest(SPEC),
              "prior_results_sha256":digest(PRIOR),
              "old_preparation_metadata":meta,
              "old_preparation_runtime_s":perf_counter()-start,
              "old_solar_demand_generation_runtime_s":prep,
              "cases":{}}
    if manifest["old_preparation_metadata"]!=meta:
        raise ValueError("Resumed forecast preparation source differs")
    for key in (*WINDOWS,DAY):
        if key in manifest["cases"]:
            continue
        previous,episode,spot=episodes[("observed",key)]
        _verify_baseline(key,previous,episode)
        provider=provider_for("combined",prices[("observed",key)],solar,demand)
        epoch=np.asarray([int(obs.time.timestamp()) for obs in episode],dtype=np.int64)
        values=np.empty((len(episode),HORIZON,len(FIELDS)),dtype=np.float64)
        started=perf_counter()
        for i,obs in enumerate(episode):
            old=previous if i==0 else episode[i-1]
            view=decision_view(obs.time,config.initial_soc,old,config)
            forecast=provider.forecast(view,config,HORIZON)
            if not validate_trajectory(view,config,forecast):
                raise ValueError(f"Incomplete or mistimed frozen forecast: {key} {i}")
            values[i]=np.asarray([[getattr(step,f) for f in FIELDS]
                                  for step in forecast],dtype=np.float64)
        if any((provider.price_fallbacks,provider.solar_fallbacks,
                provider.demand_fallbacks)):
            raise ValueError("Unexpected frozen forecast fallback")
        path=OUT/f"forecasts_{key}.npz"
        np.savez_compressed(path,epoch_s=epoch,values=values)
        manifest["cases"][key]={"rows":len(episode),
            "episode_hash":episode_hash(episode),
            "cache_sha256":digest(path),
            "forecast_assembly_runtime_s":perf_counter()-started,
            "cache_mib":path.stat().st_size/2**20,
            "first_decision_utc":episode[0].time.astimezone(timezone.utc).isoformat(),
            "last_decision_utc":episode[-1].time.astimezone(timezone.utc).isoformat()}
        _write_json_atomic(MANIFEST,manifest)
        print("cached",key,len(episode),round(path.stat().st_size/2**20,2),"MiB",flush=True)
    return manifest


def verify_manifest():
    saved=json.loads(MANIFEST.read_text(encoding="utf-8"))
    if saved["spec_sha256"]!=digest(SPEC) or saved["prior_results_sha256"]!=digest(PRIOR):
        raise ValueError("Forecast-MILP spec or frozen baseline changed")
    if set(saved["cases"])!=set((*WINDOWS,DAY)):
        raise ValueError("Forecast cache incomplete")
    for key,meta in saved["cases"].items():
        _,episode,_=_episode(key)
        path=OUT/f"forecasts_{key}.npz"
        if (len(episode)!=meta["rows"] or episode_hash(episode)!=meta["episode_hash"]
                or digest(path)!=meta["cache_sha256"]):
            raise ValueError(f"Frozen episode or forecast cache changed: {key}")
    return saved


class ArrayProvider:
    """The same stored 144-step observations for DP and MILP decisions."""
    def __init__(self,epoch,values):
        if len(epoch)!=len(values) or values.shape[1:]!=(HORIZON,len(FIELDS)):
            raise ValueError("Forecast cache shape changed")
        self.index={int(t):i for i,t in enumerate(epoch)}
        self.values=values
        self.missing=0

    def forecast(self,view,config,horizon):
        i=self.index.get(int(view.time.timestamp()))
        if i is None or horizon!=HORIZON:
            self.missing+=1
            return []
        result=[Observation(view.time+j*timedelta(hours=config.dt),*map(float,row))
                for j,row in enumerate(self.values[i])]
        if not validate_trajectory(view,config,result,horizon):
            raise ValueError("Cached forecast does not match decision")
        return result


def load_cache(key):
    manifest=verify_manifest()
    path=OUT/f"forecasts_{key}.npz"
    if digest(path)!=manifest["cases"][key]["cache_sha256"]:
        raise ValueError("Forecast cache bytes changed")
    with np.load(path) as saved:
        epoch=saved["epoch_s"].copy()
        values=saved["values"].copy()
    if len(epoch)!=manifest["cases"][key]["rows"] or np.any(np.diff(epoch)!=300):
        raise ValueError("Forecast decision timestamps changed")
    return ArrayProvider(epoch,values)


def sample_states():
    """Deterministic extrema from frozen paths; no new controller outcomes."""
    verify_manifest()
    descriptions=(("negative_spot",TUNE_WINDOWS[0],"min_spot"),
                  ("ordinary_price",TUNE_WINDOWS[0],"median_spot"),
                  ("high_solar",TUNE_WINDOWS[1],"max_solar"),
                  ("high_demand",TUNE_WINDOWS[2],"max_load"),
                  ("expensive_evening",TUNE_WINDOWS[2],"evening_buy"),
                  ("near_reserve",EVALUATE_WINDOWS[0],"min_soc"),
                  ("near_full",EVALUATE_WINDOWS[1],"max_soc"),
                  ("export_headroom",EVALUATE_WINDOWS[1],"max_surplus"),
                  ("first_spike",DAY,"first_spike"),
                  ("largest_spike",DAY,"max_spot"))
    output=[]
    for label,key,criterion in descriptions:
        previous,episode,spot=_episode(key)
        baseline=_verify_baseline(key,previous,episode)
        before=np.asarray([Config().initial_soc]+[r["soc"] for r in baseline["trace"][:-1]])
        if criterion=="min_spot":
            i=int(np.argmin(spot))
        elif criterion=="median_spot":
            i=int(np.argmin(np.abs(spot-np.median(spot))))
        elif criterion=="max_solar":
            i=int(np.argmax([o.solar_kw for o in episode]))
        elif criterion=="max_load":
            i=int(np.argmax([o.load_kw for o in episode]))
        elif criterion=="evening_buy":
            i=max((j for j,o in enumerate(episode) if 17<=o.time.hour<20),
                  key=lambda j:episode[j].buy_price)
        elif criterion=="min_soc":
            i=int(np.argmin(before))
        elif criterion=="max_soc":
            i=int(np.argmax(before))
        elif criterion=="max_surplus":
            i=int(np.argmax([o.solar_kw-o.load_kw for o in episode]))
        elif criterion=="first_spike":
            matches=np.flatnonzero(spot>1.10)
            if not len(matches):
                raise ValueError("Previously studied spike day lost its spike")
            i=int(matches[0])
        else:
            i=int(np.argmax(spot))
        obs=episode[i]
        output.append({"label":label,"episode":key,"index":i,
                       "decision_utc":obs.time.astimezone(timezone.utc).isoformat(),
                       "soc":float(before[i]),"spot_aud_per_kwh":float(spot[i]),
                       "solar_kw":obs.solar_kw,"load_kw":obs.load_kw,
                       "buy_aud_per_kwh":obs.buy_price,
                       "sell_aud_per_kwh":obs.sell_price,
                       "surplus_kw":obs.solar_kw-obs.load_kw})
    path=OUT/"fixed_states.json"
    _write_json_atomic(path,{"spec_sha256":digest(SPEC),"states":output})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","sample"))
    stage=parser.parse_args().stage
    if stage=="prepare":
        prepare()
    else:
        print(json.dumps(sample_states(),indent=2))


if __name__=="__main__":
    main()
