"""Small matched financial robustness check on independent-noise demand paths."""

from dataclasses import replace
from datetime import timezone
import json
from time import perf_counter

from solaralpha.combined_mpc_experiment import prepare,prepare_demand_responses,run_new_policy
from solaralpha.decision_time import last_observed_self_consumption,last_observed_threshold
from solaralpha.demand_forecasting.independent_noise import MODEL_DIR,OUTPUT as NOISE_DIR,build
from solaralpha.dynamic_terminal_experiment import _extra_import_metrics
from solaralpha.economic_opportunity import file_hash
from solaralpha.forecast_mpc_experiment import _enrich,_trace
from solaralpha.historical_pipeline import ROOT,_write_json_atomic
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.perfect_foresight import optimize_episode


SPEC = ROOT/"data/DEMAND_NOISE_ROBUSTNESS_SPEC.md"
OUTPUT = ROOT/"data/derived/demand_noise_v1/financial_results.json"
WINDOWS = ("2025-02-20","2025-08-08")


def alternative_episode(data,previous,episode):
    lookup={t:i for i,t in enumerate(data.times)}
    def altered(obs):
        t=obs.time.astimezone(timezone.utc)
        if t not in lookup:
            raise ValueError("Alternative demand episode timestamp missing")
        return replace(obs,load_kw=float(data.demand[lookup[t]]))
    return altered(previous),[altered(obs) for obs in episode]


def _rule(config,previous,episode,spot,policy):
    metrics,rows=run_episode(config,episode,
                            lambda view,c,_index:policy(view,c),.20,previous)
    return {"metrics":_enrich(_extra_import_metrics(metrics,rows,config),rows,spot,config),
            "trace":_trace(rows,config),"source":"recomputed_alternative_path"}


def run(output=OUTPUT):
    config,episodes,prices,solar,_original_demand,_saved,_economic,main_meta,_prep=prepare()
    alt_data,manifest=build()
    if not (file_hash(NOISE_DIR/"demand_kw.npy")==manifest["array_sha256"] and
            alt_data.source_hashes["alternative_demand_v1"]==manifest["array_sha256"]):
        raise ValueError("Alternative demand path identity changed")
    alt_episodes={}
    for day in WINDOWS:
        previous,episode,spot=episodes[("observed",day)]
        alt_previous,alt_episode=alternative_episode(alt_data,previous,episode)
        alt_episodes[("observed",day)]=(alt_previous,alt_episode,spot)
    _data,alt_responses,response_meta=prepare_demand_responses(
        alt_episodes,data=alt_data,model_dir=MODEL_DIR)
    meta={"spec_sha256":file_hash(SPEC),
          "alternative_array_sha256":manifest["array_sha256"],
          "alternative_model_sha256":file_hash(MODEL_DIR/"demand_xgb.json"),
          "main_price_solar_metadata_sha256":__import__("hashlib").sha256(
              json.dumps({k:main_meta[k] for k in ("solar_result_sha256",
                                                  "solar_response_sha256",
                                                  "price_checkpoint_metadata")},
                         sort_keys=True).encode()).hexdigest(),
          "alternative_demand_response_sha256":response_meta["response_sha256"],
          "windows":WINDOWS,"held_out":"December 2025-February 2026 untouched"}
    if output.exists():
        result=json.loads(output.read_text(encoding="utf-8"))
        if result["metadata"]!=meta:
            raise ValueError("Alternative financial checkpoint identity differs")
    else:
        result={"metadata":meta,"episodes":{}}
    for day in WINDOWS:
        previous,episode,spot=alt_episodes[("observed",day)]
        if day not in result["episodes"]:
            result["episodes"][day]={"policies":{}}
        policies=result["episodes"][day]["policies"]
        for name,policy in (("decision_self",last_observed_self_consumption),
                            ("decision_threshold",last_observed_threshold)):
            if name not in policies:
                policies[name]=_rule(config,previous,episode,spot,policy)
                _write_json_atomic(output,result)
        for name,provider_name in (("original","original"),("combined","combined")):
            if name in policies:
                continue
            start=perf_counter()
            entry=run_new_policy(config,previous,episode,spot,prices[("observed",day)],
                                 solar,alt_responses,provider_name)
            entry["wall_runtime_s"]=perf_counter()-start
            policies[name]=entry
            _write_json_atomic(output,result)
            print(day,name,round(entry["metrics"]["adjusted_reward"],4),flush=True)
        if "milp" not in policies:
            solved=optimize_episode(config,episode,time_limit_s=900,
                                    terminal_value_per_kwh=.20)
            if not solved.proven_optimal or solved.relative_gap>1e-7 or not solved.replay_agrees:
                raise RuntimeError("Alternative demand MILP is not certified")
            metrics=_enrich(_extra_import_metrics(solved.metrics,solved.rows,config),
                            solved.rows,spot,config)
            policies["milp"]={"metrics":metrics,"status":solved.status,
                              "relative_gap":solved.relative_gap,
                              "objective_bound":solved.objective_bound,
                              "max_replay_error":solved.max_replay_error,
                              "solver_runtime_s":solved.solver_runtime_s,
                              "actions_kw":solved.actions_kw,
                              "source":"certified_alternative_path_whole_episode"}
            _write_json_atomic(output,result)
            print(day,"milp",round(metrics["adjusted_reward"],4),flush=True)
    return result


if __name__=="__main__":
    run()
