"""Offline whole-episode financial opportunity objectives and replay proofs."""

import argparse
import json
from math import isfinite
from time import perf_counter

from solaralpha.continuous_financial import (EPISODES, OUT, SPEC, load_continuous,
                                            save_trace, sha)
from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.perfect_foresight import NoFeasibleIncumbentError,optimize_episode
from solaralpha.solar_sim import Config
from solaralpha.terminal_sensitivity import episode_hash


RESULT=OUT/"milp_results.json"
MODES=("adjusted","cash_equal","net_equal")
TIME_LIMIT_S=180.


def _record(key,scope,mode,episode,source,result=None,error=None,wall_s=0.):
    item={"episode":key,"scope":scope,"objective_mode":mode,
          "intervals":len(episode),"source_hash":episode_hash(episode),
          "processed_sha256":source,"time_limit_s":TIME_LIMIT_S,
          "wall_runtime_s":wall_s}
    if error is not None:
        item.update(status="solver_error",error=error,certified=False)
        return item
    trace=OUT/f"milp_{key}_{scope}_{mode}.npz"
    item.update(status=result.status,certified=result.proven_optimal,
                objective_aud=result.objective,objective_bound_aud=result.objective_bound,
                relative_gap=result.relative_gap,
                solver_runtime_s=result.solver_runtime_s,
                model_runtime_s=result.model_runtime_s,
                replay_max_error=result.max_replay_error,
                replay_agrees=result.replay_agrees,
                solver_version=result.solver_version,
                metrics=result.metrics,
                trace_file=trace.relative_to(ROOT).as_posix(),
                trace_sha256=save_trace(trace,result.rows,
                                        Config().capacity_kwh*Config().initial_soc,Config()))
    if mode!="adjusted" and abs(result.metrics["final_soc"]-Config().initial_soc)>1e-6:
        raise ValueError("Equal-SOC solver replay did not close")
    return item


def run(*,retry_uncertified=False,short_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    if RESULT.exists():
        saved=json.loads(RESULT.read_text(encoding="utf-8"))
        if saved["spec_sha256"]!=sha(SPEC):
            raise ValueError("MILP checkpoint design changed")
    else:
        saved={"spec_sha256":sha(SPEC),"time_limit_s":TIME_LIMIT_S,
               "runs":{},"gate":None}
    config=Config()
    def solve(key,scope,mode):
        identifier=f"{key}:{scope}:{mode}"
        if identifier in saved["runs"] and (saved["runs"][identifier]["certified"] or
                                            not retry_uncertified):
            return saved["runs"][identifier]
        prior=saved["runs"].get(identifier)
        previous,main,extension,_spot,source=load_continuous(key)
        episode=(main if scope=="main_14d" else
                 main[:576] if scope=="first_48h" else main+extension)
        start=perf_counter()
        try:
            result=optimize_episode(config,episode,time_limit_s=TIME_LIMIT_S,
                                    objective_mode=mode,
                                    terminal_value_per_kwh=.20)
            item=_record(key,scope,mode,episode,source,result,
                         wall_s=perf_counter()-start)
        except NoFeasibleIncumbentError as exc:
            item=_record(key,scope,mode,episode,source,
                         error=f"{type(exc).__name__}: {exc}",
                         wall_s=perf_counter()-start)
            item.update(status=exc.status,
                        objective_bound_aud=exc.bound if isfinite(exc.bound) else None,
                        relative_gap=(exc.relative_gap if isfinite(exc.relative_gap)
                                      else None),
                        solver_runtime_s=exc.runtime_s)
        except RuntimeError as exc:
            item=_record(key,scope,mode,episode,source,
                         error=f"{type(exc).__name__}: {exc}",
                         wall_s=perf_counter()-start)
        if prior is not None:
            item["prior_attempts"]=[*prior.get("prior_attempts",[]),
                                    {k:prior.get(k) for k in
                                     ("status","certified","objective_aud",
                                      "objective_bound_aud","relative_gap",
                                      "wall_runtime_s")}]
        saved["runs"][identifier]=item
        _write_json_atomic(RESULT,saved)
        print(identifier,item["status"],
              round(item.get("objective_aud",0.),3),
              round(item["wall_runtime_s"],2),flush=True)
        return item
    if short_only:
        for key in EPISODES:
            for mode in MODES:
                solve(key,"first_48h",mode)
        return saved
    first=[solve("feb","main_14d",mode) for mode in MODES]
    feasible=all(item["certified"] and item["wall_runtime_s"]<=TIME_LIMIT_S+10
                 for item in first)
    if saved["gate"] is None:
        saved["gate"]="all_14d" if feasible else "matched_48h_only"
        _write_json_atomic(RESULT,saved)
    if saved["gate"]=="all_14d":
        for key in EPISODES:
            for mode in MODES:
                solve(key,"main_14d",mode)
        if all(saved["runs"][f"{key}:main_14d:{mode}"]["certified"]
               for key in EPISODES for mode in MODES):
            for key in EPISODES:
                for mode in ("cash_equal","net_equal"):
                    solve(key,"with_closing_16d",mode)
        else:
            for key in EPISODES:
                for mode in MODES:
                    solve(key,"first_48h",mode)
    else:
        for key in EPISODES:
            for mode in MODES:
                solve(key,"first_48h",mode)
    return saved


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-uncertified",action="store_true")
    parser.add_argument("--short-only",action="store_true")
    args=parser.parse_args()
    run(retry_uncertified=args.retry_uncertified,short_only=args.short_only)
