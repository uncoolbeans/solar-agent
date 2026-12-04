"""Two matched 48-hour initial-SOC development diagnostics, no controller retuning."""

from dataclasses import replace
import json
from time import perf_counter

import numpy as np

from solaralpha.continuous_financial import (OUT, RESULT, case_path,load_cache,
                                            load_continuous,prepare_cache,provider,
                                            save_trace,sha)
from solaralpha.dynamic_terminal_experiment import _extra_import_metrics
from solaralpha.forecast_mpc_experiment import _enrich
from solaralpha.historical_pipeline import ROOT,_write_json_atomic
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH,forecast_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_sim import Config
from solaralpha.terminal_sensitivity import episode_hash


SPEC=ROOT/"data/START_ENERGY_SENSITIVITY_SPEC.md"
OUTPUT=OUT/"start_energy_sensitivity.json"
KEYS=("feb","aug")
N=576


def run():
    manifest=prepare_cache()
    main=(json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() else
          {"episodes":{key:json.loads(case_path(key).read_text(encoding="utf-8"))
                       for key in KEYS}})
    if any(not {"original","combined"}.issubset(main["episodes"][key]["policies"])
           for key in KEYS):
        raise ValueError("Starting-energy control traces are incomplete")
    if OUTPUT.exists():
        result=json.loads(OUTPUT.read_text(encoding="utf-8"))
        if result["spec_sha256"]!=sha(SPEC):
            raise ValueError("Starting-energy design changed")
    else:
        result={"spec_sha256":sha(SPEC),"cases":{}}
    for key in KEYS:
        previous,episode,_extension,spot,_=load_continuous(key)
        episode=episode[:N];spot=spot[:N]
        tables=load_cache(key,manifest)
        for soc in (.3,.5,.7):
            config=replace(Config(),initial_soc=soc)
            for name in ("original","combined"):
                identifier=f"{key}:{soc:.1f}:{name}"
                if identifier in result["cases"]:
                    continue
                start=perf_counter()
                prefix_reference=None
                if soc==.5:
                    entry=main["episodes"][key]["policies"][name]
                    if sha(ROOT/entry["trace_file"])!=entry["trace_sha256"]:
                        raise ValueError("Natural 14-day trace changed")
                    with np.load(ROOT/entry["trace_file"]) as saved:
                        requests=saved["action_kw"][:N].copy()
                        prefix_reference=(float(saved["cumulative_cash_aud"][N-1]),
                                          float(saved["cumulative_net_aud"][N-1]),
                                          float(saved["soc"][N-1]))
                    controller=lambda view,c,i:float(requests[i])
                else:
                    forecaster=provider(name,tables)
                    controller=lambda view,c,i:forecast_action(
                        view,c,forecaster,144,DEFAULT_ENERGY_BIN_KWH,.15)
                metrics,rows=run_episode(config,episode,controller,.20,previous)
                if prefix_reference is not None and any(abs(a-b)>1e-8 for a,b in
                    zip((metrics["cash_flow"],metrics["reward"],metrics["final_soc"]),
                        prefix_reference)):
                    raise ValueError("Starting-energy natural prefix replay changed")
                if soc!=.5 and any((forecaster.price_fallbacks,
                                     forecaster.solar_fallbacks,
                                     forecaster.demand_fallbacks)):
                    raise ValueError("Starting-energy forecast fallback")
                metrics=_enrich(_extra_import_metrics(metrics,rows,config),rows,spot,config)
                trace=OUT/f"start_{key}_{soc:.1f}_{name}.npz"
                digest=save_trace(trace,rows,config.capacity_kwh*soc,config)
                result["cases"][identifier]={"source_hash":episode_hash(episode),
                                              "initial_soc":soc,"policy":name,
                                              "metrics":metrics,
                                              "trace_file":trace.relative_to(ROOT).as_posix(),
                                              "trace_sha256":digest,
                                              "wall_runtime_s":perf_counter()-start,
                                              "method":"replay_natural_prefix" if soc==.5 else
                                              "replanned_same_fixed_mpc"}
                _write_json_atomic(OUTPUT,result)
                print(identifier,round(metrics["cash_flow"],3),
                      round(metrics["reward"],3),flush=True)
    return result


if __name__=="__main__":
    run()
