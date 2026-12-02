"""Matched 144-horizon solar-proxy baseline and XGBoost evaluation."""

from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from .dataset import (HORIZONS, baseline_predictions, bound_forecast,
                      feature_rows, load_data, target_matrix)
from .experiment import OUTPUT, load_model


RESULT = OUTPUT / "results.json"
PLOTS = ROOT / "plots/forecasting/solar_v1"
REPORT = ROOT / "data/SOLAR_FORECAST_RESULTS.md"
METHODS = ("latest_persistence", "previous_local_day", "training_profile",
           "clear_adjusted_persistence", "solar_xgb_v1")
BATCH = 500


def solar_masks(data):
    dawn = np.zeros(len(data.times), dtype=bool)
    dusk = np.zeros(len(data.times), dtype=bool)
    by_day = {}
    for i, local in enumerate(data.local):
        if data.cos_zenith[i] > 0:
            by_day.setdefault(local.date(), []).append(i)
    for indices in by_day.values():
        dawn[indices[:12]] = True
        dusk[indices[-12:]] = True
    return dawn, dusk


def daily_energy(data, origins, truth, prediction):
    positions = {}
    day_counts = Counter(t.date() for t in data.local)
    for row, origin in enumerate(origins):
        local = data.local[int(origin)]
        if local.minute == 0 and local.hour in (0, 12):
            positions.setdefault(local.date(), {})[local.hour] = row
    errors = []
    for day, pair in positions.items():
        if day_counts[day] != 288 or set(pair) != {0, 12}:
            continue  # Daylight-saving 23/25-hour days and incomplete boundaries.
        a, b = pair[0], pair[12]
        if any(data.local[int(origins[row])+h].date() != day
               for row in (a,b) for h in range(144)):
            continue
        errors.append(float(((prediction[a].sum()+prediction[b].sum()) -
                             (truth[a].sum()+truth[b].sum()))/12))
    return {"count": len(errors), "mae_kwh": float(np.mean(np.abs(errors))) if errors else None,
            "bias_kwh": float(np.mean(errors)) if errors else None,
            "rmse_kwh": float(np.sqrt(np.mean(np.square(errors)))) if errors else None}


def metrics(data, origins, truth, prediction, dawn, dusk):
    target = origins[:,None]+np.arange(144)[None,:]
    err = prediction.astype(np.float64)-truth.astype(np.float64)
    daylight = data.cos_zenith[target] > 0
    negative = data.cos_zenith[target] <= 0
    clear = daylight & (data.cloud[target] <= 25)
    cloudy = daylight & (data.cloud[target] >= 75)
    ramp = data.solar[target] - data.solar[np.maximum(target-1,0)]
    up = daylight & (ramp >= .5)
    down = daylight & (ramp <= -.5)
    previous_prediction = np.concatenate((data.solar[origins-1,None], prediction[:,:-1]), axis=1)
    forecast_ramp = prediction-previous_prediction
    def conditional(mask):
        return {"count": int(mask.sum()),
                "mae_kw": float(np.abs(err[mask]).mean()) if mask.any() else None,
                "bias_kw": float(err[mask].mean()) if mask.any() else None}
    output = {"observations": int(err.size), "mae_kw": float(np.abs(err).mean()),
              "rmse_kw": float(np.sqrt(np.square(err).mean())),
              "bias_kw": float(err.mean()),
              "per_horizon_mae_kw": np.abs(err).mean(axis=0).tolist(),
              "per_horizon_rmse_kw": np.sqrt(np.square(err).mean(axis=0)).tolist(),
              "per_horizon_bias_kw": err.mean(axis=0).tolist(),
              "daylight": conditional(daylight), "night": conditional(negative),
              "clear": conditional(clear), "cloudy": conditional(cloudy),
              "sunrise_first_hour": conditional(dawn[target]),
              "sunset_last_hour": conditional(dusk[target]),
              "ramp_up": conditional(up), "ramp_down": conditional(down),
              "ramp_up_direction_hit": float((forecast_ramp[up]>0).mean()) if up.any() else None,
              "ramp_down_direction_hit": float((forecast_ramp[down]<0).mean()) if down.any() else None,
              "night_actual_positive_intervals": int((truth[negative]>.01).sum()),
              "night_forecast_positive_intervals": int((prediction[negative]>.01).sum()),
              "daily_energy": daily_energy(data, origins, truth, prediction)}
    return output


def predict_part(data, model, part):
    origins = data.eligible[part]
    values = {name: np.empty((len(origins),144), dtype=np.float32) for name in METHODS}
    timings = {"model_inference_s":0.0,"feature_construction_s":0.0,"baselines_s":0.0}
    for start in range(0,len(origins),BATCH):
        block = origins[start:start+BATCH]
        before = perf_counter()
        baseline = baseline_predictions(data,block)
        timings["baselines_s"] += perf_counter()-before
        for name,pred in baseline.items():
            values[name][start:start+len(block)] = pred
        before = perf_counter()
        x = feature_rows(data,block)
        timings["feature_construction_s"] += perf_counter()-before
        before = perf_counter()
        raw = model.predict(x).reshape(len(block),144)
        timings["model_inference_s"] += perf_counter()-before
        targets = block[:,None]+np.arange(144)[None,:]
        values["solar_xgb_v1"][start:start+len(block)] = bound_forecast(raw,
                                                               data.clear_kw[targets])
    return origins,values,timings


def summarise(data,origins,values):
    truth = target_matrix(data,origins)
    dawn,dusk=solar_masks(data)
    return {name:metrics(data,origins,truth,pred,dawn,dusk) for name,pred in values.items()}


def examples(data,origins,values):
    lookup = {(data.local[int(origin)].date().isoformat(),
               data.local[int(origin)].hour,data.local[int(origin)].minute):i
              for i,origin in enumerate(origins)}
    result={}
    for day in ("2025-07-04","2025-09-20","2025-11-26"):
        i=lookup.get((day,7,0))
        if i is None:
            raise ValueError(f"Missing prespecified representative decision {day} 07:00")
        origin=int(origins[i])
        result[day]={"decision_utc":data.times[origin].isoformat(),
                     "target_local_times":[data.local[origin+h].isoformat() for h in range(144)],
                     "actual_kw":data.solar[origin:origin+144].astype(float).tolist(),
                     "cloud_pct":data.cloud[origin:origin+144].astype(float).tolist(),
                     "predicted_kw":{name:pred[i].astype(float).tolist()
                                      for name,pred in values.items()}}
    return result


def run():
    data=load_data()
    design=json.loads((OUTPUT/"design.json").read_text(encoding="utf-8"))
    if data.source_hashes != design["source_csv_sha256"]:
        raise ValueError("Solar source changed after design")
    model,meta=load_model()
    profile_record={"source":"training_only_month_hour_median",
                    "source_sha256":{k:v for k,v in data.source_hashes.items() if k<"2025-01"},
                    "values_kw":data.profile.astype(float).tolist()}
    _write_json_atomic(OUTPUT/"training_profile.json",profile_record)
    tune_origin,tune_values,tune_time=predict_part(data,model,"tune")
    tune_scores=summarise(data,tune_origin,tune_values)
    selected=min(METHODS,key=lambda name:(tune_scores[name]["mae_kw"],METHODS.index(name)))
    selection={"selected":selected,
               "rule":"lowest mean of 144 horizon MAEs on all common January-June five-minute tuning origins",
               "tuning_mae_kw":{name:tune_scores[name]["mae_kw"] for name in METHODS},
               "profile_sha256":sha256((OUTPUT/"training_profile.json").read_bytes()).hexdigest(),
               "model_sha256":meta["model_sha256"]}
    _write_json_atomic(OUTPUT/"selection.json",selection)
    print("Frozen tuning selection",selection["selected"],selection["tuning_mae_kw"],flush=True)
    del tune_values
    eval_origin,eval_values,eval_time=predict_part(data,model,"evaluate")
    eval_scores=summarise(data,eval_origin,eval_values)
    result={"schema_version":1,"design_sha256":sha256((OUTPUT/"design.json").read_bytes()).hexdigest(),
            "selection":selection,"tuning":{"origins":len(tune_origin),"metrics":tune_scores,
                                           "runtime":tune_time},
            "reused_evaluation":{"origins":len(eval_origin),"metrics":eval_scores,
                                 "runtime":eval_time},
            "examples":examples(data,eval_origin,eval_values),
            "source_audit":{"first_utc":data.times[0].isoformat(),
                            "last_utc":data.times[-1].isoformat(),
                            "intervals":len(data.times),
                            "all_monthly_quality_reports_complete":True,
                            "minimum_kw":float(data.solar.min()),
                            "maximum_kw":float(data.solar.max()),
                            "zero_fraction":float((data.solar==0).mean()),
                            "hourly_proxy_changes_within_hour":int(np.sum(
                                (data.solar.reshape(-1,12).max(axis=1)-
                                 data.solar.reshape(-1,12).min(axis=1))>1e-8)),
                            "dst_previous_day_fallback_intervals":int(data.prev_fallback.sum()),
                            "capacity_kw":10.0,"derate":.83,
                            "source_type":"Open-Meteo ERA5 retrospective reanalysis, not issued weather forecasts or home telemetry"},
            "model":{"best_iteration":meta["best_iteration"],
                     "training_runtime_s":meta["fit_runtime_s"],
                     "model_bytes":meta["model_bytes"]}}
    _write_json_atomic(RESULT,result)
    print("Reused evaluation MAE",{n:round(v["mae_kw"],4) for n,v in eval_scores.items()},flush=True)
    return result


def main():
    result=run()
    from .report import write_report
    write_report(result)


if __name__=="__main__":
    main()
