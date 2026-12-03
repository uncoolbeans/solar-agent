"""Train one compact demand XGBoost and evaluate five matched 144-point methods."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from .dataset import (FEATURE_NAMES, HORIZONS, MAX_KW, baseline_predictions,
                      bound_forecast, feature_rows, load_data, sampled_hourly_origins,
                      target_matrix)


OUTPUT = ROOT/"data/models/demand_forecast_v1"
SPEC = ROOT/"data/ECONOMIC_DEMAND_EXPERIMENT_SPEC.md"
PARAMETERS = {
    "objective":"reg:absoluteerror", "eval_metric":"mae", "tree_method":"hist",
    "n_estimators":250, "max_depth":5, "learning_rate":.05,
    "subsample":.8, "colsample_bytree":.8, "min_child_weight":10,
    "reg_alpha":.1, "reg_lambda":1.0, "early_stopping_rounds":20,
    "random_state":42, "n_jobs":8,
}
METHODS = ("latest_persistence","previous_local_day","previous_local_week",
           "training_calendar_profile","demand_xgb_v1")


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _profile_sources(source_hashes):
    return {k:v for k,v in source_hashes.items()
            if k<"2025-01" or k=="alternative_demand_v1"}


def design(data, output=OUTPUT):
    counts = {part:{"all_five_minute_origins":len(data.eligible[part]),
                    "hourly_rotating_origins":len(sampled_hourly_origins(data,part))}
              for part in ("train","tune","evaluate")}
    rows = {part:counts[part]["hourly_rotating_origins"]*144 for part in ("train","tune")}
    output.mkdir(parents=True,exist_ok=True)
    record = {"schema_version":1,"source_csv_sha256":data.source_hashes,
              "spec_sha256":sha(SPEC),"feature_order":FEATURE_NAMES,
              "horizon_minutes":HORIZONS,"counts":counts,
              "training_array_estimate":{p:{"feature_matrix_mib":rows[p]*len(FEATURE_NAMES)*4/2**20,
                                             "target_vector_mib":rows[p]*4/2**20}
                                         for p in rows},
              "parameters":PARAMETERS,"target":"realised modeled household demand kW at five-minute interval start",
              "split":"2023-2024 train; 2025 Jan-Jun tune; 2025 Jul-Nov reused development",
              "held_out":"December 2025-February 2026 never loaded"}
    _write_json_atomic(output/"design.json",record)
    profile = {"source":"training_only_local_weekday_five_minute_median",
               "source_sha256":_profile_sources(data.source_hashes),
               "values_kw":[float(x) for x in data.profile]}
    _write_json_atomic(output/"training_profile.json",profile)
    return record


def train(output=OUTPUT,data=None):
    import xgboost as xgb
    data = load_data() if data is None else data
    fixed = design(data,output)
    train_origins = sampled_hourly_origins(data,"train")
    tune_origins = sampled_hourly_origins(data,"tune")
    if np.any(data.codes[train_origins] != 0) or np.any(data.codes[tune_origins] != 1):
        raise ValueError("Demand model partitions crossed")
    start = perf_counter()
    x_train = feature_rows(data,train_origins)
    y_train = target_matrix(data,train_origins).ravel().astype(np.float32)
    x_tune = feature_rows(data,tune_origins)
    y_tune = target_matrix(data,tune_origins).ravel().astype(np.float32)
    model = xgb.XGBRegressor(**PARAMETERS)
    fit_start = perf_counter()
    model.fit(x_train,y_train,eval_set=[(x_train,y_train),(x_tune,y_tune)],verbose=False)
    fit_s = perf_counter()-fit_start
    model_path = output/"demand_xgb.json"
    model.save_model(model_path)
    metadata = {"design_sha256":sha(output/"design.json"),"model_sha256":sha(model_path),
                "profile_sha256":sha(output/"training_profile.json"),
                "feature_order":FEATURE_NAMES,"best_iteration":int(model.best_iteration),
                "fit_runtime_s":fit_s,"prepare_and_fit_runtime_s":perf_counter()-start,
                "model_bytes":model_path.stat().st_size,"learning_curve":model.evals_result(),
                "training_rows":len(y_train),"tuning_rows":len(y_tune),
                "early_stopping_note":"Pooled sampled-origin MAE equals mean of 144 horizon MAEs because every sampled origin contributes all horizons; final selection uses all-origin tuning"}
    _write_json_atomic(output/"model_metadata.json",metadata)
    print(json.dumps({"counts":fixed["counts"],"best_iteration":model.best_iteration,
                      "fit_runtime_s":fit_s,"model_bytes":metadata["model_bytes"]},indent=2),flush=True)
    return metadata


def load_model(output=OUTPUT):
    import xgboost as xgb
    design_record = json.loads((output/"design.json").read_text(encoding="utf-8"))
    meta = json.loads((output/"model_metadata.json").read_text(encoding="utf-8"))
    profile = json.loads((output/"training_profile.json").read_text(encoding="utf-8"))
    path = output/"demand_xgb.json"
    if (tuple(design_record["feature_order"]) != FEATURE_NAMES or
            tuple(meta["feature_order"]) != FEATURE_NAMES or
            meta["model_sha256"] != sha(path) or
            meta["design_sha256"] != sha(output/"design.json") or
            meta["profile_sha256"] != sha(output/"training_profile.json") or
            profile["source_sha256"] !=
            _profile_sources(design_record["source_csv_sha256"])):
        raise ValueError("Saved demand model/profile identity or feature ordering differs")
    model = xgb.XGBRegressor()
    model.load_model(path)
    return model,meta


def _scores(actual,predicted):
    error = predicted-actual
    return {"mae_kw":float(np.abs(error).mean()),
            "rmse_kw":float(np.sqrt(np.mean(error.astype(np.float64)**2))),
            "bias_kw":float(error.mean())}


def _daily_scores(data,origins,actual,predicted):
    positions = {int(i):j for j,i in enumerate(origins)}
    energy, morning, evening = [],[],[]
    for i in origins:
        local = data.local[int(i)]
        if local.hour != 0 or local.minute != 0:
            continue
        noon = int(i)+144
        if noon not in positions or data.local[noon].hour != 12 or data.local[noon].date() != local.date():
            continue
        day = local.date()
        if (data.local[int(i)+287].date() != day or
                (int(i)+288 < len(data.local) and data.local[int(i)+288].date() == day)):
            continue  # Only complete 24-hour Sydney days.
        a = np.concatenate((actual[positions[int(i)]],actual[positions[noon]]))
        p = np.concatenate((predicted[positions[int(i)]],predicted[positions[noon]]))
        energy.append(float((p.sum()-a.sum())/12))
        morning.append(float(p[72:120].max()-a[72:120].max()))  # 06:00-09:55
        evening.append(float(p[204:264].max()-a[204:264].max())) # 17:00-21:55
    def summary(values):
        return {"days":len(values),"mae":float(np.mean(np.abs(values))) if values else None,
                "bias":float(np.mean(values)) if values else None}
    return {"daily_energy_kwh":summary(energy),"morning_peak_kw":summary(morning),
            "evening_peak_kw":summary(evening)}


def evaluate_partition(data,part,model,low,high,batch=256):
    origins = data.eligible[part]
    actual = target_matrix(data,origins)
    predictions = baseline_predictions(data,origins)
    ml = np.empty_like(actual)
    inference_s = 0.0
    clipping = 0
    for start in range(0,len(origins),batch):
        section = origins[start:start+batch]
        x = feature_rows(data,section)
        clock = perf_counter()
        raw = np.asarray(model.predict(x),dtype=np.float32)
        inference_s += perf_counter()-clock
        clipping += int(np.count_nonzero((raw < 0)|(raw > MAX_KW)))
        ml[start:start+len(section)] = bound_forecast(raw).reshape(len(section),144)
    predictions["demand_xgb_v1"] = ml
    result = {"origins":len(origins),"target_pairs":int(actual.size),
              "model_inference_s":inference_s,
              "model_inference_ms_per_144_point_decision":inference_s/len(origins)*1000,
              "model_clipped_target_pairs":clipping,"methods":{}}
    target_indices = origins[:,None]+np.arange(144)[None,:]
    actual_flat = actual.ravel()
    weekends = data.weekday[target_indices].ravel() >= 5
    masks = {"low_load_train_p10":actual_flat <= low,
             "high_load_train_p90":actual_flat >= high,
             "weekday":~weekends,"weekend":weekends}
    for name in METHODS:
        pred = np.asarray(predictions[name],dtype=np.float32)
        if pred.shape != actual.shape or not np.isfinite(pred).all():
            raise ValueError("Demand method predictions not matched")
        per_horizon = [_scores(actual[:,h],pred[:,h]) for h in range(144)]
        flat = pred.ravel()
        result["methods"][name] = {
            **_scores(actual,pred),
            "per_horizon":per_horizon,
            "conditional":{key:{"n":int(mask.sum()),**_scores(actual_flat[mask],flat[mask])}
                           for key,mask in masks.items()},
            "daily":_daily_scores(data,origins,actual,pred),
        }
    # Retain small, identical-origin trajectory samples for reproducible figures.
    sample_indices = [j for j,i in enumerate(origins) if
                      data.local[int(i)].hour == 6 and data.local[int(i)].minute == 0][:15]
    result["samples"] = [{"origin_utc":data.times[int(origins[j])].isoformat(),
                          "actual_kw":actual[j].tolist(),
                          "predicted_kw":{name:np.asarray(predictions[name][j]).tolist()
                                          for name in METHODS}}
                         for j in sample_indices]
    return result


def evaluate(output=OUTPUT,data=None):
    data = load_data() if data is None else data
    fixed = json.loads((output/"design.json").read_text(encoding="utf-8"))
    if fixed["source_csv_sha256"] != data.source_hashes or fixed["spec_sha256"] != sha(SPEC):
        raise ValueError("Demand evaluation dataset or fixed design differs")
    model,meta = load_model(output)
    train = data.demand[data.codes == 0]
    low,high = np.quantile(train,[.1,.9])
    start = perf_counter()
    tuning = evaluate_partition(data,"tune",model,float(low),float(high))
    selected = min(METHODS,key=lambda key:tuning["methods"][key]["mae_kw"])
    evaluation = evaluate_partition(data,"evaluate",model,float(low),float(high))
    result = {"schema_version":1,"design_sha256":sha(output/"design.json"),
              "model_sha256":meta["model_sha256"],
              "train_load_quantiles_kw":{"p10":float(low),"p90":float(high)},
              "tuning_selection_method":selected,
              "selection_rule":"minimum all-origin tuning mean 144-horizon MAE; no evaluation input",
              "tune":tuning,"evaluate":evaluation,"evaluation_runtime_s":perf_counter()-start}
    _write_json_atomic(output/"results.json",result)
    print(json.dumps({"selected":selected,"tune_mae":{k:v["mae_kw"] for k,v in tuning["methods"].items()},
                      "evaluate_mae":{k:v["mae_kw"] for k,v in evaluation["methods"].items()},
                      "evaluation_runtime_s":result["evaluation_runtime_s"]},indent=2),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("design","train","evaluate"))
    args = parser.parse_args()
    if args.stage == "design":
        print(json.dumps(design(load_data()),indent=2))
    elif args.stage == "train":
        train()
    else:
        evaluate()


if __name__ == "__main__":
    main()
