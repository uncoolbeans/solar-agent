"""Single horizon-conditioned XGBoost fit for the modeled solar proxy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from .dataset import (FEATURE_NAMES, HORIZONS, feature_rows, load_data,
                      sampled_hourly_origins, target_matrix)


OUTPUT = ROOT / "data/models/solar_forecast_v1"
SPEC = ROOT / "data/SOLAR_FORECAST_EXPERIMENT_SPEC.md"
PARAMETERS = {
    "objective": "reg:absoluteerror", "eval_metric": "mae", "tree_method": "hist",
    "n_estimators": 250, "max_depth": 5, "learning_rate": .05,
    "subsample": .8, "colsample_bytree": .8, "min_child_weight": 10,
    "reg_alpha": .1, "reg_lambda": 1.0, "early_stopping_rounds": 20,
    "random_state": 42, "n_jobs": 8,
}


def design(data, output=OUTPUT):
    counts = {part: {"all_five_minute_origins": len(data.eligible[part]),
                     "hourly_rotating_origins": len(sampled_hourly_origins(data, part))}
              for part in ("train", "tune", "evaluate")}
    rows = {part: counts[part]["hourly_rotating_origins"]*len(HORIZONS)
            for part in ("train", "tune")}
    estimate = {part: {"feature_matrix_mib": rows[part]*len(FEATURE_NAMES)*4/2**20,
                       "target_vector_mib": rows[part]*4/2**20}
                for part in rows}
    result = {"schema_version": 1, "source_csv_sha256": data.source_hashes,
              "spec_sha256": sha256(SPEC.read_bytes()).hexdigest(),
              "feature_order": FEATURE_NAMES, "horizon_minutes": HORIZONS,
              "counts": counts, "training_array_estimate": estimate,
              "parameters": PARAMETERS,
              "target": "modeled AC solar proxy kW at exact five-minute interval start",
              "split": "2023-2024 train; 2025 Jan-Jun tune; 2025 Jul-Nov reused development",
              "held_out": "December 2025-February 2026 never loaded"}
    output.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output / "design.json", result)
    return result


def train(output=OUTPUT):
    import xgboost as xgb
    data = load_data()
    fixed = design(data, output)
    selected = {part: sampled_hourly_origins(data, part) for part in ("train", "tune")}
    start = perf_counter()
    x_train = feature_rows(data, selected["train"])
    y_train = target_matrix(data, selected["train"]).ravel().astype(np.float32)
    x_tune = feature_rows(data, selected["tune"])
    y_tune = target_matrix(data, selected["tune"]).ravel().astype(np.float32)
    if np.any(data.codes[selected["train"]] != 0) or np.any(data.codes[selected["tune"]] != 1):
        raise ValueError("Chronological model partitions crossed")
    model = xgb.XGBRegressor(**PARAMETERS)
    fit_start = perf_counter()
    model.fit(x_train, y_train, eval_set=[(x_train, y_train), (x_tune, y_tune)],
              verbose=False)
    fit_time = perf_counter()-fit_start
    model_path = output / "solar_xgb.json"
    model.save_model(model_path)
    metadata = {"design_sha256": sha256((output / "design.json").read_bytes()).hexdigest(),
                "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
                "feature_order": FEATURE_NAMES, "best_iteration": int(model.best_iteration),
                "fit_runtime_s": fit_time, "prepare_and_fit_runtime_s": perf_counter()-start,
                "model_bytes": model_path.stat().st_size,
                "learning_curve": model.evals_result(),
                "training_rows": len(y_train), "tuning_rows": len(y_tune),
                "early_stopping_note": "pooled raw MAE equals the mean of 144 horizon MAEs because each sampled origin contributes all horizons; physical clipping is applied only at inference"}
    _write_json_atomic(output / "model_metadata.json", metadata)
    print(json.dumps({"counts": fixed["counts"], "best_iteration": model.best_iteration,
                      "fit_runtime_s": fit_time, "model_bytes": metadata["model_bytes"]}, indent=2),
          flush=True)
    return metadata


def load_model(output=OUTPUT):
    import xgboost as xgb
    design_record = json.loads((output / "design.json").read_text(encoding="utf-8"))
    metadata = json.loads((output / "model_metadata.json").read_text(encoding="utf-8"))
    path = output / "solar_xgb.json"
    if (tuple(design_record["feature_order"]) != FEATURE_NAMES or
            tuple(metadata["feature_order"]) != FEATURE_NAMES or
            metadata["model_sha256"] != sha256(path.read_bytes()).hexdigest() or
            metadata["design_sha256"] != sha256((output / "design.json").read_bytes()).hexdigest()):
        raise ValueError("Saved solar model identity or feature ordering differs")
    model = xgb.XGBRegressor()
    model.load_model(path)
    return model, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("design", "train"))
    args = parser.parse_args()
    if args.stage == "design":
        print(json.dumps(design(load_data()), indent=2))
    else:
        train()


if __name__ == "__main__":
    main()
