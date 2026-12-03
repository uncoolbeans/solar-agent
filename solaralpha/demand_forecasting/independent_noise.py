"""Versioned, development-only demand paths with timestamp-keyed independent noise.

The frozen processed data and seven-day replay are never modified.
"""

import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from solaralpha.historical_pipeline import PROCESSED, ROOT, _write_json_atomic
from solaralpha.historical_replay import modeled_load_kw
from .dataset import DemandData, load_data, month_names


OUTPUT = ROOT/"data/derived/demand_noise_v1"
MODEL_DIR = ROOT/"data/models/demand_forecast_independent_noise_v1"
SPEC = ROOT/"data/DEMAND_NOISE_ROBUSTNESS_SPEC.md"
NAMESPACE = b"SolarAlpha independent modeled-demand noise v1|"


def noise_at_utc(t):
    """Stable Gaussian draw; unaffected by requested date-range boundaries."""
    seed=int.from_bytes(sha256(NAMESPACE+t.isoformat().encode()).digest()[:16],"big")
    return Random(seed).gauss(0.0,.10)


def _profile(demand,codes,slot):
    buckets=[[] for _ in range(2016)]
    for i in np.flatnonzero(codes==0):
        buckets[int(slot[i])].append(float(demand[i]))
    median=float(np.median(demand[codes==0]))
    return np.asarray([np.median(values) if values else median for values in buckets],
                      dtype=np.float32)


def _jan_residual_correlation(residuals,data):
    slices={}
    for year in (2023,2024,2025):
        indices=[i for i,t in enumerate(data.local) if t.year==year and t.month==1]
        slices[year]=residuals[indices]
    if len({len(v) for v in slices.values()})!=1:
        raise ValueError("January noise alignment differs")
    return {f"{a}_{b}":float(np.corrcoef(slices[a],slices[b])[0,1])
            for a,b in ((2023,2024),(2023,2025),(2024,2025))}


def build(data=None,output=OUTPUT):
    """Build/verify immutable alternative array, then return a matching data view."""
    data=load_data() if data is None else data
    output.mkdir(parents=True,exist_ok=True)
    path=output/"demand_kw.npy"
    manifest_path=output/"manifest.json"
    source_hashes=data.source_hashes
    if path.exists() and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["source_csv_sha256"]!=source_hashes or
                manifest["spec_sha256"]!=sha256(SPEC.read_bytes()).hexdigest() or
                manifest["array_sha256"]!=sha256(path.read_bytes()).hexdigest()):
            raise ValueError("Alternative demand artifact identity changed")
        demand=np.load(path)
    elif path.exists() or manifest_path.exists():
        raise ValueError("Incomplete alternative demand artifact")
    else:
        values=[];deterministic=[];original=[]
        index=0
        for month in month_names():
            with (PROCESSED/f"{month}_realised.csv").open(encoding="utf-8",newline="") as stream:
                for row in csv.DictReader(stream):
                    if index>=len(data.times) or row["interval_start_utc"]!=data.times[index].isoformat().replace("+00:00","Z"):
                        raise ValueError("Alternative demand timestamp/source alignment changed")
                    base=modeled_load_kw(data.local[index],float(row["realised_temperature_c"]),0)
                    values.append(modeled_load_kw(data.local[index],
                                                  float(row["realised_temperature_c"]),
                                                  noise_at_utc(data.times[index])))
                    deterministic.append(base)
                    original.append(float(row["realised_modeled_household_load_kw"]))
                    index+=1
        if index!=len(data.times):
            raise ValueError("Alternative demand coverage changed")
        demand=np.asarray(values,dtype=np.float32)
        base=np.asarray(deterministic,dtype=np.float32)
        residual=(demand-base).astype(np.float64)
        old_residual=np.asarray(original,dtype=np.float32).astype(np.float64)-base
        corr=_jan_residual_correlation(residual,data)
        old_corr=_jan_residual_correlation(old_residual,data)
        if max(abs(x) for x in corr.values())>.1 or min(old_corr.values())<.999:
            raise ValueError("Timestamp-keyed independent noise diagnostic failed")
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.save(stream,demand)
        tmp.replace(path)
        manifest={"schema_version":1,"source_csv_sha256":source_hashes,
                  "spec_sha256":sha256(SPEC.read_bytes()).hexdigest(),
                  "array_sha256":sha256(path.read_bytes()).hexdigest(),
                  "rows":len(demand),"first_utc":data.times[0].isoformat(),
                  "last_utc":data.times[-1].isoformat(),
                  "algorithm":"SHA-256(namespace|UTC interval start) -> independent Random.gauss(0,0.10) draw; original deterministic modeled_load_kw and 0.15 kW floor",
                  "namespace_sha256":sha256(NAMESPACE).hexdigest(),
                  "january_residual_correlations":corr,
                  "frozen_january_residual_correlations":old_corr,
                  "residual_mean_kw":float(residual.mean()),
                  "residual_std_kw":float(residual.std()),
                  "clipped_at_floor_intervals":int(np.count_nonzero(demand<=.150001)),
                  "held_out":"December 2025-February 2026 untouched"}
        _write_json_atomic(manifest_path,manifest)
    if demand.shape!=data.demand.shape or not np.isfinite(demand).all() or np.any((demand<.15)|(demand>20)):
        raise ValueError("Alternative modeled demand bounds/coverage differ")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes={**source_hashes,"alternative_demand_v1":manifest["array_sha256"]}
    return replace(data,demand=demand,
                   profile=_profile(demand,data.codes,data.slot),
                   prefix=np.concatenate(([0.],np.cumsum(demand,dtype=np.float64))),
                   prefix_sq=np.concatenate(([0.],np.cumsum(demand*demand,dtype=np.float64))),
                   source_hashes=hashes),manifest


def main():
    import argparse
    from .experiment import train,evaluate
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("build","train","evaluate"))
    args=parser.parse_args()
    data,manifest=build()
    if args.stage=="train":
        train(MODEL_DIR,data)
    elif args.stage=="evaluate":
        evaluate(MODEL_DIR,data)
    else:
        print(json.dumps({"rows":manifest["rows"],
                          "january_residual_correlations":manifest["january_residual_correlations"],
                          "frozen_january_residual_correlations":manifest["frozen_january_residual_correlations"]},indent=2))


if __name__=="__main__":
    main()
