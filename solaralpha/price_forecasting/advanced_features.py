"""Versioned, decision-time-only price and regional-demand feature extension."""

from hashlib import sha256
import json

import numpy as np

from solaralpha.historical_pipeline import ROOT, STEP, _write_json_atomic
from .features import FEATURE_FIELDS, load_training_validation_points
from .full_horizon_dataset import TARGET_DIR, load_targets
from .ml_dataset import _utc


OUTPUT=ROOT/"data/features/advanced_price_v1"
NAMES=("negative_fraction_60m","negative_fraction_360m",
       "negative_run_360m_steps","price_abs_change_60m_mean_aud_per_kwh",
       "demand_trailing_60m_mean_mw","demand_change_5m_vs_1440m_mw")
PRICE_COUNT=4


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def causal_extras(prices,demands,indices):
    """Return six features from indices strictly before each decision index."""
    p=np.asarray(prices,dtype=np.float64)
    d=np.asarray(demands,dtype=np.float64)
    i=np.asarray(indices,dtype=np.int64)
    if (p.ndim!=1 or d.shape!=p.shape or i.ndim!=1 or not np.isfinite(p).all()
            or not np.isfinite(d).all() or np.any(i<288) or np.any(i>len(p))):
        raise ValueError("Invalid complete history or decision index")
    neg=(p<0).astype(np.int32)
    neg_prefix=np.r_[0,np.cumsum(neg,dtype=np.int64)]
    demand_prefix=np.r_[0.,np.cumsum(d,dtype=np.float64)]
    changes=np.r_[0.,np.abs(np.diff(p))]
    change_prefix=np.r_[0.,np.cumsum(changes,dtype=np.float64)]
    run=np.zeros(len(p),dtype=np.uint8)
    for j in range(len(p)):
        run[j]=min(72,int(run[j-1])+1) if neg[j] else 0
    result=np.column_stack((
        (neg_prefix[i]-neg_prefix[i-12])/12,
        (neg_prefix[i]-neg_prefix[i-72])/72,
        run[i-1],
        (change_prefix[i]-change_prefix[i-11])/11,
        (demand_prefix[i]-demand_prefix[i-12])/12,
        d[i-1]-d[i-288],
    )).astype(np.float32)
    if result.shape!=(len(i),len(NAMES)) or not np.isfinite(result).all():
        raise ValueError("Invalid causal feature output")
    return result


def build(data=None,output=OUTPUT):
    """Keep the 41-column files immutable and checksum separate extensions."""
    if (output/"manifest.json").exists():
        return verify(output)
    data=data or load_targets()
    points=load_training_validation_points()
    origin=points[0].time_utc
    prices=np.asarray([p.price_aud_per_kwh for p in points],dtype=np.float64)
    demand=np.asarray([p.regional_demand_mw for p in points],dtype=np.float64)
    output.mkdir(parents=True,exist_ok=True)
    manifest={"schema":1,"names":list(NAMES),"base_names":list(FEATURE_FIELDS),
              "base_target_sha256":_sha(TARGET_DIR/"manifest.json"),
              "source":"completed AEMO-derived NSW1 price and regional demand only",
              "availability":"latest completed interval [t-5,t), zero additional publication delay assumed",
              "files":{}}
    for part,matrix in data.matrices.items():
        indices=np.fromiter((int((_utc(row["decision_start_utc"])-origin)/STEP)
                             for row in matrix.rows),dtype=np.int32,count=len(matrix.rows))
        if np.any(np.diff(indices)<=0) or np.any(indices<288):
            raise ValueError("Origin ordering or historical context changed")
        extra=causal_extras(prices,demand,indices)
        path=output/f"{part}_extra.npy"
        np.save(path,extra)
        manifest["files"][part]={"path":path.relative_to(ROOT).as_posix(),
            "sha256":_sha(path),"rows":len(extra),
            "origin_sha256":sha256("\n".join(r["decision_start_utc"]
                                            for r in matrix.rows).encode()).hexdigest()}
    _write_json_atomic(output/"manifest.json",manifest)
    return manifest


def verify(output=OUTPUT):
    result=json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    if (result["schema"]!=1 or tuple(result["names"])!=NAMES or
            tuple(result["base_names"])!=FEATURE_FIELDS or
            result["base_target_sha256"]!=_sha(TARGET_DIR/"manifest.json")):
        raise ValueError("Advanced feature identity changed")
    for part in ("train","tune","evaluate"):
        item=result["files"][part]
        path=ROOT/item["path"]
        if _sha(path)!=item["sha256"]:
            raise ValueError(f"Advanced {part} feature bytes changed")
        matrix=np.load(path,mmap_mode="r")
        if matrix.shape!=(item["rows"],len(NAMES)) or not np.isfinite(matrix).all():
            raise ValueError("Advanced feature shape or values changed")
    return result


def load(part,output=OUTPUT):
    meta=verify(output)
    if part not in ("train","tune","evaluate"):
        raise ValueError(part)
    return np.load(ROOT/meta["files"][part]["path"],mmap_mode="r")


if __name__=="__main__":
    print(json.dumps(build(),indent=2))
