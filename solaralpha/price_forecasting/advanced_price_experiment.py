"""Resumable sparse-horizon advanced price models; tuning precedes evaluation."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import xgboost as xgb

from solaralpha.historical_pipeline import ROOT, _write_json_atomic
from solaralpha.historical_pipeline import sydney_zone
from .advanced_features import NAMES, OUTPUT as FEATURE_DIR, build as build_features, load as load_features
from .bayesian_price import ALPHAS, initial_statistics, online_predict, predict as bayes_predict
from .features import FEATURE_FIELDS
from .full_horizon_dataset import TARGET_DIR, load_targets
from .full_horizon_direct import PARAMS as DIRECT_PARAMS, verified_model
from .ml_dataset import _utc


OUT=ROOT/"data/models/advanced_price_v1"
HORIZONS=(15,60,360,715)
VARIANTS=("price_state","demand_state","full","mean","quantile")
POINTS=("direct","price_state","demand_state","full","mean",
        "quantile_median","bayesian_frozen","bayesian_online")
FEATURE_CHOICE={"price_state":tuple(range(4)),"demand_state":(4,5),
                "full":tuple(range(6)),"mean":(),"quantile":()}


def _sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def parameters(name):
    params={**DIRECT_PARAMS}
    if name=="mean":
        params.update(objective="reg:squarederror",eval_metric="rmse")
    elif name=="quantile":
        params.update(objective="reg:quantileerror",eval_metric="quantile",
                      quantile_alpha=ALPHAS.tolist())
    elif name in ("price_state","demand_state","full"):
        params.update(objective="reg:absoluteerror",eval_metric="mae")
    else:
        raise ValueError(name)
    return params


def matrix(data,part,name):
    base=data.matrices[part].x
    chosen=FEATURE_CHOICE[name]
    if not chosen:
        return base
    extra=np.asarray(load_features(part))[:,chosen]
    if len(extra)!=len(base):
        raise ValueError("Extension and frozen feature origin rows differ")
    return np.concatenate((base,extra),axis=1,dtype=np.float32)


def _paths(horizon,name):
    root=OUT/f"h{horizon:03d}"/name
    return root/"model.json",root/"metadata.json",root/"tune_common.npy"


def train_variant(data,horizon,name):
    if horizon not in HORIZONS or name not in VARIANTS:
        raise ValueError("Unconfigured sparse training experiment")
    path,meta_path,pred_path=_paths(horizon,name)
    if meta_path.exists():
        meta=json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta["feature_names"]!=list(FEATURE_FIELDS)+[NAMES[i] for i in FEATURE_CHOICE[name]]
                or meta["parameters"]!=parameters(name)
                or meta["target_manifest_sha256"]!=_sha(TARGET_DIR/"manifest.json")
                or meta["advanced_manifest_sha256"]!=_sha(FEATURE_DIR/"manifest.json")
                or _sha(path)!=meta["model_sha256"] or
                _sha(pred_path)!=meta["tune_prediction_sha256"]):
            raise ValueError("Saved advanced model does not match this experiment")
        return meta
    col=horizon//5
    target={p:np.asarray(data.targets[p][:,col]) for p in ("train","tune")}
    mask={p:np.isfinite(target[p]) for p in target}
    x_train=matrix(data,"train",name)
    x_tune=matrix(data,"tune",name)
    params=parameters(name)
    model=xgb.XGBRegressor(**params)
    start=perf_counter()
    model.fit(x_train[mask["train"]],target["train"][mask["train"]],
              eval_set=[(x_tune[mask["tune"]],target["tune"][mask["tune"]])],
              verbose=False)
    fit_s=perf_counter()-start
    if not np.isfinite(model.best_score):
        raise ValueError("Nonfinite tuning early-stopping metric")
    start=perf_counter()
    tune_pred=np.asarray(model.predict(x_tune[data.common["tune"]]),dtype=np.float32)
    inference_s=perf_counter()-start
    expected=(int(data.common["tune"].sum()),5) if name=="quantile" else (int(data.common["tune"].sum()),)
    if tune_pred.shape!=expected or not np.isfinite(tune_pred).all():
        raise ValueError("Advanced model predicted invalid common-row shape")
    path.parent.mkdir(parents=True,exist_ok=True)
    model.save_model(path)
    np.save(pred_path,tune_pred)
    meta={"schema":1,"horizon_minutes":horizon,"name":name,
          "feature_names":list(FEATURE_FIELDS)+[NAMES[i] for i in FEATURE_CHOICE[name]],
          "parameters":params,"target_manifest_sha256":_sha(TARGET_DIR/"manifest.json"),
          "advanced_manifest_sha256":_sha(FEATURE_DIR/"manifest.json"),
          "train_rows":int(mask["train"].sum()),"tune_rows":int(mask["tune"].sum()),
          "common_tune_rows":expected[0],"best_iteration":int(model.best_iteration),
          "best_tune_score":float(model.best_score),"train_seconds":fit_s,
          "tune_inference_seconds":inference_s,"model_bytes":path.stat().st_size,
          "model_sha256":_sha(path),"tune_prediction_sha256":_sha(pred_path),
          "xgboost_version":xgb.__version__}
    _write_json_atomic(meta_path,meta)
    print(f"+{horizon:03d} {name}: {fit_s:.1f}s, best={model.best_iteration}, score={model.best_score:.5f}",flush=True)
    return meta


def fit_all(horizons=HORIZONS):
    build_features()
    data=load_targets()
    for h in horizons:
        for name in VARIANTS:
            train_variant(data,h,name)


def _event(actual,pred,condition):
    true=condition(actual)
    guessed=condition(pred)
    tp=int(np.count_nonzero(true&guessed))
    fp=int(np.count_nonzero(~true&guessed))
    fn=int(np.count_nonzero(true&~guessed))
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    return {"actual":int(true.sum()),"predicted":int(guessed.sum()),
            "tp":tp,"fp":fp,"fn":fn,"precision":precision,"recall":recall,
            "f1":2*precision*recall/(precision+recall) if precision+recall else 0.}


def _onset(actual,pred,latest,condition):
    truth=condition(actual)
    guessed=condition(pred)
    prior=condition(latest)
    onset=truth&~prior
    return {"actual_onsets":int(onset.sum()),
            "detected_onsets":int(np.count_nonzero(onset&guessed)),
            "false_onset_signals":int(np.count_nonzero(~truth&~prior&guessed))}


def point_scores(actual,pred,latest=None):
    actual=np.asarray(actual,dtype=np.float64)
    pred=np.asarray(pred,dtype=np.float64)
    if actual.shape!=pred.shape or not np.isfinite(actual).all() or not np.isfinite(pred).all():
        raise ValueError("Point scores require matched finite rows")
    err=pred-actual
    result={"rows":len(actual),"mae":float(np.mean(np.abs(err))),
            "rmse":float(np.sqrt(np.mean(err**2))),"median_ae":float(np.median(np.abs(err))),
            "bias":float(np.mean(err)),"negative":_event(actual,pred,lambda a:a<0),
            "expensive_30c":_event(actual,pred,lambda a:a>=.30),
            "spike_1d":_event(actual,pred,lambda a:a>=1.),
            "negative_actual_mae":float(np.mean(np.abs(err[actual<0])))
                if np.any(actual<0) else None,
            "expensive_actual_mae":float(np.mean(np.abs(err[actual>=.30])))
                if np.any(actual>=.30) else None,
            "ordinary_mae":float(np.mean(np.abs(err[actual<1.])))
                if np.any(actual<1.) else None,
            "spike_mae":float(np.mean(np.abs(err[actual>=1.])))
                if np.any(actual>=1.) else None}
    if latest is not None:
        latest=np.asarray(latest,dtype=np.float64)
        if latest.shape!=actual.shape:
            raise ValueError("Latest completed price rows differ")
        result["negative_onset"]=_onset(actual,pred,latest,lambda a:a<0)
        result["expensive_30c_onset"]=_onset(actual,pred,latest,lambda a:a>=.30)
        result["spike_1d_onset"]=_onset(actual,pred,latest,lambda a:a>=1.)
    return result


def quantile_scores(actual,pred):
    actual=np.asarray(actual,dtype=np.float64)
    pred=np.asarray(pred,dtype=np.float64)
    if pred.shape!=(len(actual),5) or not np.isfinite(pred).all():
        raise ValueError("Quantile shape or values differ")
    diff=actual[:,None]-pred
    pinball=np.maximum(ALPHAS[None,:]*diff,(ALPHAS[None,:]-1)*diff)
    inside=(actual>=pred[:,0])&(actual<=pred[:,4])
    conditions={"negative":actual<0,"ordinary_nonnegative":(actual>=0)&(actual<.30),
                "expensive_30c":actual>=.30,"spike_1d":actual>=1.}
    return {"pinball_by_alpha":{str(a):float(v) for a,v in zip(ALPHAS,pinball.mean(axis=0))},
            "mean_pinball":float(pinball.mean()),
            "coverage_10_90":float(np.mean(inside)),
            "coverage_25_75":float(np.mean((actual>=pred[:,1])&(actual<=pred[:,3]))),
            "width_10_90":float(np.mean(pred[:,4]-pred[:,0])),
            "width_25_75":float(np.mean(pred[:,3]-pred[:,1])),
            "crossing_fraction":float(np.mean(np.any(np.diff(pred,axis=1)<0,axis=1))),
            "coverage_10_90_by_actual":{
                name:{"rows":int(mask.sum()),"coverage":float(np.mean(inside[mask]))
                      if mask.any() else None,"width":float(np.mean((pred[:,4]-pred[:,0])[mask]))
                      if mask.any() else None}
                for name,mask in conditions.items()}}


def _bayes_for_horizon(data,part,horizon):
    col=horizon//5
    train_mask=np.isfinite(data.targets["train"][:,col])
    stats=initial_statistics(data.matrices["train"].x[train_mask],
                             np.asarray(data.targets["train"][train_mask,col]))
    current=data.matrices[part]
    mask=data.common[part]
    x=current.x[mask]
    y=np.asarray(data.targets[part][mask,col])
    frozen=bayes_predict(x,stats)
    if part=="tune":
        all_x=x;all_y=y;start=0
        origins=np.asarray([int(_utc(r["decision_start_utc"]).timestamp())
                            for r,use in zip(current.rows,mask) if use],dtype=np.int64)
    else:
        tune=data.matrices["tune"]
        tune_mask=data.common["tune"]
        tx=tune.x[tune_mask]
        ty=np.asarray(data.targets["tune"][tune_mask,col])
        all_x=np.concatenate((tx,x),axis=0)
        all_y=np.concatenate((ty,y))
        start=len(tx)
        origins=np.asarray([int(_utc(r["decision_start_utc"]).timestamp())
                            for matrix,select in ((tune,tune_mask),(current,mask))
                            for r,use in zip(matrix.rows,select) if use],dtype=np.int64)
    online=online_predict(all_x,all_y,origins,horizon,stats)
    return frozen,{k:v[start:] for k,v in online.items()}


def _predictions(data,part,horizon):
    col=horizon//5
    mask=data.common[part]
    actual=np.asarray(data.targets[part][mask,col])
    x=data.matrices[part].x[mask]
    direct,_=verified_model(horizon,data)
    output={"direct":np.asarray(direct.predict(x),dtype=np.float64)}
    for name in VARIANTS:
        path,meta_path,tune_path=_paths(horizon,name)
        meta=json.loads(meta_path.read_text(encoding="utf-8"))
        if _sha(path)!=meta["model_sha256"] or meta["parameters"]!=parameters(name):
            raise ValueError("Advanced model changed after training")
        if part=="tune":
            if _sha(tune_path)!=meta["tune_prediction_sha256"]:
                raise ValueError("Tuning prediction bytes changed")
            pred=np.load(tune_path)
        else:
            model=xgb.XGBRegressor()
            model.load_model(path)
            pred=model.predict(matrix(data,part,name)[mask])
        output[name]=np.asarray(pred,dtype=np.float64)
    frozen,online=_bayes_for_horizon(data,part,horizon)
    output["bayesian_frozen"]=frozen["point"]
    output["bayesian_online"]=online["point"]
    output["bayesian_frozen_quantiles"]=frozen["quantiles"]
    output["bayesian_online_quantiles"]=online["quantiles"]
    output["quantile_median"]=output["quantile"][:,2]
    return actual,output


def score_partition(part):
    if part not in ("tune","evaluate"):
        raise ValueError(part)
    if part=="evaluate" and not (OUT/"selection.json").exists():
        raise ValueError("Freeze tuning selection before opening reused evaluation")
    data=load_targets()
    report={"partition":part,"horizons":{},
            "target_manifest_sha256":_sha(TARGET_DIR/"manifest.json"),
            "advanced_manifest_sha256":_sha(FEATURE_DIR/"manifest.json")}
    for h in HORIZONS:
        actual,pred=_predictions(data,part,h)
        latest=data.matrices[part].x[data.common[part],
                                     FEATURE_FIELDS.index("price_lag_5m_aud_per_kwh")]
        names={name:point_scores(actual,pred[name],latest) for name in POINTS}
        common_rows=[r for r,use in zip(data.matrices[part].rows,data.common[part]) if use]
        months=np.asarray([(_utc(r["decision_start_utc"])+
                            timedelta(minutes=h)).astimezone(sydney_zone())
                           .strftime("%Y-%m") for r in common_rows])
        monthly={name:{month:float(np.mean(np.abs(pred[name][months==month]-
                                                    actual[months==month])))
                       for month in np.unique(months)} for name in POINTS}
        distributions={name:quantile_scores(actual,pred[name]) for name in
                       ("quantile","bayesian_frozen_quantiles","bayesian_online_quantiles")}
        path=OUT/f"{part}_pred_h{h:03d}.npz"
        np.savez_compressed(path,actual=actual.astype(np.float32),
                            origin_epoch_s=np.asarray([int(_utc(r["decision_start_utc"]).timestamp())
                                                       for r in common_rows],dtype=np.int64),
                            **{k:np.asarray(v,dtype=np.float32) for k,v in pred.items()})
        report["horizons"][str(h)]={"point":names,"distribution":distributions,
                                     "monthly_mae":monthly,
                                     "prediction_file":path.relative_to(ROOT).as_posix(),
                                     "prediction_sha256":_sha(path)}
        print(part,h,"direct",round(names["direct"]["mae"],5),
              "best",min(names,key=lambda k:names[k]["mae"]),flush=True)
    _write_json_atomic(OUT/f"{part}_scores.json",report)
    if part=="tune":
        _freeze_selection(report)
    return report


def score_frozen_baselines():
    """Score prior simple references on the same four common-origin subsets.

    This is a separate diagnostic artifact so the tuning-selection fingerprint
    remains unchanged after its prespecified gate has been frozen.
    """
    data=load_targets()
    report={"schema":1,"rows":"full-trajectory common origins",
            "horizons_minutes":list(HORIZONS),"partitions":{}}
    for part in ("tune","evaluate"):
        report["partitions"][part]={}
        mask=data.common[part]
        x=data.matrices[part].x[mask]
        latest=x[:,FEATURE_FIELDS.index("price_lag_5m_aud_per_kwh")]
        for h in HORIZONS:
            col=h//5
            actual=np.asarray(data.targets[part][mask,col])
            seasonal=np.asarray(data.seasonal[part][mask,col])
            train_target=np.asarray(data.targets["train"][:,col])
            train_median=float(np.median(train_target[np.isfinite(train_target)]))
            report["partitions"][part][str(h)]={
                "persistence":point_scores(actual,latest,latest),
                "daily_seasonal":point_scores(actual,seasonal,latest),
                "training_median":point_scores(
                    actual,np.full(len(actual),train_median),latest),
                "training_median_value":train_median}
    _write_json_atomic(OUT/"matched_baseline_scores.json",report)
    return report


def _freeze_selection(report):
    path=OUT/"selection.json"
    if path.exists():
        saved=json.loads(path.read_text(encoding="utf-8"))
        if saved["tune_scores_sha256"]!=_sha(OUT/"tune_scores.json"):
            raise ValueError("Tuning scores changed after selection")
        return saved
    average={name:float(np.mean([report["horizons"][str(h)]["point"][name]["mae"]
                                 for h in HORIZONS])) for name in POINTS}
    rmse={name:float(np.mean([report["horizons"][str(h)]["point"][name]["rmse"]
                              for h in HORIZONS])) for name in POINTS}
    direct=average["direct"]
    allowed=[]
    for name in POINTS:
        if name=="direct":
            continue
        no_large_horizon_loss=all(
            report["horizons"][str(h)]["point"][name]["mae"]<=1.05*
            report["horizons"][str(h)]["point"]["direct"]["mae"]
            for h in HORIZONS)
        if ((average[name]<=.98*direct and no_large_horizon_loss) or
                (rmse[name]<=.95*rmse["direct"] and average[name]<=1.05*direct)):
            allowed.append(name)
    selected=min(allowed,key=lambda n:(average[n],n)) if allowed else None
    choice={"schema":1,"horizons_minutes":list(HORIZONS),
            "mean_tune_mae":average,"mean_tune_rmse":rmse,
            "eligible_for_full_144":allowed,"selected":selected,
            "gate":"mean MAE <= .98 direct with no horizon >1.05 direct; or mean RMSE <= .95 direct and mean MAE <=1.05 direct",
            "tune_scores_sha256":_sha(OUT/"tune_scores.json")}
    _write_json_atomic(path,choice)
    return choice


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","tune","evaluate","baselines"))
    parser.add_argument("--horizon",type=int,choices=HORIZONS)
    args=parser.parse_args()
    if args.stage=="train":
        fit_all((args.horizon,) if args.horizon is not None else HORIZONS)
    elif args.horizon is not None:
        parser.error("--horizon applies only to training")
    elif args.stage=="baselines":
        score_frozen_baselines()
    else:
        score_partition(args.stage)


if __name__=="__main__":
    main()
