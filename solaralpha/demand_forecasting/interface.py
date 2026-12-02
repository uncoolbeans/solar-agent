"""Validated 144-point modeled-household-demand forecast contract."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite, pi

import numpy as np

from solaralpha.historical_pipeline import sydney_zone
from .dataset import (FEATURE_NAMES, HORIZONS, MAX_KW, WINDOW,
                      bound_forecast, previous_local_index)


@dataclass(frozen=True)
class DemandRequest:
    decision_start_utc: datetime
    history_start_utc: datetime
    completed_demand_kw: tuple[float, ...]
    latest_completed_interval_end_utc: datetime
    max_reading_age_minutes: float = 5.0


@dataclass(frozen=True)
class DemandResponse:
    decision_start_utc: datetime
    target_interval_starts_utc: tuple[datetime, ...]
    predicted_demand_kw: tuple[float, ...]
    model_identifier: str
    input_reading_age_minutes: float
    input_valid: bool
    input_status: str
    unit: str = "kW modeled household demand"


def _utc(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("Demand timestamps must be aware UTC")
    return value.astimezone(timezone.utc)


def target_times(decision):
    t = _utc(decision)
    if t.second or t.microsecond or t.minute % 5:
        raise ValueError("Demand decision must be on five-minute grid")
    return tuple(t+timedelta(minutes=h) for h in HORIZONS)


def validate_request(request):
    targets = target_times(request.decision_start_utc)
    first = _utc(request.history_start_utc)
    end = _utc(request.latest_completed_interval_end_utc)
    age = (targets[0]-end).total_seconds()/60
    if age < 0 or not isfinite(request.max_reading_age_minutes) or request.max_reading_age_minutes < 0:
        raise ValueError("Future reading or invalid freshness limit")
    if len(request.completed_demand_kw) != WINDOW or first+WINDOW*timedelta(minutes=5) != end:
        raise ValueError("Need 2028 consecutive completed five-minute demand readings")
    if any(v is not None and (not isfinite(v) or not 0 <= v <= MAX_KW)
           for v in request.completed_demand_kw):
        raise ValueError("Invalid completed demand power")
    if any(v is None for v in request.completed_demand_kw):
        status = "missing"
    elif age > request.max_reading_age_minutes or end != targets[0]:
        status = "stale"
    else:
        status = "fresh"
    return targets, age, status


def profile_forecast(targets, profile):
    zone = sydney_zone()
    return np.asarray([profile[(t.astimezone(zone).weekday()*288+
                                t.astimezone(zone).hour*12+
                                t.astimezone(zone).minute//5)] for t in targets], dtype=np.float32)


def features_from_history(request, profile):
    targets, _, status = validate_request(request)
    if status != "fresh":
        raise ValueError("Cannot construct demand features from missing/stale readings")
    history = np.asarray(request.completed_demand_kw,dtype=np.float32)
    index = {request.history_start_utc+timedelta(minutes=5*i):i for i in range(WINDOW)}
    zone = sydney_zone()
    day, week = [], []
    for t in targets:
        for period, output in ((1, day), (7, week)):
            src, _ = previous_local_index(t,index,zone,period)
            if src < 0 or request.history_start_utc+timedelta(minutes=5*src) >= request.decision_start_utc:
                raise ValueError("Unavailable target-matched completed demand")
            output.append(history[src])
    local = [t.astimezone(zone) for t in targets]
    hour = np.asarray([t.hour+t.minute/60 for t in local],dtype=np.float32)
    weekday = np.asarray([t.weekday() for t in local],dtype=np.float32)
    year = np.asarray([(t.timetuple().tm_yday-1+(t.hour+t.minute/60)/24)/365.25
                       for t in local],dtype=np.float32)
    average36 = float(history[-36:].mean())
    fields = (
        np.full(144,history[-1]),np.full(144,history[-3]),
        np.full(144,history[-12]),np.full(144,history[-36]),
        np.full(144,history[-288]),np.full(144,history[-2016]),
        np.full(144,history[-12:].mean()),np.full(144,history[-12:].max()),
        np.full(144,average36),np.full(144,history[-36:].std()),
        np.full(144,history[-1]-history[-12]),np.asarray(day),np.asarray(week),
        profile_forecast(targets,profile),
        np.sin(hour*2*pi/24),np.cos(hour*2*pi/24),
        np.sin(weekday*2*pi/7),np.cos(weekday*2*pi/7),
        np.sin(year*2*pi),np.cos(year*2*pi),
        (weekday>=5).astype(np.float32),np.asarray(HORIZONS),
    )
    matrix = np.column_stack(fields).astype(np.float32)
    if matrix.shape != (144,len(FEATURE_NAMES)) or not np.isfinite(matrix).all():
        raise ValueError("Demand inference feature schema differs")
    return matrix


def assemble_response(request, values, identifier, status=None):
    targets, age, derived = validate_request(request)
    status = derived if status is None else status
    values = np.asarray(values,dtype=np.float64)
    if values.shape != (144,) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > MAX_KW):
        raise ValueError("Demand response needs 144 finite bounded kW values")
    return DemandResponse(targets[0],targets,tuple(float(v) for v in values),
                          identifier,age,status=="fresh",status)


class DemandForecaster:
    def __init__(self, profile, model=None):
        self.profile = np.asarray(profile,dtype=np.float32)
        if self.profile.shape != (2016,) or not np.isfinite(self.profile).all() or np.any(self.profile < 0):
            raise ValueError("Training-only demand profile has wrong shape")
        self.model = model

    @classmethod
    def from_saved(cls, output=None):
        from solaralpha.historical_pipeline import ROOT
        from .experiment import load_model
        from pathlib import Path
        import json
        output = Path(output) if output is not None else ROOT/"data/models/demand_forecast_v1"
        profile = json.loads((output/"training_profile.json").read_text(encoding="utf-8"))
        model, _ = load_model(output)
        return cls(profile["values_kw"],model)

    def forecast(self, request):
        targets, _, status = validate_request(request)
        fallback = bound_forecast(profile_forecast(targets,self.profile))
        if status == "fresh" and self.model is not None:
            try:
                matrix = features_from_history(request,self.profile)
            except ValueError:
                status = "missing_history_source"
            else:
                return assemble_response(request,bound_forecast(self.model.predict(matrix)),
                                         "demand_xgb_v1")
        return assemble_response(request,fallback,"training_calendar_fallback",status)

    def forecast_many(self, requests):
        """Validate each response while batching only fresh ML inputs."""
        requests=tuple(requests)
        if self.model is None:
            return [self.forecast(request) for request in requests]
        output=[None]*len(requests)
        positions,matrices=[],[]
        for i,request in enumerate(requests):
            _,_,status=validate_request(request)
            if status != "fresh":
                output[i]=self.forecast(request)
                continue
            try:
                x=features_from_history(request,self.profile)
            except ValueError:
                output[i]=self.forecast(request)
                continue
            positions.append(i);matrices.append(x)
        if positions:
            values=np.asarray(self.model.predict(np.concatenate(matrices)),dtype=np.float32)
            values=values.reshape(len(positions),144)
            for row,i in enumerate(positions):
                output[i]=assemble_response(requests[i],bound_forecast(values[row]),
                                            "demand_xgb_v1")
        return output
