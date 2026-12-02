"""Validated, hardware-free 144-point solar-proxy forecast contract."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite, pi, sin, cos

import numpy as np

from solaralpha.historical_pipeline import sydney_zone
from .dataset import (FEATURE_NAMES, HORIZONS, WINDOW, bound_forecast,
                      previous_local_day_index, solar_position)
from .experiment import load_model


@dataclass(frozen=True)
class SolarRequest:
    decision_start_utc: datetime
    history_start_utc: datetime
    completed_solar_kw: tuple[float, ...]
    latest_completed_interval_end_utc: datetime
    max_reading_age_minutes: float = 5.0


@dataclass(frozen=True)
class SolarResponse:
    decision_start_utc: datetime
    target_interval_starts_utc: tuple[datetime, ...]
    predicted_solar_kw: tuple[float, ...]
    model_identifier: str
    input_reading_age_minutes: float
    input_valid: bool
    input_status: str
    unit: str = "kW AC modeled solar proxy"


def utc(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("Solar forecast timestamps must be aware UTC")
    return value.astimezone(timezone.utc)


def target_times(decision):
    t = utc(decision)
    if t.second or t.microsecond or t.minute % 5:
        raise ValueError("Decision must be on a five-minute grid")
    return tuple(t+timedelta(minutes=h) for h in HORIZONS)


def validate_request(request):
    targets = target_times(request.decision_start_utc)
    first = utc(request.history_start_utc)
    latest_end = utc(request.latest_completed_interval_end_utc)
    age = (targets[0]-latest_end).total_seconds()/60
    if age < 0 or not isfinite(request.max_reading_age_minutes) or request.max_reading_age_minutes < 0:
        raise ValueError("Future reading or invalid freshness limit")
    if len(request.completed_solar_kw) != WINDOW or first+WINDOW*timedelta(minutes=5) != latest_end:
        raise ValueError("History must contain 300 consecutive completed five-minute starts")
    if any(value is not None and (not isfinite(value) or not 0 <= value <= 10)
           for value in request.completed_solar_kw):
        raise ValueError("History contains invalid solar power")
    if any(value is None for value in request.completed_solar_kw):
        status = "missing"
    elif age > request.max_reading_age_minutes or latest_end != targets[0]:
        status = "stale"
    else:
        status = "fresh"
    return targets, age, status


def training_profile_forecast(targets, profile):
    zone = sydney_zone()
    cosz = np.asarray([solar_position(t.replace(minute=0)+timedelta(minutes=30))
                       for t in targets], dtype=np.float32)
    clear = (8.3*np.power(cosz,1.2)).astype(np.float32)
    values = np.asarray([profile[(t.astimezone(zone).month-1)*24+t.astimezone(zone).hour]
                         for t in targets], dtype=np.float32)
    return bound_forecast(values, clear), clear


def features_from_history(request, profile):
    targets, _, status = validate_request(request)
    if status != "fresh":
        raise ValueError("Cannot construct ML features from incomplete solar history")
    history = np.asarray(request.completed_solar_kw, dtype=np.float32)
    timestamps = {request.history_start_utc+timedelta(minutes=5*i): i
                  for i in range(WINDOW)}
    zone = sydney_zone()
    season = []
    for t in targets:
        source, _ = previous_local_day_index(t, timestamps, zone)
        if source < 0 or request.history_start_utc+timedelta(minutes=5*source) >= request.decision_start_utc:
            raise ValueError("Previous-day solar source is not completed")
        season.append(history[source])
    _, clear = training_profile_forecast(targets, profile)
    seasonal = np.asarray([profile[(t.astimezone(zone).month-1)*24+t.astimezone(zone).hour]
                           for t in targets], dtype=np.float32)
    hour = np.asarray([t.astimezone(zone).hour+t.astimezone(zone).minute/60
                       for t in targets],dtype=np.float32)
    year = np.asarray([(t.astimezone(zone).timetuple().tm_yday-1+
                        (t.astimezone(zone).hour+t.astimezone(zone).minute/60)/24)/365.25
                       for t in targets],dtype=np.float32)
    cosz = np.asarray([solar_position(t.replace(minute=0)+timedelta(minutes=30))
                       for t in targets],dtype=np.float32)
    now_cosz=np.float32(solar_position((targets[0]-timedelta(minutes=5)).replace(minute=0)+
                                         timedelta(minutes=30)))
    now_clear=float(np.float32(8.3*np.power(now_cosz,1.2)))
    ratio = np.clip(history[-1]/max(now_clear,.5),0,1.5) if now_clear >= .5 else 0.0
    fields = [
        np.full(144, history[-1]), np.full(144, history[-3]),
        np.full(144, history[-12]), np.full(144, history[-36]),
        np.full(144, history[-288]),
        np.full(144, history[-12:].mean()), np.full(144, history[-12:].max()),
        np.full(144, history[-36:].mean()), np.full(144, history[-36:].max()),
        np.full(144, history[-1]-history[-12]), np.asarray(season),
        np.full(144, ratio), np.sin(hour*2*pi/24), np.cos(hour*2*pi/24),
        np.sin(year*2*pi), np.cos(year*2*pi), cosz, clear, seasonal,
        np.asarray(HORIZONS),
    ]
    x = np.column_stack(fields).astype(np.float32)
    if x.shape != (144,len(FEATURE_NAMES)) or not np.isfinite(x).all():
        raise ValueError("Solar inference feature schema differs")
    return x, clear


def assemble_response(request, values, identifier, status=None):
    targets, age, derived = validate_request(request)
    status = derived if status is None else status
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (144,) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 10):
        raise ValueError("Solar response needs 144 finite physically bounded kW values")
    return SolarResponse(targets[0], targets, tuple(float(v) for v in values),
                         identifier, age, status=="fresh", status)


class SolarForecaster:
    def __init__(self, profile, model=None):
        profile = np.asarray(profile, dtype=np.float32)
        if profile.shape != (288,) or not np.isfinite(profile).all() or np.any(profile < 0):
            raise ValueError("Training-only seasonal profile has wrong shape")
        self.profile = profile
        self.model = model

    @classmethod
    def from_saved(cls, output=None):
        from pathlib import Path
        from hashlib import sha256
        from solaralpha.historical_pipeline import ROOT
        output = Path(output) if output is not None else ROOT/"data/models/solar_forecast_v1"
        import json
        profile_path=output/"training_profile.json"
        profile_record = json.loads(profile_path.read_text(encoding="utf-8"))
        selection=json.loads((output/"selection.json").read_text(encoding="utf-8"))
        design=json.loads((output/"design.json").read_text(encoding="utf-8"))
        if profile_record["source"] != "training_only_month_hour_median":
            raise ValueError("Solar profile provenance differs")
        if (selection["profile_sha256"] != sha256(profile_path.read_bytes()).hexdigest() or
                profile_record["source_sha256"] !=
                {k:v for k,v in design["source_csv_sha256"].items() if k<"2025-01"}):
            raise ValueError("Saved training-only profile identity differs")
        model, metadata = load_model(output)
        if selection["model_sha256"] != metadata["model_sha256"]:
            raise ValueError("Frozen solar model selection identity differs")
        return cls(profile_record["values_kw"], model)

    def forecast(self, request):
        targets, _, status = validate_request(request)
        fallback, clear = training_profile_forecast(targets, self.profile)
        if status == "fresh" and self.model is not None:
            try:
                x, clear = features_from_history(request, self.profile)
            except ValueError:
                status = "missing_history_source"
            else:
                values = bound_forecast(self.model.predict(x), clear)
                return assemble_response(request, values, "solar_xgb_v1")
        return assemble_response(request, fallback, "training_profile_fallback", status)

    def forecast_many(self, requests):
        """Same validated contract as forecast(), with one model call per batch."""
        requests = tuple(requests)
        if self.model is None:
            return [self.forecast(request) for request in requests]
        answers = [None] * len(requests)
        positions, matrices, clears = [], [], []
        for i, request in enumerate(requests):
            targets, _, status = validate_request(request)
            if status != "fresh":
                answers[i] = self.forecast(request)
                continue
            try:
                matrix, clear = features_from_history(request, self.profile)
            except ValueError:
                fallback, _ = training_profile_forecast(targets, self.profile)
                answers[i] = assemble_response(request, fallback,
                                               "training_profile_fallback",
                                               "missing_history_source")
                continue
            positions.append(i)
            matrices.append(matrix)
            clears.append(clear)
        if positions:
            predicted = np.asarray(self.model.predict(np.concatenate(matrices)),
                                   dtype=np.float32).reshape(len(positions), len(HORIZONS))
            for row, position in enumerate(positions):
                answers[position] = assemble_response(
                    requests[position], bound_forecast(predicted[row], clears[row]),
                    "solar_xgb_v1")
        return answers
