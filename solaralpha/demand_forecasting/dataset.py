"""Chronological 144-target modeled-demand arrays and completed-history features."""

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from math import pi

import numpy as np

from solaralpha.historical_pipeline import PROCESSED, sydney_zone
from solaralpha.solar_forecasting.dataset import month_names


STEP = timedelta(minutes=5)
HORIZONS = tuple(range(0, 720, 5))
WINDOW = 2028  # Seven days plus one DST hour.
MAX_KW = 20.0
FEATURE_NAMES = (
    "load_lag_5m_kw", "load_lag_15m_kw", "load_lag_60m_kw",
    "load_lag_180m_kw", "load_lag_1440m_kw", "load_lag_10080m_kw",
    "load_trailing_60m_mean_kw", "load_trailing_60m_max_kw",
    "load_trailing_180m_mean_kw", "load_trailing_180m_std_kw",
    "load_change_5m_vs_60m_kw", "target_previous_local_day_kw",
    "target_previous_local_week_kw", "training_weekday_slot_median_kw",
    "target_hour_sin", "target_hour_cos", "target_weekday_sin",
    "target_weekday_cos", "target_year_sin", "target_year_cos",
    "target_weekend", "horizon_minutes",
)


def previous_local_index(target_utc, utc_index, zone, days):
    local = target_utc.astimezone(zone)
    wall = local.replace(tzinfo=None)-timedelta(days=days)
    candidate = wall.replace(tzinfo=zone, fold=local.fold)
    candidate_utc = candidate.astimezone(timezone.utc)
    roundtrip = candidate_utc.astimezone(zone)
    fallback = (roundtrip.replace(tzinfo=None) != wall or
                roundtrip.fold != candidate.fold)
    source_utc = target_utc-timedelta(days=days) if fallback else candidate_utc
    return utc_index.get(source_utc, -1), fallback


@dataclass
class DemandData:
    times: list
    local: list
    demand: np.ndarray
    codes: np.ndarray
    slot: np.ndarray
    hour: np.ndarray
    weekday: np.ndarray
    year: np.ndarray
    prev_day: np.ndarray
    prev_week: np.ndarray
    fallback_day: np.ndarray
    fallback_week: np.ndarray
    profile: np.ndarray
    eligible: dict
    prefix: np.ndarray
    prefix_sq: np.ndarray
    source_hashes: dict


def load_data(processed_dir=PROCESSED):
    """Read only pre-held-out processed months; labels never enter features."""
    times, local, demand, codes, slots = [], [], [], [], []
    hashes = {}
    zone = sydney_zone()
    for month in month_names():
        path = processed_dir/f"{month}_realised.csv"
        quality = json.loads((processed_dir/f"{month}_quality.json").read_text(encoding="utf-8"))
        if any(quality[k] for k in ("aemo_duplicate_intervals", "weather_duplicate_hours",
                                    "missing_aemo_intervals", "missing_weather_intervals",
                                    "invalid_aemo_rows", "invalid_weather_rows")):
            raise ValueError(f"Incomplete historical source month {month}")
        hashes[month] = sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                t = datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00"))
                if t.utcoffset() != timedelta(0) or (times and t-times[-1] != STEP):
                    raise ValueError("Demand source UTC grid is not strictly contiguous")
                local_t = t.astimezone(zone)
                if local_t.isoformat() != row["interval_start_sydney"]:
                    raise ValueError("Demand Sydney timestamp or DST conversion differs")
                value = float(row["realised_modeled_household_load_kw"])
                if not 0 <= value <= MAX_KW:
                    raise ValueError("Invalid modeled demand kW")
                day = local_t.date()
                if row["partition"] == "train" and day < date(2025, 1, 1):
                    code = 0
                elif row["partition"] == "validation" and day <= date(2025, 6, 30):
                    code = 1
                elif row["partition"] == "validation" and day <= date(2025, 11, 30):
                    code = 2
                else:
                    raise ValueError("Unexpected held-out or mismatched demand partition")
                if row["is_development_week"] == "1":
                    if not date(2025, 1, 13) <= day <= date(2025, 1, 19):
                        raise ValueError("Development-week flag differs")
                    code = -1
                times.append(t); local.append(local_t); demand.append(value); codes.append(code)
                slots.append(local_t.weekday()*288+local_t.hour*12+local_t.minute//5)
    demand = np.asarray(demand, dtype=np.float32)
    codes = np.asarray(codes, dtype=np.int8)
    slot = np.asarray(slots, dtype=np.int16)
    utc_index = {t:i for i,t in enumerate(times)}
    day_sources = [previous_local_index(t, utc_index, zone, 1) for t in times]
    week_sources = [previous_local_index(t, utc_index, zone, 7) for t in times]
    prev_day = np.asarray([x[0] for x in day_sources], dtype=np.int32)
    prev_week = np.asarray([x[0] for x in week_sources], dtype=np.int32)
    buckets = [[] for _ in range(2016)]
    for index in np.flatnonzero(codes == 0):
        buckets[int(slot[index])].append(float(demand[index]))
    global_median = float(np.median(demand[codes == 0]))
    profile = np.asarray([np.median(b) if b else global_median for b in buckets],
                         dtype=np.float32)
    if not np.isfinite(profile).all():
        raise ValueError("Training-only demand profile invalid")
    eligible = {name: [] for name in ("train", "tune", "evaluate")}
    for i in range(WINDOW, len(times)-143):
        code = int(codes[i])
        if code < 0 or np.any(codes[i:i+144] != code):
            continue
        day_idx = prev_day[i:i+144]
        week_idx = prev_week[i:i+144]
        if (np.any(day_idx < 0) or np.any(day_idx >= i) or
                np.any(week_idx < 0) or np.any(week_idx >= i)):
            continue
        eligible[("train", "tune", "evaluate")[code]].append(i)
    hours = np.asarray([t.hour+t.minute/60 for t in local], dtype=np.float32)
    weekdays = np.asarray([t.weekday() for t in local], dtype=np.float32)
    years = np.asarray([(t.timetuple().tm_yday-1+(t.hour+t.minute/60)/24)/365.25
                        for t in local], dtype=np.float32)
    return DemandData(times, local, demand, codes, slot, hours, weekdays, years,
                      prev_day, prev_week,
                      np.asarray([x[1] for x in day_sources], dtype=bool),
                      np.asarray([x[1] for x in week_sources], dtype=bool),
                      profile, {k:np.asarray(v, dtype=np.int32) for k,v in eligible.items()},
                      np.concatenate(([0.], np.cumsum(demand, dtype=np.float64))),
                      np.concatenate(([0.], np.cumsum(demand*demand, dtype=np.float64))),
                      hashes)


def sampled_hourly_origins(data, part):
    return np.asarray([i for i in data.eligible[part] if
                       data.local[i].minute//5 == data.local[i].date().toordinal()%12],
                      dtype=np.int32)


def target_matrix(data, origins):
    origins = np.asarray(origins, dtype=np.int32)
    return data.demand[origins[:,None]+np.arange(144)[None,:]]


def baseline_predictions(data, origins):
    origins = np.asarray(origins, dtype=np.int32)
    targets = origins[:,None]+np.arange(144)[None,:]
    if np.any(data.prev_day[targets] >= origins[:,None]) or np.any(data.prev_week[targets] >= origins[:,None]):
        raise ValueError("Seasonal baseline source not completed")
    return {"latest_persistence": np.broadcast_to(data.demand[origins-1,None], targets.shape),
            "previous_local_day": data.demand[data.prev_day[targets]],
            "previous_local_week": data.demand[data.prev_week[targets]],
            "training_calendar_profile": data.profile[data.slot[targets]]}


def feature_rows(data, origins):
    origins = np.asarray(origins, dtype=np.int32)
    if not len(origins):
        return np.empty((0,len(FEATURE_NAMES)), dtype=np.float32)
    o = np.repeat(origins, 144)
    h = np.tile(np.arange(144, dtype=np.int32), len(origins))
    target = o+h
    day = data.prev_day[target]; week = data.prev_week[target]
    if (np.any(o < WINDOW) or np.any(day < 0) or np.any(week < 0) or
            np.any(day >= o) or np.any(week >= o)):
        raise ValueError("Future or missing demand history source")
    d = data.demand
    hour = data.hour[target]; weekday = data.weekday[target]; year = data.year[target]
    mean12 = (data.prefix[o]-data.prefix[o-12])/12
    mean36 = (data.prefix[o]-data.prefix[o-36])/36
    var36 = np.maximum(0,(data.prefix_sq[o]-data.prefix_sq[o-36])/36-mean36*mean36)
    max12 = np.repeat([d[i-12:i].max() for i in origins],144)
    fields = (d[o-1],d[o-3],d[o-12],d[o-36],d[o-288],d[o-2016],
              mean12,max12,mean36,np.sqrt(var36),d[o-1]-d[o-12],
              d[day],d[week],data.profile[data.slot[target]],
              np.sin(hour*2*pi/24),np.cos(hour*2*pi/24),
              np.sin(weekday*2*pi/7),np.cos(weekday*2*pi/7),
              np.sin(year*2*pi),np.cos(year*2*pi),(weekday>=5).astype(np.float32),h*5)
    matrix = np.column_stack(fields).astype(np.float32)
    if matrix.shape != (len(origins)*144,len(FEATURE_NAMES)) or not np.isfinite(matrix).all():
        raise ValueError("Demand feature shape/values changed")
    return matrix


def bound_forecast(values):
    return np.clip(values,0,MAX_KW)
