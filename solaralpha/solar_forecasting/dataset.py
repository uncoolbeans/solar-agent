"""Chronological solar-proxy labels and strictly completed-history features."""

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from math import cos, pi, sin

import numpy as np

from solaralpha.historical_pipeline import PROCESSED, ROOT, sydney_zone
from solaralpha.historical_replay import SOLAR_DERATE
from solaralpha.solar_sim import Config


STEP = timedelta(minutes=5)
HORIZONS = tuple(range(0, 720, 5))
WINDOW = 300  # 25 hours, including fall-DST previous-local-day source.
LATITUDE_DEG = -33.87
LONGITUDE_DEG = 151.21
FEATURE_NAMES = (
    "solar_lag_5m_kw", "solar_lag_15m_kw", "solar_lag_60m_kw",
    "solar_lag_180m_kw", "solar_lag_1440m_kw",
    "solar_trailing_60m_mean_kw", "solar_trailing_60m_max_kw",
    "solar_trailing_180m_mean_kw", "solar_trailing_180m_max_kw",
    "solar_change_5m_vs_60m_kw", "solar_target_previous_local_day_kw",
    "latest_solar_to_clear_ratio", "target_hour_sin", "target_hour_cos",
    "target_year_sin", "target_year_cos", "target_cos_zenith",
    "target_clear_proxy_kw", "training_month_hour_median_kw",
    "horizon_minutes",
)


def month_names():
    return tuple(f"{year}-{month:02d}" for year in (2023, 2024, 2025)
                 for month in range(1, 13) if (year, month) <= (2025, 11))


def solar_position(instant_utc):
    """Approximate NOAA solar cosine at a UTC instant; deterministic only."""
    if instant_utc.utcoffset() != timedelta(0):
        raise ValueError("Solar geometry requires UTC")
    day = instant_utc.timetuple().tm_yday
    hour = instant_utc.hour + instant_utc.minute / 60
    gamma = 2*pi/365 * (day-1+(hour-12)/24)
    decl = (.006918 - .399912*cos(gamma) + .070257*sin(gamma)
            - .006758*cos(2*gamma) + .000907*sin(2*gamma)
            - .002697*cos(3*gamma) + .00148*sin(3*gamma))
    eot = 229.18*(.000075 + .001868*cos(gamma) - .032077*sin(gamma)
                  - .014615*cos(2*gamma) - .040849*sin(2*gamma))
    solar_minutes = (hour*60 + eot + 4*LONGITUDE_DEG) % 1440
    hour_angle = (solar_minutes/4 - 180)*pi/180
    latitude = LATITUDE_DEG*pi/180
    return max(0.0, sin(latitude)*sin(decl) +
               cos(latitude)*cos(decl)*cos(hour_angle))


def previous_local_day_index(target_utc, utc_index, zone):
    local = target_utc.astimezone(zone)
    wall = local.replace(tzinfo=None) - timedelta(days=1)
    candidate = wall.replace(tzinfo=zone, fold=local.fold)
    candidate_utc = candidate.astimezone(timezone.utc)
    roundtrip = candidate_utc.astimezone(zone)
    fallback = (roundtrip.replace(tzinfo=None) != wall or
                roundtrip.fold != candidate.fold)
    source_utc = target_utc - timedelta(days=1) if fallback else candidate_utc
    return utc_index.get(source_utc, -1), fallback


@dataclass
class SolarData:
    times: list
    local: list
    solar: np.ndarray
    radiation: np.ndarray
    cloud: np.ndarray
    codes: np.ndarray
    cos_zenith: np.ndarray
    clear_kw: np.ndarray
    prev_index: np.ndarray
    prev_fallback: np.ndarray
    month_hour: np.ndarray
    hour_float: np.ndarray
    year_float: np.ndarray
    eligible: dict
    profile: np.ndarray
    prefix: np.ndarray
    source_hashes: dict


def load_data(processed_dir=PROCESSED):
    """Load development months only; no held-out path is constructed."""
    times, local, solar, radiation, cloud, codes = [], [], [], [], [], []
    hashes = {}
    config = Config()
    zone = sydney_zone()
    for month in month_names():
        path = processed_dir / f"{month}_realised.csv"
        quality = json.loads((processed_dir / f"{month}_quality.json").read_text(encoding="utf-8"))
        if any(quality[key] for key in ("aemo_duplicate_intervals", "weather_duplicate_hours",
                                         "missing_aemo_intervals", "missing_weather_intervals",
                                         "invalid_aemo_rows", "invalid_weather_rows")):
            raise ValueError(f"Incomplete historical source month {month}")
        hashes[month] = sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                t = datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00"))
                if t.utcoffset() != timedelta(0) or (times and t-times[-1] != STEP):
                    raise ValueError("Solar source UTC grid is not strictly contiguous")
                local_t = t.astimezone(zone)
                if local_t.isoformat() != row["interval_start_sydney"]:
                    raise ValueError("Sydney timestamp or daylight-saving conversion differs")
                power = float(row["realised_solar_proxy_kw"])
                irradiance = float(row["realised_shortwave_radiation_w_m2"])
                if abs(power-min(config.solar_kw, config.solar_kw*SOLAR_DERATE*irradiance/1000)) > 1e-8:
                    raise ValueError("Frozen solar-proxy construction differs")
                if not 0 <= power <= config.solar_kw or not 0 <= irradiance <= 1500:
                    raise ValueError("Invalid solar value or unit")
                day = local_t.date()
                if row["partition"] == "train" and day < date(2025, 1, 1):
                    code = 0
                elif row["partition"] == "validation" and day <= date(2025, 6, 30):
                    code = 1
                elif row["partition"] == "validation" and day <= date(2025, 11, 30):
                    code = 2
                else:
                    raise ValueError("Unexpected held-out or mismatched source partition")
                if row["is_development_week"] == "1":
                    if not date(2025, 1, 13) <= day <= date(2025, 1, 19):
                        raise ValueError("Development week flag differs")
                    code = -1
                times.append(t); local.append(local_t)
                solar.append(power); radiation.append(irradiance)
                cloud.append(float(row["realised_cloud_cover_pct"]))
                codes.append(code)
    solar = np.asarray(solar, dtype=np.float32)
    radiation = np.asarray(radiation, dtype=np.float32)
    cloud = np.asarray(cloud, dtype=np.float32)
    codes = np.asarray(codes, dtype=np.int8)
    if len(times) % 12 or any(t.minute for t in times[::12]):
        raise ValueError("Source hourly boundary differs")
    hour_cos = np.asarray([solar_position(t+timedelta(minutes=30))
                           for t in times[::12]], dtype=np.float32)
    cos_zenith = np.repeat(hour_cos, 12)
    clear_kw = (config.solar_kw*SOLAR_DERATE*np.power(cos_zenith, 1.2)).astype(np.float32)
    utc_index = {t: i for i, t in enumerate(times)}
    previous = [previous_local_day_index(t, utc_index, zone) for t in times]
    prev_index = np.asarray([item[0] for item in previous], dtype=np.int32)
    prev_fallback = np.asarray([item[1] for item in previous], dtype=bool)
    month_hour = np.asarray([(t.month-1)*24+t.hour for t in local], dtype=np.int16)
    hour_float = np.asarray([t.hour+t.minute/60 for t in local], dtype=np.float32)
    year_float = np.asarray([(t.timetuple().tm_yday-1+t.hour/24+t.minute/1440)/365.25
                             for t in local], dtype=np.float32)
    profile = np.asarray([np.median(solar[(codes==0)&(month_hour==cell)])
                          for cell in range(12*24)], dtype=np.float32)
    if not np.isfinite(profile).all():
        raise ValueError("Training-only seasonal profile has empty bin")
    eligible = {name: [] for name in ("train", "tune", "evaluate")}
    for i in range(WINDOW, len(times)-len(HORIZONS)+1):
        code = int(codes[i])
        if code < 0 or codes[i+143] != code or np.any(codes[i:i+144] != code):
            continue
        if np.any(prev_index[i:i+144] < 0) or np.any(prev_index[i:i+144] >= i):
            continue
        eligible[("train", "tune", "evaluate")[code]].append(i)
    eligible = {k: np.asarray(v, dtype=np.int32) for k, v in eligible.items()}
    prefix = np.concatenate(([0.0], np.cumsum(solar, dtype=np.float64)))
    return SolarData(times, local, solar, radiation, cloud, codes, cos_zenith,
                     clear_kw, prev_index, prev_fallback, month_hour,
                     hour_float, year_float, eligible, profile, prefix, hashes)


def sampled_hourly_origins(data, part):
    origins = data.eligible[part]
    # One five-minute phase per local day, rotated over calendar dates.
    keep = [i for i in origins if data.local[i].minute//5 ==
            data.local[i].date().toordinal()%12]
    return np.asarray(keep, dtype=np.int32)


def feature_rows(data, origins):
    """Return direct horizon-conditioned rows; targets remain separate."""
    origins = np.asarray(origins, dtype=np.int32)
    o = np.repeat(origins, 144)
    h = np.tile(np.arange(144, dtype=np.int32), len(origins))
    target = o+h
    source = data.prev_index[target]
    if np.any(o < WINDOW) or np.any(source < 0) or np.any(source >= o):
        raise ValueError("Unavailable target-aligned previous-day source")
    s = data.solar
    clear = data.clear_kw
    latest_clear = clear[o-1]
    ratio = np.where(latest_clear >= .5,
                     s[o-1]/np.maximum(latest_clear, .5), 0.0)
    hm = data.month_hour[target]
    hour_angle = data.hour_float[target]*2*pi/24
    year_angle = data.year_float[target]*2*pi
    fields = (s[o-1], s[o-3], s[o-12], s[o-36], s[o-288],
              (data.prefix[o]-data.prefix[o-12])/12,
              np.repeat([s[i-12:i].max() for i in origins], 144),
              (data.prefix[o]-data.prefix[o-36])/36,
              np.repeat([s[i-36:i].max() for i in origins], 144),
              s[o-1]-s[o-12], s[source], np.clip(ratio, 0, 1.5),
              np.sin(hour_angle), np.cos(hour_angle),
              np.sin(year_angle), np.cos(year_angle),
              data.cos_zenith[target], clear[target], data.profile[hm], h*5)
    x = np.column_stack(fields).astype(np.float32)
    if x.shape[1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
        raise ValueError("Solar feature shape/values changed")
    return x


def target_matrix(data, origins):
    origins = np.asarray(origins, dtype=np.int32)
    return data.solar[origins[:, None]+np.arange(144)[None, :]]


def bound_forecast(predicted, clear_kw, capacity=10.0):
    values = np.clip(np.asarray(predicted), 0.0, capacity)
    return np.where(np.asarray(clear_kw) > 0, values, 0.0)


def baseline_predictions(data, origins):
    origins = np.asarray(origins, dtype=np.int32)
    targets = origins[:, None] + np.arange(144)[None, :]
    clear = data.clear_kw[targets]
    seasonal = data.profile[data.month_hour[targets]]
    latest = data.solar[origins-1][:, None]
    prev = data.solar[data.prev_index[targets]]
    now_clear = data.clear_kw[origins-1][:, None]
    ratio = np.clip(latest/np.maximum(now_clear, .5), 0, 1.5)
    adjusted = np.where(now_clear >= .5, ratio*clear, seasonal)
    return {"latest_persistence": bound_forecast(np.broadcast_to(latest, clear.shape), clear),
            "previous_local_day": bound_forecast(prev, clear),
            "training_profile": bound_forecast(seasonal, clear),
            "clear_adjusted_persistence": bound_forecast(adjusted, clear)}
