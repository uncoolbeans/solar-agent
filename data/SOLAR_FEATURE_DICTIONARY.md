# Solar-proxy V1 feature and label dictionary

The ordered 20-column schema was recorded in `data/models/solar_forecast_v1/design.json` before model fitting. All power values are modeled AC kW. Decision timestamp `t` is a UTC five-minute **interval start**. The completed five-minute interval starts at `t−5 min` and ends at `t`. The price and weather of the interval starting at `t` are not known to this solar model. The label for horizon `h` is the solar proxy for the exact interval starting at `t+h`, where `h` is 0, 5, …, 715 minutes.

| Feature | Unit | Construction and availability |
| --- | --- | --- |
| `solar_lag_5m_kw` | kW | Proxy at `t−5 min`, used as an optimistic stand-in for a completed home telemetry reading. |
| `solar_lag_15m_kw` | kW | Proxy at `t−15 min`, completed. |
| `solar_lag_60m_kw` | kW | Proxy at `t−60 min`, completed. |
| `solar_lag_180m_kw` | kW | Proxy at `t−180 min`, completed. |
| `solar_lag_1440m_kw` | kW | Proxy at `t−24 h`, completed. |
| `solar_trailing_60m_mean_kw` | kW | Mean of 12 completed proxy intervals `[t−60 min,t)`. |
| `solar_trailing_60m_max_kw` | kW | Maximum of the same 12 completed intervals. |
| `solar_trailing_180m_mean_kw` | kW | Mean of 36 completed intervals `[t−180 min,t)`. |
| `solar_trailing_180m_max_kw` | kW | Maximum of the same 36 completed intervals. |
| `solar_change_5m_vs_60m_kw` | kW | Proxy at `t−5 min` minus proxy at `t−60 min`. |
| `solar_target_previous_local_day_kw` | kW | Proxy at the target's Sydney wall-clock time on the previous local day; source must precede `t`. Nonexistent/ambiguous DST source falls back to target UTC minus 24 hours. |
| `latest_solar_to_clear_ratio` | dimensionless | Latest proxy divided by latest deterministic clear-sky proxy if denominator ≥0.5 kW, clipped to [0,1.5]; otherwise zero. |
| `target_hour_sin`, `target_hour_cos` | dimensionless | Sydney local target hour and minute encoded as a 24-hour cycle. Known from the calendar. |
| `target_year_sin`, `target_year_cos` | dimensionless | Sydney local target day-of-year and time as a 365.25-day cycle. Known from the calendar. |
| `target_cos_zenith` | dimensionless | Approximate solar-position cosine at the midpoint of the target's UTC hour; deterministic Sydney latitude/longitude. |
| `target_clear_proxy_kw` | kW | `10 × 0.83 × max(0, target_cos_zenith)^1.2`. A simple deterministic shape, not observed target irradiance. |
| `training_month_hour_median_kw` | kW | Median solar proxy for the target's Sydney month and hour, fitted only to January 2023–December 2024 training intervals. |
| `horizon_minutes` | min | Numeric offset `h` from decision start to target start. |

The output target is `realised_solar_proxy_kw`, constructed from **retrospective ERA5 preceding-hour shortwave radiation** by `min(10, 10 × 0.83 × irradiance_W/m² / 1000)`. It is repeated for 12 five-minute rows per UTC hour. Target-time irradiance, cloud and temperature remain outside the 20-column input. Realised cloud is used only to group retrospective errors. No actual rooftop generation is present.

The historical proxy at `t−5 min` comes from reanalysis, whose historical release time is not verified. Treating it as a completed five-minute reading is an optimistic **telemetry substitution**, not proof the ERA5 data would have been available at that decision. The live interface requires a timestamped completed history and falls back to the training-only seasonal profile on missing or stale input. The December 2025–February 2026 held-out period was not opened.
