# Initial solar-proxy forecasting benchmark

This is an **offline development comparison**. The output is a modeled AC solar proxy, not the home's metered generation. [Fixed experiment design](SOLAR_FORECAST_EXPERIMENT_SPEC.md) and [feature dictionary](SOLAR_FEATURE_DICTIONARY.md). No solar forecast was connected to MPC, and the December 2025–February 2026 held-out period was not read.

## Source audit and availability

The January 2023–November 2025 processed history contains 306,720 ordered five-minute UTC interval starts. All 35 monthly quality reports have zero missing, duplicate and invalid source intervals. The proxy spans 0.000–9.221 kW; 47.8% of rows are zero. It is `min(10 kW, 10 kW × 0.83 × ERA5 shortwave_W/m² / 1000)`, with an hourly preceding-hour irradiance mean repeated in 12 five-minute rows. Within-hour power changes in the processed proxy: 0. A 10 kW panel/inverter cap and 0.83 irradiance derate are hypothetical; tilt, shade, temperature response and inverter clipping details are absent. The weather is retrospective ERA5 reanalysis, not an archived issued forecast; the actual household telemetry is not present. The historical proxy is used as an optimistic stand-in for completed telemetry at `t−5 min`, while future weather never enters model inputs. Its real-time publication delay is unverified.

UTC orders the intervals. Sydney local month/hour and the previous local day use `Australia/Sydney` daylight-saving rules; a missing or ambiguous previous-day wall-clock source falls back to a completed UTC-minus-24-hour source (72 source intervals). Approximate deterministic solar geometry uses Sydney latitude −33.87°, longitude 151.21°E and the target UTC hour midpoint, matching the proxy's hourly mean. The deterministic night mask can disagree with hourly ERA5 averages near dawn/dusk.

## Methods and mathematical roles

Each forecast issues 144 values for exact five-minute starts `t` through `t+715 min`. Persistence repeats the completed `t−5 min` reading; previous-day persistence uses the same target local clock from a completed prior day; the month/hour profile is a median fitted only on 2023–2024. The clear-sky-adjusted baseline uses `clip(solar_last / clear_last, 0, 1.5) × clear_target`, and falls back to the training profile when the latest clear-sky denominator is under 0.5 kW. These baselines encode increasing seasonal/physical structure but no future weather.

One XGBoost model learns `solar_hat = f(completed solar lags and rolling summaries, previous-day target solar, training profile, target solar geometry/calendar, horizon minutes)`. It uses 20 ordered numerical features and direct absolute-error regression. Each tree adds a correction to the prior ensemble; MAE loss targets the conditional median more than rare high-output extremes. Its raw output is clipped to [0,10] kW and zeroed at deterministic night. Training selected one rotating five-minute phase per hour to bound memory, while all eligible five-minute origins are compared in tuning and reused evaluation. The current interval's proxy and all target-time irradiance/cloud/temperature are labels or retrospective diagnostics only.

## Matched scores

Tuning-only provisional selection: **solar_xgb_v1**, by lowest mean MAE across 144 horizons on the same eligible five-minute origins. July–November was examined in earlier project work and is reused development evaluation, not a fresh test.

### January–June tuning

Common origins: 49,838; forecast/target pairs: 7,176,672. Daylight is deterministic positive solar elevation. Cloud groups use **realised** ERA5 cloud only for retrospective scoring; ramp groups require actual five-minute change of at least ±0.5 kW. Daily energy pairs 00:00 and 12:00 local forecasts on complete 24-hour Sydney days; DST transition days are excluded.

| Method | MAE kW | RMSE kW | Bias kW | Daylight MAE | Clear MAE | Cloudy MAE | Daily energy MAE kWh | Daily bias kWh | Sunrise MAE | Sunset MAE | Ramp-up MAE | Ramp-down MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| latest_persistence | 1.1832 | 2.1653 | -0.7049 | 2.4226 | 2.9374 | 1.9765 | 4.668 | -4.445 | 0.382 | 2.511 | 2.953 | 2.448 |
| previous_local_day | 0.4192 | 0.9006 | 0.0050 | 0.8574 | 0.6307 | 1.0099 | 8.956 | 0.095 | 0.128 | 0.129 | 0.846 | 0.725 |
| training_profile | 0.4044 | 0.8312 | 0.0971 | 0.8271 | 0.6964 | 1.0550 | 8.761 | 2.419 | 0.154 | 0.147 | 0.743 | 0.675 |
| clear_adjusted_persistence | 0.3066 | 0.6785 | 0.0444 | 0.6267 | 0.5011 | 0.7794 | 3.681 | 1.379 | 0.150 | 0.095 | 0.666 | 0.499 |
| solar_xgb_v1 | 0.2879 | 0.6232 | 0.0346 | 0.5885 | 0.5011 | 0.7164 | 4.156 | 0.905 | 0.113 | 0.085 | 0.605 | 0.471 |


### July–November reused evaluation

Common origins: 43,909; forecast/target pairs: 6,322,896. Daylight is deterministic positive solar elevation. Cloud groups use **realised** ERA5 cloud only for retrospective scoring; ramp groups require actual five-minute change of at least ±0.5 kW. Daily energy pairs 00:00 and 12:00 local forecasts on complete 24-hour Sydney days; DST transition days are excluded.

| Method | MAE kW | RMSE kW | Bias kW | Daylight MAE | Clear MAE | Cloudy MAE | Daily energy MAE kWh | Daily bias kWh | Sunrise MAE | Sunset MAE | Ramp-up MAE | Ramp-down MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| latest_persistence | 1.3786 | 2.5059 | -0.8198 | 2.8135 | 3.3607 | 2.1336 | 5.703 | -5.138 | 0.467 | 2.905 | 3.411 | 2.830 |
| previous_local_day | 0.4024 | 0.8754 | -0.0135 | 0.8195 | 0.6538 | 1.0286 | 8.329 | -0.256 | 0.163 | 0.143 | 0.749 | 0.714 |
| training_profile | 0.4222 | 0.8703 | 0.0409 | 0.8600 | 0.7006 | 1.1811 | 8.832 | 1.013 | 0.214 | 0.199 | 0.780 | 0.699 |
| clear_adjusted_persistence | 0.3196 | 0.7393 | 0.0269 | 0.6504 | 0.4703 | 0.8965 | 4.529 | 1.145 | 0.207 | 0.117 | 0.699 | 0.516 |
| solar_xgb_v1 | 0.2989 | 0.6553 | 0.0215 | 0.6081 | 0.4750 | 0.8208 | 4.670 | 0.954 | 0.141 | 0.109 | 0.603 | 0.511 |


### Every forecast horizon: reused evaluation

All methods use the same 43,909 origins at every offset. Full numeric tuning and evaluation vectors, including per-horizon bias, are also saved in `models/solar_forecast_v1/results.json`.

| Offset min | latest_persistence MAE/RMSE kW | previous_local_day MAE/RMSE kW | training_profile MAE/RMSE kW | clear_adjusted_persistence MAE/RMSE kW | solar_xgb_v1 MAE/RMSE kW |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.040/0.225 | 0.402/0.875 | 0.421/0.869 | 0.017/0.101 | 0.096/0.194 |
| 5 | 0.079/0.318 | 0.402/0.875 | 0.421/0.869 | 0.027/0.131 | 0.101/0.208 |
| 10 | 0.118/0.390 | 0.402/0.875 | 0.421/0.869 | 0.037/0.155 | 0.106/0.222 |
| 15 | 0.157/0.450 | 0.402/0.875 | 0.421/0.869 | 0.047/0.175 | 0.111/0.234 |
| 20 | 0.196/0.503 | 0.402/0.875 | 0.421/0.869 | 0.057/0.194 | 0.116/0.246 |
| 25 | 0.235/0.551 | 0.402/0.875 | 0.421/0.869 | 0.067/0.211 | 0.121/0.257 |
| 30 | 0.274/0.596 | 0.402/0.875 | 0.421/0.869 | 0.076/0.226 | 0.127/0.268 |
| 35 | 0.313/0.637 | 0.402/0.875 | 0.421/0.869 | 0.086/0.241 | 0.132/0.279 |
| 40 | 0.352/0.675 | 0.402/0.875 | 0.421/0.869 | 0.096/0.255 | 0.137/0.289 |
| 45 | 0.391/0.712 | 0.402/0.875 | 0.421/0.869 | 0.106/0.268 | 0.142/0.299 |
| 50 | 0.430/0.747 | 0.402/0.875 | 0.421/0.869 | 0.116/0.280 | 0.147/0.308 |
| 55 | 0.469/0.780 | 0.402/0.875 | 0.421/0.869 | 0.126/0.292 | 0.152/0.317 |
| 60 | 0.501/0.854 | 0.402/0.875 | 0.421/0.869 | 0.132/0.308 | 0.156/0.329 |
| 65 | 0.533/0.923 | 0.402/0.875 | 0.421/0.869 | 0.137/0.323 | 0.160/0.340 |
| 70 | 0.565/0.986 | 0.402/0.875 | 0.421/0.869 | 0.142/0.337 | 0.164/0.350 |
| 75 | 0.597/1.046 | 0.402/0.875 | 0.421/0.869 | 0.148/0.351 | 0.168/0.360 |
| 80 | 0.629/1.103 | 0.402/0.875 | 0.421/0.869 | 0.153/0.364 | 0.172/0.370 |
| 85 | 0.662/1.156 | 0.402/0.875 | 0.421/0.869 | 0.159/0.377 | 0.176/0.380 |
| 90 | 0.694/1.208 | 0.402/0.875 | 0.421/0.869 | 0.164/0.389 | 0.180/0.389 |
| 95 | 0.726/1.257 | 0.402/0.875 | 0.421/0.869 | 0.170/0.401 | 0.184/0.398 |
| 100 | 0.758/1.304 | 0.402/0.875 | 0.421/0.869 | 0.175/0.413 | 0.188/0.407 |
| 105 | 0.790/1.350 | 0.402/0.876 | 0.421/0.869 | 0.181/0.424 | 0.192/0.416 |
| 110 | 0.822/1.394 | 0.402/0.876 | 0.421/0.869 | 0.186/0.435 | 0.196/0.425 |
| 115 | 0.855/1.437 | 0.402/0.876 | 0.421/0.869 | 0.191/0.446 | 0.200/0.433 |
| 120 | 0.881/1.490 | 0.402/0.876 | 0.421/0.869 | 0.196/0.460 | 0.204/0.443 |
| 125 | 0.906/1.541 | 0.402/0.876 | 0.421/0.870 | 0.201/0.473 | 0.208/0.453 |
| 130 | 0.932/1.591 | 0.402/0.876 | 0.421/0.870 | 0.206/0.486 | 0.212/0.462 |
| 135 | 0.958/1.639 | 0.402/0.876 | 0.421/0.870 | 0.211/0.499 | 0.215/0.470 |
| 140 | 0.984/1.686 | 0.402/0.876 | 0.421/0.870 | 0.216/0.511 | 0.219/0.479 |
| 145 | 1.010/1.731 | 0.402/0.876 | 0.422/0.870 | 0.221/0.523 | 0.223/0.488 |
| 150 | 1.036/1.775 | 0.402/0.876 | 0.422/0.870 | 0.226/0.535 | 0.227/0.496 |
| 155 | 1.062/1.818 | 0.402/0.876 | 0.422/0.870 | 0.231/0.546 | 0.230/0.505 |
| 160 | 1.088/1.861 | 0.402/0.876 | 0.422/0.870 | 0.236/0.557 | 0.234/0.513 |
| 165 | 1.114/1.902 | 0.403/0.876 | 0.422/0.870 | 0.241/0.568 | 0.238/0.521 |
| 170 | 1.139/1.942 | 0.403/0.876 | 0.422/0.870 | 0.246/0.579 | 0.242/0.529 |
| 175 | 1.165/1.982 | 0.403/0.876 | 0.422/0.870 | 0.251/0.590 | 0.245/0.537 |
| 180 | 1.185/2.020 | 0.403/0.876 | 0.422/0.870 | 0.255/0.600 | 0.249/0.544 |
| 185 | 1.205/2.057 | 0.403/0.876 | 0.422/0.870 | 0.259/0.610 | 0.252/0.552 |
| 190 | 1.224/2.094 | 0.403/0.876 | 0.422/0.870 | 0.264/0.620 | 0.256/0.559 |
| 195 | 1.244/2.130 | 0.403/0.876 | 0.422/0.870 | 0.268/0.629 | 0.259/0.566 |
| 200 | 1.264/2.165 | 0.403/0.876 | 0.422/0.870 | 0.272/0.639 | 0.263/0.573 |
| 205 | 1.284/2.200 | 0.403/0.876 | 0.422/0.871 | 0.276/0.648 | 0.266/0.580 |
| 210 | 1.303/2.234 | 0.403/0.876 | 0.422/0.871 | 0.281/0.657 | 0.269/0.587 |
| 215 | 1.323/2.268 | 0.403/0.876 | 0.422/0.871 | 0.285/0.667 | 0.273/0.594 |
| 220 | 1.343/2.301 | 0.403/0.876 | 0.422/0.871 | 0.289/0.676 | 0.276/0.600 |
| 225 | 1.363/2.334 | 0.403/0.876 | 0.422/0.871 | 0.294/0.684 | 0.279/0.607 |
| 230 | 1.382/2.366 | 0.403/0.876 | 0.422/0.871 | 0.298/0.693 | 0.283/0.613 |
| 235 | 1.402/2.398 | 0.403/0.876 | 0.422/0.871 | 0.302/0.702 | 0.286/0.620 |
| 240 | 1.416/2.424 | 0.403/0.876 | 0.422/0.871 | 0.305/0.709 | 0.289/0.626 |
| 245 | 1.429/2.449 | 0.403/0.876 | 0.422/0.871 | 0.309/0.716 | 0.291/0.632 |
| 250 | 1.443/2.474 | 0.403/0.876 | 0.422/0.871 | 0.312/0.723 | 0.294/0.637 |
| 255 | 1.456/2.499 | 0.403/0.876 | 0.422/0.871 | 0.315/0.730 | 0.296/0.643 |
| 260 | 1.470/2.523 | 0.403/0.876 | 0.422/0.871 | 0.318/0.736 | 0.299/0.649 |
| 265 | 1.483/2.548 | 0.403/0.876 | 0.422/0.871 | 0.322/0.743 | 0.302/0.654 |
| 270 | 1.497/2.572 | 0.403/0.876 | 0.422/0.871 | 0.325/0.750 | 0.304/0.659 |
| 275 | 1.510/2.595 | 0.403/0.876 | 0.423/0.871 | 0.328/0.756 | 0.307/0.665 |
| 280 | 1.524/2.619 | 0.403/0.876 | 0.423/0.871 | 0.331/0.763 | 0.309/0.669 |
| 285 | 1.537/2.642 | 0.403/0.876 | 0.423/0.871 | 0.335/0.769 | 0.311/0.674 |
| 290 | 1.551/2.666 | 0.403/0.876 | 0.423/0.871 | 0.338/0.776 | 0.313/0.679 |
| 295 | 1.564/2.689 | 0.403/0.876 | 0.423/0.871 | 0.341/0.782 | 0.316/0.684 |
| 300 | 1.573/2.703 | 0.403/0.876 | 0.423/0.871 | 0.344/0.786 | 0.318/0.688 |
| 305 | 1.581/2.718 | 0.403/0.876 | 0.423/0.871 | 0.346/0.791 | 0.320/0.691 |
| 310 | 1.589/2.732 | 0.403/0.876 | 0.423/0.871 | 0.348/0.795 | 0.321/0.694 |
| 315 | 1.598/2.746 | 0.403/0.876 | 0.423/0.871 | 0.351/0.799 | 0.323/0.697 |
| 320 | 1.606/2.761 | 0.403/0.876 | 0.423/0.871 | 0.353/0.803 | 0.325/0.700 |
| 325 | 1.615/2.775 | 0.403/0.876 | 0.423/0.871 | 0.355/0.807 | 0.326/0.703 |
| 330 | 1.623/2.789 | 0.403/0.876 | 0.423/0.871 | 0.358/0.811 | 0.328/0.706 |
| 335 | 1.631/2.803 | 0.403/0.876 | 0.423/0.871 | 0.360/0.815 | 0.330/0.709 |
| 340 | 1.640/2.817 | 0.403/0.876 | 0.423/0.871 | 0.363/0.819 | 0.332/0.713 |
| 345 | 1.648/2.831 | 0.403/0.876 | 0.423/0.871 | 0.365/0.823 | 0.333/0.716 |
| 350 | 1.656/2.845 | 0.403/0.876 | 0.423/0.871 | 0.367/0.827 | 0.335/0.719 |
| 355 | 1.665/2.858 | 0.403/0.876 | 0.423/0.871 | 0.370/0.831 | 0.337/0.722 |
| 360 | 1.668/2.865 | 0.403/0.876 | 0.423/0.871 | 0.371/0.833 | 0.338/0.724 |
| 365 | 1.672/2.872 | 0.403/0.876 | 0.423/0.871 | 0.373/0.836 | 0.339/0.726 |
| 370 | 1.676/2.878 | 0.403/0.876 | 0.423/0.871 | 0.374/0.838 | 0.340/0.728 |
| 375 | 1.679/2.885 | 0.403/0.876 | 0.423/0.871 | 0.375/0.840 | 0.341/0.730 |
| 380 | 1.683/2.891 | 0.403/0.876 | 0.423/0.871 | 0.377/0.842 | 0.342/0.732 |
| 385 | 1.687/2.898 | 0.403/0.876 | 0.423/0.871 | 0.378/0.844 | 0.343/0.734 |
| 390 | 1.690/2.904 | 0.403/0.876 | 0.423/0.871 | 0.380/0.846 | 0.344/0.736 |
| 395 | 1.694/2.911 | 0.403/0.876 | 0.423/0.871 | 0.381/0.848 | 0.345/0.738 |
| 400 | 1.697/2.917 | 0.403/0.876 | 0.423/0.871 | 0.383/0.850 | 0.346/0.740 |
| 405 | 1.701/2.924 | 0.403/0.876 | 0.423/0.871 | 0.384/0.852 | 0.347/0.742 |
| 410 | 1.705/2.930 | 0.403/0.876 | 0.423/0.871 | 0.386/0.854 | 0.348/0.743 |
| 415 | 1.708/2.937 | 0.403/0.876 | 0.423/0.871 | 0.387/0.856 | 0.349/0.745 |
| 420 | 1.710/2.939 | 0.403/0.876 | 0.423/0.871 | 0.388/0.857 | 0.350/0.746 |
| 425 | 1.711/2.940 | 0.403/0.876 | 0.423/0.871 | 0.389/0.857 | 0.351/0.747 |
| 430 | 1.712/2.942 | 0.403/0.876 | 0.423/0.871 | 0.390/0.858 | 0.352/0.748 |
| 435 | 1.714/2.944 | 0.403/0.876 | 0.423/0.871 | 0.391/0.858 | 0.352/0.749 |
| 440 | 1.715/2.945 | 0.403/0.876 | 0.423/0.871 | 0.392/0.859 | 0.353/0.750 |
| 445 | 1.716/2.947 | 0.403/0.876 | 0.423/0.871 | 0.393/0.859 | 0.354/0.751 |
| 450 | 1.718/2.948 | 0.403/0.876 | 0.423/0.871 | 0.394/0.860 | 0.355/0.751 |
| 455 | 1.719/2.950 | 0.403/0.876 | 0.423/0.871 | 0.395/0.860 | 0.355/0.752 |
| 460 | 1.720/2.952 | 0.403/0.876 | 0.423/0.871 | 0.396/0.861 | 0.356/0.753 |
| 465 | 1.722/2.953 | 0.403/0.876 | 0.423/0.871 | 0.397/0.861 | 0.357/0.754 |
| 470 | 1.723/2.955 | 0.403/0.876 | 0.423/0.871 | 0.398/0.862 | 0.358/0.755 |
| 475 | 1.724/2.957 | 0.403/0.876 | 0.423/0.871 | 0.399/0.862 | 0.359/0.756 |
| 480 | 1.723/2.956 | 0.403/0.876 | 0.423/0.871 | 0.400/0.863 | 0.359/0.756 |
| 485 | 1.722/2.954 | 0.403/0.876 | 0.423/0.871 | 0.401/0.863 | 0.359/0.757 |
| 490 | 1.720/2.953 | 0.403/0.876 | 0.423/0.871 | 0.401/0.863 | 0.360/0.757 |
| 495 | 1.719/2.952 | 0.403/0.876 | 0.423/0.871 | 0.402/0.863 | 0.360/0.758 |
| 500 | 1.718/2.950 | 0.403/0.876 | 0.423/0.871 | 0.403/0.863 | 0.361/0.758 |
| 505 | 1.716/2.949 | 0.403/0.876 | 0.423/0.871 | 0.403/0.863 | 0.362/0.759 |
| 510 | 1.715/2.948 | 0.403/0.876 | 0.423/0.871 | 0.404/0.863 | 0.362/0.759 |
| 515 | 1.714/2.947 | 0.403/0.876 | 0.423/0.871 | 0.405/0.863 | 0.363/0.760 |
| 520 | 1.712/2.945 | 0.403/0.876 | 0.423/0.871 | 0.406/0.863 | 0.363/0.760 |
| 525 | 1.711/2.944 | 0.403/0.876 | 0.423/0.871 | 0.406/0.863 | 0.364/0.761 |
| 530 | 1.710/2.943 | 0.403/0.876 | 0.423/0.871 | 0.407/0.863 | 0.364/0.761 |
| 535 | 1.708/2.942 | 0.403/0.876 | 0.423/0.871 | 0.408/0.864 | 0.365/0.762 |
| 540 | 1.707/2.940 | 0.403/0.876 | 0.423/0.871 | 0.408/0.864 | 0.365/0.761 |
| 545 | 1.706/2.938 | 0.403/0.876 | 0.423/0.871 | 0.409/0.864 | 0.365/0.762 |
| 550 | 1.705/2.937 | 0.402/0.876 | 0.423/0.871 | 0.409/0.864 | 0.365/0.762 |
| 555 | 1.704/2.935 | 0.402/0.876 | 0.423/0.871 | 0.410/0.864 | 0.365/0.762 |
| 560 | 1.703/2.933 | 0.402/0.876 | 0.423/0.871 | 0.410/0.864 | 0.366/0.762 |
| 565 | 1.703/2.932 | 0.402/0.876 | 0.423/0.871 | 0.410/0.864 | 0.366/0.762 |
| 570 | 1.702/2.930 | 0.402/0.875 | 0.423/0.871 | 0.411/0.864 | 0.366/0.762 |
| 575 | 1.701/2.929 | 0.402/0.875 | 0.423/0.871 | 0.411/0.865 | 0.366/0.763 |
| 580 | 1.700/2.927 | 0.402/0.875 | 0.423/0.871 | 0.412/0.865 | 0.367/0.763 |
| 585 | 1.699/2.925 | 0.402/0.875 | 0.422/0.871 | 0.412/0.865 | 0.367/0.763 |
| 590 | 1.698/2.924 | 0.402/0.875 | 0.422/0.871 | 0.413/0.865 | 0.367/0.763 |
| 595 | 1.697/2.922 | 0.402/0.875 | 0.422/0.871 | 0.413/0.865 | 0.367/0.763 |
| 600 | 1.695/2.921 | 0.402/0.875 | 0.422/0.870 | 0.414/0.865 | 0.367/0.763 |
| 605 | 1.694/2.920 | 0.402/0.875 | 0.422/0.870 | 0.414/0.865 | 0.367/0.763 |
| 610 | 1.692/2.919 | 0.402/0.875 | 0.422/0.870 | 0.414/0.866 | 0.368/0.763 |
| 615 | 1.691/2.918 | 0.402/0.875 | 0.422/0.870 | 0.414/0.866 | 0.368/0.763 |
| 620 | 1.690/2.917 | 0.402/0.875 | 0.422/0.870 | 0.415/0.866 | 0.368/0.763 |
| 625 | 1.688/2.916 | 0.402/0.875 | 0.422/0.870 | 0.415/0.866 | 0.368/0.763 |
| 630 | 1.687/2.915 | 0.402/0.875 | 0.422/0.870 | 0.415/0.866 | 0.368/0.763 |
| 635 | 1.685/2.914 | 0.402/0.875 | 0.422/0.870 | 0.415/0.866 | 0.368/0.763 |
| 640 | 1.684/2.913 | 0.402/0.875 | 0.422/0.870 | 0.416/0.866 | 0.368/0.764 |
| 645 | 1.682/2.912 | 0.402/0.874 | 0.422/0.869 | 0.416/0.866 | 0.368/0.764 |
| 650 | 1.681/2.911 | 0.402/0.874 | 0.422/0.869 | 0.416/0.867 | 0.368/0.764 |
| 655 | 1.679/2.910 | 0.401/0.874 | 0.422/0.869 | 0.417/0.867 | 0.369/0.764 |
| 660 | 1.679/2.910 | 0.401/0.874 | 0.422/0.869 | 0.417/0.867 | 0.368/0.764 |
| 665 | 1.678/2.910 | 0.401/0.874 | 0.421/0.869 | 0.417/0.867 | 0.368/0.763 |
| 670 | 1.677/2.909 | 0.401/0.874 | 0.421/0.869 | 0.417/0.867 | 0.368/0.763 |
| 675 | 1.677/2.909 | 0.401/0.874 | 0.421/0.869 | 0.417/0.867 | 0.368/0.763 |
| 680 | 1.676/2.909 | 0.401/0.874 | 0.421/0.868 | 0.417/0.867 | 0.368/0.763 |
| 685 | 1.675/2.908 | 0.401/0.874 | 0.421/0.868 | 0.418/0.867 | 0.368/0.763 |
| 690 | 1.674/2.908 | 0.401/0.874 | 0.421/0.868 | 0.418/0.867 | 0.368/0.763 |
| 695 | 1.674/2.908 | 0.401/0.874 | 0.421/0.868 | 0.418/0.867 | 0.368/0.763 |
| 700 | 1.673/2.907 | 0.401/0.874 | 0.421/0.868 | 0.418/0.867 | 0.368/0.763 |
| 705 | 1.672/2.907 | 0.401/0.873 | 0.421/0.868 | 0.418/0.867 | 0.368/0.763 |
| 710 | 1.672/2.907 | 0.401/0.873 | 0.421/0.867 | 0.418/0.867 | 0.368/0.763 |
| 715 | 1.671/2.906 | 0.401/0.873 | 0.421/0.867 | 0.419/0.867 | 0.368/0.763 |


### Night, ramps and computational cost

| Method | Actual positive at geometric night | Forecast positive at night | Up-ramp labels | Up direction hit | Down-ramp labels | Down direction hit |
| --- | --- | --- | --- | --- | --- | --- |
| latest_persistence | 148608 | 0 | 96312 | 1.1% | 89844 | 0.0% |
| previous_local_day | 148608 | 0 | 96312 | 95.0% | 89844 | 95.2% |
| training_profile | 148608 | 0 | 96312 | 96.2% | 89844 | 98.5% |
| clear_adjusted_persistence | 148608 | 0 | 96312 | 96.5% | 89844 | 98.4% |
| solar_xgb_v1 | 148608 | 0 | 96312 | 96.6% | 89844 | 98.0% |


XGBoost fit: 35.8 s; selected iteration 249; saved model 1,014,194 bytes. Prepared-input inference on 43,909 144-point decisions: 2.74 s total, 0.06 ms/decision; feature construction 1.90 s and four baseline constructions together 0.19 s. These are offline batch timings, not end-to-end live latency. The best tree reached the 250-tree budget, so the curve does not establish a fully converged fit.

## Figures and interpretation

[Learning curve](../plots/forecasting/solar_v1/learning_curve.png), [MAE by horizon](../plots/forecasting/solar_v1/horizon_mae.png), [RMSE by horizon](../plots/forecasting/solar_v1/horizon_rmse.png), [displayed prediction/residual distributions](../plots/forecasting/solar_v1/displayed_distributions.png), and [July](../plots/forecasting/solar_v1/day_2025-07-04.png), [September](../plots/forecasting/solar_v1/day_2025-09-20.png), [November](../plots/forecasting/solar_v1/day_2025-11-26.png) 07:00 Sydney trajectories. The distribution plot contains only these three displayed trajectories, not the full evaluation distribution.

**Measured comparison.** XGBoost improves tuning MAE from 0.307 kW for clear-sky-adjusted persistence to 0.288 kW; the ordering persists on reused evaluation at 0.320 versus 0.299 kW. Reused daylight MAE is 0.650 versus 0.608 kW, and cloudy-target MAE is 0.897 versus 0.821 kW. The clear-condition MAEs are nearly tied (0.470 baseline versus 0.475 XGBoost). The simpler clear-sky baseline has a slightly better 152-day daily-energy MAE, 4.53 versus 4.67 kWh. Thus lower five-minute MAE does not imply better whole-day energy prediction. Raw latest-reading persistence is weak at longer horizons because a night or morning reading does not describe midday generation.

**What the plots reveal.** The September trajectory is an easy, fairly clear day: several methods follow the deterministic daily shape. On 26 November the realised proxy drops and recovers within the afternoon while the 07:00 forecasts remain smoother; the model had no future cloud forecast. This is a qualitative example, not a causal ablation. The apparent high ramp-direction hit rates largely reflect predictable hour-boundary steps in an hourly repeated proxy; they do not demonstrate five-minute cloud-ramp skill. The all-origin scores contain many overlapping trajectories, so millions of forecast/target pairs are strongly dependent observations.

The target remains an **hourly repeated proxy**. A 144-point forecast has five-minute timestamps but no independent sub-hourly information in its label. A strong score here cannot validate fast cloud ramps or rooftop generation. Historical ERA5 revision/publication timing, simplified clear-sky geometry, local-day DST fallbacks and the synthetic 10 kW panel assumption limit transfer. The provisional model is a forecasting comparison only; financial value and household telemetry performance have not been established.
