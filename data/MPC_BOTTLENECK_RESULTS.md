# Offline MPC bottleneck diagnosis and sensitivity

**Development diagnostic only.** The July–November windows have been examined before. The December 2025–February 2026 held-out period was untouched. All-oracle inputs exist only in the offline runner and are unavailable to an ordinary agent. The battery, tariff, degradation, state discretisation, action choices and evaluator terminal value ($0.20/kWh) were fixed. At a diagnostic episode edge, an oracle field has no observed future; price continues on the same frozen ML forecast and solar/load continue on persistence. This limits the oracle contrast near the edge.

## Design and accounting

[Fixed experiment specification](MPC_BOTTLENECK_SPEC.md). A 12-hour forecast has 144 five-minute values. Shorter MPC horizons use exact 12/36/72-value prefixes without changing model forecasts. Each MPC replans every five minutes and executes only the first action. Internal terminal value changes the planner's preference for stored energy; the evaluator always adds `0.95 × 0.20 × (final energy − initial energy)` once per episode. Cash flow equals export receipts minus grid import expense; net subtracts modeled battery wear; adjusted adds the terminal energy correction. Three-day sums are independent daily resets, while each 48-hour window has one uninterrupted SOC path.

For a reconstructed decision, the MPC's internal score is the sum of predicted five-minute net rewards plus `0.95 × internal_value × predicted ending kWh`. The report subtracts the constant starting-energy term to compare its 12-hour projection with the next 12 hours of receding execution. Those paths can differ because the controller replans every interval. In a simple one-step interval where discharge offsets grid imports, the approximate score gain per AC kWh is `buy price − $0.05 wear − internal terminal value`. Thus a $0.20 value can rationally make the controller hold while buying below $0.25/kWh, even above reserve. Future opportunities and export constraints can alter this.

## Observed scenario

### Forecast-input ablation, three-day sums

| Input/setting | Cash AUD | Net AUD | Adjusted AUD | Δ net vs ML | Δ adj vs ML | Δ net vs threshold | Δ adj vs threshold | Δ net vs self | Δ adj vs self | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ml_all_persistence | 27.273 | 25.962 | 30.643 | 0.000 | 0.000 | -4.440 | -2.466 | 30.086 | 32.061 | 23.872 | 50.431 | 1.310 | 81.186 |
| oracle_price | 29.720 | 28.280 | 32.741 | 2.318 | 2.098 | -2.123 | -0.368 | 32.404 | 34.158 | 26.801 | 53.944 | 1.440 | 85.437 |
| oracle_solar | 29.442 | 27.676 | 32.325 | 1.714 | 1.682 | -2.727 | -0.784 | 31.800 | 33.743 | 20.371 | 48.290 | 1.766 | 100.215 |
| oracle_load | 27.101 | 25.748 | 30.325 | -0.214 | -0.319 | -4.655 | -2.785 | 29.872 | 31.742 | 23.434 | 49.964 | 1.353 | 82.405 |
| oracle_solar_load | 29.914 | 28.136 | 32.652 | 2.174 | 2.008 | -2.267 | -0.457 | 32.260 | 34.069 | 18.085 | 46.519 | 1.778 | 99.996 |
| oracle_all | 33.160 | 31.020 | 35.254 | 5.058 | 4.611 | 0.617 | 2.145 | 35.144 | 36.672 | 18.223 | 47.520 | 2.140 | 113.681 |


| Day | Input | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Δ adj vs ML | Δ adj vs threshold | Final SOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-07-04 | ml_all_persistence | -0.371 | -1.138 | -0.526 | 2.456 | 1.925 | 0.000 | -0.014 | 60.7% |
| 2025-07-04 | oracle_price | -0.140 | -0.954 | -0.462 | 2.853 | 2.882 | 0.064 | 0.051 | 58.6% |
| 2025-07-04 | oracle_solar | -0.313 | -1.106 | -0.523 | 2.635 | 2.205 | 0.003 | -0.011 | 60.2% |
| 2025-07-04 | oracle_load | -0.100 | -0.886 | -0.321 | 1.329 | 1.019 | 0.205 | 0.191 | 59.9% |
| 2025-07-04 | oracle_solar_load | 0.006 | -0.808 | -0.306 | 1.346 | 1.320 | 0.220 | 0.206 | 58.8% |
| 2025-07-04 | oracle_all | 0.305 | -0.540 | -0.176 | 1.264 | 1.932 | 0.350 | 0.337 | 56.4% |
| 2025-09-20 | ml_all_persistence | -3.219 | -3.306 | -0.801 | 11.661 | 25.511 | 0.000 | -0.816 | 93.9% |
| 2025-09-20 | oracle_price | -3.022 | -3.135 | -0.636 | 10.921 | 24.245 | 0.166 | -0.650 | 93.9% |
| 2025-09-20 | oracle_solar | -2.322 | -2.827 | -0.328 | 9.905 | 24.635 | 0.473 | -0.343 | 93.8% |
| 2025-09-20 | oracle_load | -3.216 | -3.303 | -0.802 | 11.664 | 25.205 | -0.001 | -0.817 | 93.9% |
| 2025-09-20 | oracle_solar_load | -2.293 | -2.778 | -0.283 | 9.539 | 24.069 | 0.519 | -0.297 | 93.8% |
| 2025-09-20 | oracle_all | -2.152 | -2.663 | -0.159 | 9.406 | 23.801 | 0.643 | -0.173 | 93.9% |
| 2025-11-26 | ml_all_persistence | 30.863 | 30.406 | 31.971 | 9.755 | 22.995 | 0.000 | -1.636 | 77.5% |
| 2025-11-26 | oracle_price | 32.881 | 32.369 | 33.838 | 13.028 | 26.817 | 1.868 | 0.231 | 75.8% |
| 2025-11-26 | oracle_solar | 32.077 | 31.609 | 33.177 | 7.831 | 21.450 | 1.206 | -0.430 | 77.5% |
| 2025-11-26 | oracle_load | 30.416 | 29.936 | 31.448 | 10.440 | 23.739 | -0.523 | -2.159 | 76.5% |
| 2025-11-26 | oracle_solar_load | 32.201 | 31.721 | 33.240 | 7.200 | 21.130 | 1.270 | -0.366 | 76.6% |
| 2025-11-26 | oracle_all | 35.006 | 34.223 | 35.588 | 7.553 | 21.787 | 3.618 | 1.982 | 74.0% |


| Day | All-oracle 12h adjusted AUD | Whole-episode MILP adjusted AUD | Remaining gap AUD |
| --- | --- | --- | --- |
| 2025-07-04 | -0.176 | -0.176 | 0.000 |
| 2025-09-20 | -0.159 | 0.414 | 0.573 |
| 2025-11-26 | 35.588 | 36.458 | 0.870 |

The previously certified whole-episode MILP has continuous actions and full future knowledge; this gap combines forecast-edge, finite-horizon, terminal and action-resolution differences.

Threshold/self adjusted totals: 33.109 / -1.417 AUD. The solar/load interaction (`both − solar − load + base`) in adjusted AUD by day is 2025-07-04: 0.012, 2025-09-20: 0.047, 2025-11-26: 0.586. The price versus joint solar/load interaction (`all − price − solar_load + base`) is 2025-07-04: 0.066, 2025-09-20: -0.041, 2025-11-26: 0.480.

The interaction is zero only if solar and load oracle effects add exactly. A nonzero value describes this finite sample; it does not isolate a universal forecasting effect.

### Internal terminal value, three-day sums

| Input/setting | Cash AUD | Net AUD | Adjusted AUD | Δ net vs ML | Δ adj vs ML | Δ net vs threshold | Δ adj vs threshold | Δ net vs self | Δ adj vs self | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $0.00 | 34.001 | 31.179 | 30.312 | 5.217 | -0.331 | 0.776 | -2.797 | 35.303 | 31.729 | 9.538 | 64.970 | 2.823 | 114.201 |
| $0.05 | 33.417 | 31.102 | 32.091 | 5.140 | 1.448 | 0.700 | -1.018 | 35.226 | 33.509 | 6.931 | 53.284 | 2.315 | 103.063 |
| $0.10 | 32.777 | 30.577 | 32.229 | 4.615 | 1.586 | 0.174 | -0.880 | 34.701 | 33.647 | 6.379 | 49.114 | 2.200 | 101.911 |
| $0.15 | 31.796 | 29.724 | 32.240 | 3.762 | 1.597 | -0.678 | -0.869 | 33.849 | 33.658 | 8.268 | 46.262 | 2.071 | 101.273 |
| $0.20 | 27.273 | 25.962 | 30.643 | 0.000 | 0.000 | -4.440 | -2.466 | 30.086 | 32.061 | 23.872 | 50.431 | 1.310 | 81.186 |


### Planning horizon, three-day sums

| Input/setting | Cash AUD | Net AUD | Adjusted AUD | Δ net vs ML | Δ adj vs ML | Δ net vs threshold | Δ adj vs threshold | Δ net vs self | Δ adj vs self | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1h | 25.750 | 24.319 | 28.625 | -1.643 | -2.018 | -6.083 | -4.484 | 28.444 | 30.043 | 33.309 | 59.086 | 1.431 | 84.189 |
| 3h | 26.552 | 25.136 | 29.502 | -0.826 | -1.141 | -5.267 | -3.607 | 29.260 | 30.920 | 28.465 | 55.776 | 1.416 | 83.886 |
| 6h | 26.774 | 25.350 | 29.717 | -0.612 | -0.927 | -5.052 | -3.392 | 29.474 | 31.134 | 27.327 | 55.005 | 1.424 | 84.229 |
| 12h | 27.273 | 25.962 | 30.643 | 0.000 | 0.000 | -4.440 | -2.466 | 30.086 | 32.061 | 23.872 | 50.431 | 1.310 | 81.186 |


Mean decision runtime by horizon (ms, three-day mean): 1h 1.0, 3h 7.1, 6h 20.7, 12h 73.0. Three-day summed simulation runtimes (s): 1h 0.8, 3h 6.1, 6h 17.9, 12h 63.1.

### Terminal value by day: SOC and physical/economic effects

| Day | Setting | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Wear AUD | Throughput kWh | Final SOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-07-04 | 0.00 | 0.849 | -0.151 | -1.833 | 4.444 | 16.119 | 1.000 | 32.841 | 20.5% |
| 2025-07-04 | 0.05 | 0.899 | -0.064 | -1.353 | 2.196 | 11.771 | 0.964 | 33.486 | 27.4% |
| 2025-07-04 | 0.10 | 0.590 | -0.296 | -0.954 | 1.375 | 7.626 | 0.886 | 33.704 | 38.4% |
| 2025-07-04 | 0.15 | 0.274 | -0.595 | -0.593 | 1.457 | 4.088 | 0.869 | 36.642 | 50.0% |
| 2025-07-04 | 0.20 | -0.371 | -1.138 | -0.526 | 2.456 | 1.925 | 0.767 | 35.713 | 60.7% |
| 2025-09-20 | 0.00 | -0.088 | -1.088 | -1.198 | 0.761 | 27.995 | 1.000 | 41.540 | 48.1% |
| 2025-09-20 | 0.05 | -0.655 | -1.272 | -0.004 | 0.981 | 21.224 | 0.617 | 33.048 | 72.3% |
| 2025-09-20 | 0.10 | -0.664 | -1.282 | -0.013 | 0.996 | 21.139 | 0.617 | 33.048 | 72.3% |
| 2025-09-20 | 0.15 | -0.901 | -1.454 | -0.186 | 2.099 | 22.093 | 0.554 | 30.370 | 72.3% |
| 2025-09-20 | 0.20 | -3.219 | -3.306 | -0.801 | 11.661 | 25.511 | 0.086 | 17.516 | 93.9% |
| 2025-11-26 | 0.00 | 33.240 | 32.417 | 33.344 | 4.334 | 20.856 | 0.823 | 39.819 | 66.3% |
| 2025-11-26 | 0.05 | 33.172 | 32.438 | 33.449 | 3.754 | 20.289 | 0.734 | 36.529 | 67.7% |
| 2025-11-26 | 0.10 | 32.851 | 32.154 | 33.197 | 4.008 | 20.349 | 0.697 | 35.159 | 68.3% |
| 2025-11-26 | 0.15 | 32.422 | 31.773 | 33.020 | 4.712 | 20.081 | 0.649 | 34.260 | 71.9% |
| 2025-11-26 | 0.20 | 30.863 | 30.406 | 31.971 | 9.755 | 22.995 | 0.457 | 27.956 | 77.5% |


### Planning horizon by day: SOC and physical/economic effects

| Day | Setting | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Wear AUD | Throughput kWh | Final SOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-07-04 | 1 | -0.256 | -1.069 | -0.574 | 2.818 | 2.835 | 0.813 | 37.020 | 58.7% |
| 2025-07-04 | 3 | -0.319 | -1.117 | -0.562 | 2.818 | 2.533 | 0.798 | 36.717 | 59.7% |
| 2025-07-04 | 6 | -0.319 | -1.117 | -0.562 | 2.818 | 2.533 | 0.798 | 36.717 | 59.7% |
| 2025-07-04 | 12 | -0.371 | -1.138 | -0.526 | 2.456 | 1.925 | 0.767 | 35.713 | 60.7% |
| 2025-09-20 | 1 | -4.707 | -4.794 | -2.289 | 19.328 | 30.866 | 0.086 | 17.516 | 93.9% |
| 2025-09-20 | 3 | -3.843 | -3.929 | -1.424 | 14.485 | 27.859 | 0.086 | 17.516 | 93.9% |
| 2025-09-20 | 6 | -3.691 | -3.785 | -1.280 | 13.684 | 27.281 | 0.094 | 17.859 | 93.9% |
| 2025-09-20 | 12 | -3.219 | -3.306 | -0.801 | 11.661 | 25.511 | 0.086 | 17.516 | 93.9% |
| 2025-11-26 | 1 | 30.714 | 30.182 | 31.489 | 11.163 | 25.385 | 0.532 | 29.653 | 72.9% |
| 2025-11-26 | 3 | 30.714 | 30.182 | 31.489 | 11.163 | 25.385 | 0.532 | 29.653 | 72.9% |
| 2025-11-26 | 6 | 30.784 | 30.253 | 31.559 | 10.825 | 25.192 | 0.532 | 29.653 | 72.9% |
| 2025-11-26 | 12 | 30.863 | 30.406 | 31.971 | 9.755 | 22.995 | 0.457 | 27.956 | 77.5% |


## Capped scenario

The $1.10/kWh cap is applied to settlement and historic price features before inference; it does not remove every high-price opportunity. The capped run is an illustrative stress test, not a retailer quote.

### Forecast-input ablation, three-day sums

| Input/setting | Cash AUD | Net AUD | Adjusted AUD | Δ net vs ML | Δ adj vs ML | Δ net vs threshold | Δ adj vs threshold | Δ net vs self | Δ adj vs self | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ml_all_persistence | -3.858 | -5.231 | -0.764 | 0.000 | 0.000 | -3.634 | -1.873 | -1.006 | 0.754 | 23.834 | 51.624 | 1.374 | 82.662 |
| oracle_price | -1.225 | -2.706 | 1.530 | 2.525 | 2.294 | -1.108 | 0.421 | 1.519 | 3.048 | 26.457 | 54.762 | 1.481 | 85.913 |
| oracle_solar | -1.722 | -3.597 | 0.836 | 1.634 | 1.600 | -1.999 | -0.274 | 0.628 | 2.354 | 20.470 | 49.623 | 1.875 | 103.623 |
| oracle_load | -3.917 | -5.304 | -0.863 | -0.073 | -0.099 | -3.707 | -1.972 | -1.079 | 0.655 | 23.434 | 50.754 | 1.387 | 83.083 |
| oracle_solar_load | -1.756 | -3.605 | 0.768 | 1.626 | 1.532 | -2.008 | -0.341 | 0.620 | 2.286 | 18.085 | 47.333 | 1.849 | 102.181 |
| oracle_all | 1.215 | -0.936 | 3.254 | 4.295 | 4.018 | 0.662 | 2.145 | 3.289 | 4.773 | 18.223 | 47.741 | 2.151 | 113.901 |


| Day | Input | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Δ adj vs ML | Δ adj vs threshold | Final SOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-07-04 | ml_all_persistence | -0.371 | -1.138 | -0.526 | 2.456 | 1.925 | 0.000 | -0.014 | 60.7% |
| 2025-07-04 | oracle_price | -0.140 | -0.954 | -0.462 | 2.853 | 2.882 | 0.064 | 0.051 | 58.6% |
| 2025-07-04 | oracle_solar | -0.313 | -1.106 | -0.523 | 2.635 | 2.205 | 0.003 | -0.011 | 60.2% |
| 2025-07-04 | oracle_load | -0.100 | -0.886 | -0.321 | 1.329 | 1.019 | 0.205 | 0.191 | 59.9% |
| 2025-07-04 | oracle_solar_load | 0.006 | -0.808 | -0.306 | 1.346 | 1.320 | 0.220 | 0.206 | 58.8% |
| 2025-07-04 | oracle_all | 0.305 | -0.540 | -0.176 | 1.264 | 1.932 | 0.350 | 0.337 | 56.4% |
| 2025-09-20 | ml_all_persistence | -3.219 | -3.306 | -0.801 | 11.661 | 25.511 | 0.000 | -0.816 | 93.9% |
| 2025-09-20 | oracle_price | -3.022 | -3.135 | -0.636 | 10.921 | 24.245 | 0.166 | -0.650 | 93.9% |
| 2025-09-20 | oracle_solar | -2.322 | -2.827 | -0.328 | 9.905 | 24.635 | 0.473 | -0.343 | 93.8% |
| 2025-09-20 | oracle_load | -3.216 | -3.303 | -0.802 | 11.664 | 25.205 | -0.001 | -0.817 | 93.9% |
| 2025-09-20 | oracle_solar_load | -2.293 | -2.778 | -0.283 | 9.539 | 24.069 | 0.519 | -0.297 | 93.8% |
| 2025-09-20 | oracle_all | -2.152 | -2.663 | -0.159 | 9.406 | 23.801 | 0.643 | -0.173 | 93.9% |
| 2025-11-26 | ml_all_persistence | -0.267 | -0.788 | 0.563 | 9.717 | 24.187 | 0.000 | -1.044 | 73.7% |
| 2025-11-26 | oracle_price | 1.937 | 1.383 | 2.627 | 12.683 | 27.635 | 2.064 | 1.020 | 71.8% |
| 2025-11-26 | oracle_solar | 0.914 | 0.336 | 1.687 | 7.929 | 22.783 | 1.124 | 0.080 | 73.7% |
| 2025-11-26 | oracle_load | -0.602 | -1.115 | 0.261 | 10.440 | 24.530 | -0.303 | -1.346 | 74.1% |
| 2025-11-26 | oracle_solar_load | 0.531 | -0.020 | 1.356 | 7.200 | 21.944 | 0.793 | -0.250 | 74.1% |
| 2025-11-26 | oracle_all | 3.061 | 2.267 | 3.589 | 7.553 | 22.008 | 3.025 | 1.982 | 73.2% |


| Day | All-oracle 12h adjusted AUD | Whole-episode MILP adjusted AUD | Remaining gap AUD |
| --- | --- | --- | --- |
| 2025-07-04 | -0.176 | -0.176 | 0.000 |
| 2025-09-20 | -0.159 | 0.414 | 0.573 |
| 2025-11-26 | 3.589 | 4.459 | 0.870 |

The previously certified whole-episode MILP has continuous actions and full future knowledge; this gap combines forecast-edge, finite-horizon, terminal and action-resolution differences.

Threshold/self adjusted totals: 1.109 / -1.519 AUD. The solar/load interaction (`both − solar − load + base`) in adjusted AUD by day is 2025-07-04: 0.012, 2025-09-20: 0.047, 2025-11-26: -0.028. The price versus joint solar/load interaction (`all − price − solar_load + base`) is 2025-07-04: 0.066, 2025-09-20: -0.041, 2025-11-26: 0.168.

The interaction is zero only if solar and load oracle effects add exactly. A nonzero value describes this finite sample; it does not isolate a universal forecasting effect.

### Internal terminal value, three-day sums

| Input/setting | Cash AUD | Net AUD | Adjusted AUD | Δ net vs ML | Δ adj vs ML | Δ net vs threshold | Δ adj vs threshold | Δ net vs self | Δ adj vs self | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $0.00 | 3.211 | 0.237 | -1.232 | 5.469 | -0.468 | 1.835 | -2.342 | 4.463 | 0.286 | 9.244 | 67.692 | 2.973 | 117.210 |
| $0.05 | 2.416 | -0.087 | 0.300 | 5.145 | 1.064 | 1.511 | -0.809 | 4.139 | 1.819 | 7.034 | 56.104 | 2.502 | 107.646 |
| $0.10 | 1.572 | -0.691 | 0.784 | 4.540 | 1.548 | 0.907 | -0.325 | 3.534 | 2.302 | 6.835 | 50.294 | 2.263 | 103.593 |
| $0.15 | 0.661 | -1.453 | 0.894 | 3.778 | 1.658 | 0.145 | -0.215 | 2.772 | 2.413 | 8.727 | 47.382 | 2.114 | 102.116 |
| $0.20 | -3.858 | -5.231 | -0.764 | 0.000 | 0.000 | -3.634 | -1.873 | -1.006 | 0.754 | 23.834 | 51.624 | 1.374 | 82.662 |


### Planning horizon, three-day sums

| Input/setting | Cash AUD | Net AUD | Adjusted AUD | Δ net vs ML | Δ adj vs ML | Δ net vs threshold | Δ adj vs threshold | Δ net vs self | Δ adj vs self | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1h | -5.474 | -6.905 | -2.599 | -1.673 | -1.835 | -5.307 | -3.708 | -2.679 | -1.080 | 33.309 | 59.086 | 1.431 | 84.189 |
| 3h | -4.652 | -6.068 | -1.701 | -0.836 | -0.937 | -4.470 | -2.810 | -1.843 | -0.183 | 28.465 | 55.845 | 1.416 | 83.886 |
| 6h | -4.208 | -5.632 | -1.265 | -0.400 | -0.501 | -4.034 | -2.374 | -1.407 | 0.253 | 27.305 | 55.309 | 1.424 | 84.229 |
| 12h | -3.858 | -5.231 | -0.764 | 0.000 | 0.000 | -3.634 | -1.873 | -1.006 | 0.754 | 23.834 | 51.624 | 1.374 | 82.662 |


Mean decision runtime by horizon (ms, three-day mean): 1h 1.0, 3h 7.1, 6h 20.5, 12h 93.2. Three-day summed simulation runtimes (s): 1h 0.8, 3h 6.1, 6h 17.8, 12h 80.5.

### Terminal value by day: SOC and physical/economic effects

| Day | Setting | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Wear AUD | Throughput kWh | Final SOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-07-04 | 0.00 | 0.849 | -0.151 | -1.833 | 4.444 | 16.119 | 1.000 | 32.841 | 20.5% |
| 2025-07-04 | 0.05 | 0.899 | -0.064 | -1.353 | 2.196 | 11.771 | 0.964 | 33.486 | 27.4% |
| 2025-07-04 | 0.10 | 0.590 | -0.296 | -0.954 | 1.375 | 7.626 | 0.886 | 33.704 | 38.4% |
| 2025-07-04 | 0.15 | 0.274 | -0.595 | -0.593 | 1.457 | 4.088 | 0.869 | 36.642 | 50.0% |
| 2025-07-04 | 0.20 | -0.371 | -1.138 | -0.526 | 2.456 | 1.925 | 0.767 | 35.713 | 60.7% |
| 2025-09-20 | 0.00 | -0.088 | -1.088 | -1.198 | 0.761 | 27.995 | 1.000 | 41.540 | 48.1% |
| 2025-09-20 | 0.05 | -0.655 | -1.272 | -0.004 | 0.981 | 21.224 | 0.617 | 33.048 | 72.3% |
| 2025-09-20 | 0.10 | -0.664 | -1.282 | -0.013 | 0.996 | 21.139 | 0.617 | 33.048 | 72.3% |
| 2025-09-20 | 0.15 | -0.901 | -1.454 | -0.186 | 2.099 | 22.093 | 0.554 | 30.370 | 72.3% |
| 2025-09-20 | 0.20 | -3.219 | -3.306 | -0.801 | 11.661 | 25.511 | 0.086 | 17.516 | 93.9% |
| 2025-11-26 | 0.00 | 2.449 | 1.476 | 1.799 | 4.039 | 23.578 | 0.973 | 42.828 | 55.7% |
| 2025-11-26 | 0.05 | 2.171 | 1.250 | 1.657 | 3.856 | 23.109 | 0.922 | 41.112 | 57.2% |
| 2025-11-26 | 0.10 | 1.646 | 0.886 | 1.751 | 4.463 | 21.529 | 0.760 | 36.840 | 65.2% |
| 2025-11-26 | 0.15 | 1.287 | 0.596 | 1.674 | 5.171 | 21.201 | 0.691 | 35.103 | 68.9% |
| 2025-11-26 | 0.20 | -0.267 | -0.788 | 0.563 | 9.717 | 24.187 | 0.521 | 29.432 | 73.7% |


### Planning horizon by day: SOC and physical/economic effects

| Day | Setting | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Wear AUD | Throughput kWh | Final SOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-07-04 | 1 | -0.256 | -1.069 | -0.574 | 2.818 | 2.835 | 0.813 | 37.020 | 58.7% |
| 2025-07-04 | 3 | -0.319 | -1.117 | -0.562 | 2.818 | 2.533 | 0.798 | 36.717 | 59.7% |
| 2025-07-04 | 6 | -0.319 | -1.117 | -0.562 | 2.818 | 2.533 | 0.798 | 36.717 | 59.7% |
| 2025-07-04 | 12 | -0.371 | -1.138 | -0.526 | 2.456 | 1.925 | 0.767 | 35.713 | 60.7% |
| 2025-09-20 | 1 | -4.707 | -4.794 | -2.289 | 19.328 | 30.866 | 0.086 | 17.516 | 93.9% |
| 2025-09-20 | 3 | -3.843 | -3.929 | -1.424 | 14.485 | 27.859 | 0.086 | 17.516 | 93.9% |
| 2025-09-20 | 6 | -3.691 | -3.785 | -1.280 | 13.684 | 27.281 | 0.094 | 17.859 | 93.9% |
| 2025-09-20 | 12 | -3.219 | -3.306 | -0.801 | 11.661 | 25.511 | 0.086 | 17.516 | 93.9% |
| 2025-11-26 | 1 | -0.510 | -1.042 | 0.265 | 11.163 | 25.385 | 0.532 | 29.653 | 72.9% |
| 2025-11-26 | 3 | -0.490 | -1.022 | 0.285 | 11.163 | 25.454 | 0.532 | 29.653 | 72.9% |
| 2025-11-26 | 6 | -0.198 | -0.729 | 0.577 | 10.803 | 25.496 | 0.532 | 29.653 | 72.9% |
| 2025-11-26 | 12 | -0.267 | -0.788 | 0.563 | 9.717 | 24.187 | 0.521 | 29.432 | 73.7% |


## Decision-level diagnosis

Forecast errors below use only decision origins whose full 12-hour target fits within the same day (145 origins per day). Solar/load are latest-completed-value persistence. Price spread is max minus min across each 144-point trajectory. The same-state export counterfactual compares holding with an immediate full-power discharge under actual prices and constraints. Its positive immediate gain is not proof that discharging was optimal over a 12-hour plan.

| Scenario:day | Price MAE | Pred spread | Real spread | Solar MAE kW | Load MAE kW | Hold imports kWh | Physically displaceable kWh | Immediate export opportunities |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| observed:2025-07-04 | 0.0346 | 0.214 | 0.303 | 2.03 | 0.37 | 0.00 | 0.00 | 1 |
| observed:2025-09-20 | 0.0138 | 0.106 | 0.103 | 3.53 | 0.38 | 10.44 | 10.44 | 114 |
| observed:2025-11-26 | 0.6715 | 0.269 | 21.212 | 3.55 | 0.97 | 5.91 | 5.91 | 55 |
| capped:2025-07-04 | 0.0346 | 0.214 | 0.303 | 2.03 | 0.37 | 0.00 | 0.00 | 1 |
| capped:2025-09-20 | 0.0138 | 0.106 | 0.103 | 3.53 | 0.38 | 10.44 | 10.44 | 114 |
| capped:2025-11-26 | 0.1333 | 0.121 | 2.012 | 3.55 | 0.97 | 5.91 | 5.91 | 56 |


### observed:2025-07-04

Executed intervals: charging 95, holding 1, discharging 192; imports by action: charging 1.52 kWh, holding 0.00 kWh, discharging 0.94 kWh. Additional grid draw from charging was 1.49 kWh; imports at reserve 0.00 kWh; imports with a clipped discharge request 0.00 kWh.

SOC minimum/maximum/final: 28.0%/92.5%/60.7%; solar curtailment 0.00 kWh.

Peak action hours (Sydney local; five-minute interval counts): charging 09:00 12, 10:00 12, 11:00 12; holding 08:00 1; discharging 00:00 12, 01:00 12, 02:00 12.

At 2025-07-04T08:05:00+10:00, the battery held at 28.0% SOC. A same-state full discharge could have added 0.393 kWh of export and 0.040 AUD immediate net. This ignores the opportunity cost of energy later in the planning window.

At 2025-07-04T17:00:00+10:00, the selected -5.00 kW action had predicted immediate net 0.078 AUD versus realised 0.048 AUD. Its price forecast was 0.281 versus realised 0.217 AUD/kWh; forecast solar/load were 0.41/1.04 kW versus realised 0.00/1.02 kW. This is the first-step planning reward, not a 12-hour open-loop outcome.

At 2025-07-04T00:00:00+10:00, the 12-hour plan predicted net -0.460 AUD and internally adjusted -1.255 AUD. The next 12 hours of realised **receding** execution earned net -0.462 AUD and similarly adjusted -0.014 AUD. The difference mixes forecast errors with five-minute replanning; it is not a controlled open-loop forecast-error estimate.

### observed:2025-09-20

Executed intervals: charging 52, holding 218, discharging 18; imports by action: charging 1.10 kWh, holding 10.44 kWh, discharging 0.12 kWh. Additional grid draw from charging was 0.99 kWh; imports at reserve 0.00 kWh; imports with a clipped discharge request 0.00 kWh.

SOC minimum/maximum/final: 50.0%/100.0%/93.9%; solar curtailment 1.99 kWh.

Peak action hours (Sydney local; five-minute interval counts): charging 12:00 12, 13:00 12, 07:00 11; holding 00:00 12, 03:00 12, 04:00 12; discharging 17:00 5, 18:00 5, 22:00 4.

At 2025-09-20T18:45:00+10:00, the battery held at 96.5% SOC and imported 0.156 kWh; a feasible full-power discharge would have displaced 0.156 kWh. At actual prices its immediate net plus $0.20/kWh stored-energy score would change by -0.047 AUD. A negative value explains a hold in a one-step calculation, while a positive value still does not rule out future planning opportunities.

Holding the *same* observed SOC and frozen price/solar/load forecast at 2025-09-20T18:45:00+10:00, the controller executes 0.00 kW with $0.20 internal value versus -1.76 kW with $0.05. This isolates a terminal-value effect on the immediate action at that decision; whole-episode trajectories also change subsequent SOC.

At 2025-09-20T18:45:00+10:00, the battery held at 96.5% SOC. A same-state full discharge could have added 0.261 kWh of export and 0.036 AUD immediate net. This ignores the opportunity cost of energy later in the planning window.

At 2025-09-20T01:45:00+10:00, the selected 5.00 kW action had predicted immediate net -0.072 AUD versus realised -0.089 AUD. Its price forecast was -0.010 versus realised 0.021 AUD/kWh; forecast solar/load were 0.00/0.36 kW versus realised 0.00/0.58 kW. This is the first-step planning reward, not a 12-hour open-loop outcome.

At 2025-09-20T00:00:00+10:00, the 12-hour plan predicted net -4.077 AUD and internally adjusted -1.227 AUD. The next 12 hours of realised **receding** execution earned net -1.494 AUD and similarly adjusted -0.793 AUD. The difference mixes forecast errors with five-minute replanning; it is not a controlled open-loop forecast-error estimate.

### observed:2025-11-26

Executed intervals: charging 59, holding 140, discharging 89; imports by action: charging 3.51 kWh, holding 5.91 kWh, discharging 0.34 kWh. Additional grid draw from charging was 3.15 kWh; imports at reserve 0.00 kWh; imports with a clipped discharge request 0.00 kWh.

SOC minimum/maximum/final: 44.4%/99.3%/77.5%; solar curtailment 1.08 kWh.

Peak action hours (Sydney local; five-minute interval counts): charging 07:00 12, 08:00 11, 09:00 11; holding 03:00 12, 04:00 12, 05:00 12; discharging 00:00 12, 01:00 12, 21:00 12.

At 2025-11-26T19:05:00+11:00, the battery held at 98.8% SOC and imported 0.267 kWh; a feasible full-power discharge would have displaced 0.267 kWh. At actual prices its immediate net plus $0.20/kWh stored-energy score would change by -0.218 AUD. A negative value explains a hold in a one-step calculation, while a positive value still does not rule out future planning opportunities.

Holding the *same* observed SOC and frozen price/solar/load forecast at 2025-11-26T19:00:00+11:00, the controller executes 0.00 kW with $0.20 internal value versus -1.79 kW with $0.05. This isolates a terminal-value effect on the immediate action at that decision; whole-episode trajectories also change subsequent SOC.

At 2025-11-26T12:00:00+11:00, the battery held at 97.5% SOC. A same-state full discharge could have added 0.040 kWh of export and 0.818 AUD immediate net. This ignores the opportunity cost of energy later in the planning window.

At 2025-11-26T11:55:00+11:00, the selected -0.00 kW action had predicted immediate net 0.171 AUD versus realised 8.454 AUD. Its price forecast was 0.421 versus realised 20.300 AUD/kWh; forecast solar/load were 7.54/1.83 kW versus realised 7.54/1.97 kW. This is the first-step planning reward, not a 12-hour open-loop outcome.

At 2025-11-26T00:00:00+11:00, the 12-hour plan predicted net -0.859 AUD and internally adjusted -2.164 AUD. The next 12 hours of realised **receding** execution earned net 7.572 AUD and similarly adjusted 10.281 AUD. The difference mixes forecast errors with five-minute replanning; it is not a controlled open-loop forecast-error estimate.

At 2025-11-26T11:55:00+11:00, the 12-hour plan predicted net 8.992 AUD and internally adjusted 9.132 AUD. The next 12 hours of realised **receding** execution earned net 31.300 AUD and similarly adjusted 30.156 AUD. The difference mixes forecast errors with five-minute replanning; it is not a controlled open-loop forecast-error estimate.

The four original >$1.10/kWh intervals show both information and physical limits. Extra export means the additional output available from a same-state full discharge, after the 5 kW export cap:

| Local start | Actual spot | Predicted +0 spot | Pred solar kW | Actual solar kW | Pred load kW | Actual load kW | Action kW | Export kW | Extra export kW | SOC before |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-11-26T11:55:00+11:00 | 20.30 | 0.42 | 7.54 | 7.54 | 1.83 | 1.97 | -0.00 | 5.00 | 0.00 | 97.5% |
| 2025-11-26T12:00:00+11:00 | 20.30 | 20.30 | 7.54 | 6.52 | 1.97 | 2.00 | 0.00 | 4.52 | 0.48 | 97.5% |
| 2025-11-26T12:05:00+11:00 | 20.30 | 20.30 | 6.52 | 6.52 | 2.00 | 2.03 | -0.51 | 5.00 | 0.00 | 97.5% |
| 2025-11-26T12:10:00+11:00 | 20.30 | 20.30 | 6.52 | 6.52 | 2.03 | 2.03 | -0.51 | 5.00 | 0.00 | 97.4% |


## Contiguous 48-hour development windows

The five windows and selection rule were fixed before their controller results. Three January–June windows select terminal-only and horizon-only alternatives independently. Two already-reused July–November windows report frozen settings without reselection. The original January 13–19 development week is excluded. Every 48-hour episode starts at 50% SOC once, with no midnight reset.

### Terminal-only, 12h tuning

| Setting | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | -9.769 | -12.424 | -16.022 | 47.845 | 63.343 | 2.655 | 92.018 |
| 0.05 | -7.025 | -10.138 | -11.889 | 39.764 | 47.089 | 3.113 | 121.533 |
| 0.1 | -6.615 | -9.827 | -9.339 | 39.585 | 34.456 | 3.212 | 138.139 |
| 0.15 | -6.982 | -10.097 | -9.089 | 41.043 | 33.240 | 3.115 | 136.922 |
| 0.2 | -11.559 | -14.041 | -12.985 | 60.847 | 54.321 | 2.481 | 110.466 |


### Horizon-only, $0.20 tuning

| Setting | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Wear AUD | Throughput kWh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | -12.869 | -15.316 | -14.260 | 68.296 | 61.281 | 2.447 | 109.013 |
| 3 | -12.627 | -15.104 | -14.049 | 67.279 | 60.341 | 2.477 | 110.286 |
| 6 | -12.252 | -14.729 | -13.673 | 65.001 | 58.688 | 2.477 | 110.286 |
| 12 | -11.559 | -14.041 | -12.985 | 60.847 | 54.321 | 2.481 | 110.466 |


Frozen tuning choice: terminal-only 0.15 AUD/kWh and horizon-only 12 hours. These are separate configurations; no combined setting was tested.

### Reused July–November evaluation

| Window | Policy | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Wear AUD | Throughput kWh | Final SOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-08-08 | decision_self | -1.063 | -2.478 | -3.948 | 5.117 | 3.014 | 1.415 | 51.530 | 24.2% |
| 2025-08-08 | decision_threshold | -1.063 | -2.478 | -3.948 | 5.117 | 3.014 | 1.415 | 51.530 | 24.2% |
| 2025-08-08 | original_12h_020 | -1.800 | -3.049 | -3.857 | 7.983 | 2.567 | 1.250 | 48.217 | 35.8% |
| 2025-08-08 | selected_horizon_only | -1.800 | -3.049 | -3.857 | 7.983 | 2.567 | 1.250 | 48.217 | 35.8% |
| 2025-08-08 | selected_terminal_only | -1.233 | -2.616 | -3.992 | 5.725 | 3.169 | 1.383 | 50.676 | 25.9% |
| 2025-10-11 | decision_self | -1.146 | -2.447 | -1.212 | 2.208 | 39.526 | 1.301 | 61.678 | 71.7% |
| 2025-10-11 | decision_threshold | -1.146 | -2.447 | -1.212 | 2.208 | 39.526 | 1.301 | 61.678 | 71.7% |
| 2025-10-11 | original_12h_020 | -3.824 | -4.606 | -3.141 | 12.737 | 49.459 | 0.783 | 41.110 | 75.7% |
| 2025-10-11 | selected_horizon_only | -3.824 | -4.606 | -3.141 | 12.737 | 49.459 | 0.783 | 41.110 | 75.7% |
| 2025-10-11 | selected_terminal_only | -1.192 | -2.477 | -1.242 | 2.751 | 41.154 | 1.285 | 61.019 | 71.7% |


## Findings and next research priority

**Measured forecast and controller effects.** On the three independently reset observed days, the fixed hybrid MPC earned 30.643 AUD adjusted versus threshold 33.109. All-oracle input lifted MPC to 35.254; under the cap the corresponding figures were -0.764, 1.109, and 3.254 AUD. These sums are dominated by the 26 November price event and must not be treated as an average earning rate.

On 20 September the hybrid imported 10.44 kWh while holding above reserve. At the same 18:45 battery state and forecast, lowering internal value from $0.20 to $0.05 changes the chosen action from hold to discharge. The full-day $0.05 setting raises adjusted reward from -0.801 to -0.004 AUD. Perfect solar alone also improves this day; perfect price alone helps less. The mean forecast/realised price spreads here are close, so generalized spread underestimation does not explain this day by itself. The same-state switch demonstrates a terminal effect at one decision, while the whole-day effect also includes changed future SOC and replanning.

On 26 November, the +0 price forecast misses the first $20.30/kWh interval, but existing solar already fills the 5 kW export limit then. At 12:00 the price forecast has caught up, while persisted solar is about 1 kW too high; the controller holds despite about 0.48 kW feasible extra export. The same-state immediate net opportunity is about $0.82. This links one missed sale to solar persistence plus the export constraint; it does not prove that every missed sale has the same cause. The November predicted 12-hour price spread averages 0.269 versus realised 21.212 AUD/kWh, so the extreme event is not represented in most earlier trajectories.

**Robustness.** The prespecified tuning selection is $0.15 internal and 12 hours. Its three-window adjusted total improves from -12.985 to -9.089 AUD. On the two reused July–November windows, the selected terminal-only setting earns -5.234 versus -6.998 for the original MPC and -5.161 for threshold. It improves the negative-price window but worsens the ordinary window. The result does not justify calling $0.15 a final controller setting. Twelve hours also wins the tuning horizon comparison; shorter horizons reduce runtime but do not improve adjusted reward here.

**Recommendation.** Prioritise MPC objective and terminal-energy valuation work before another price-model architecture. The large behavioral changes from terminal value, held imports and the mixed development-window outcomes warrant a separately reviewed, economically grounded controller milestone. Solar generation forecasting is the next predictive-data priority: its oracle ablation helps the negative-price day and the concrete 12:00 export-headroom miss. A household-demand forecast helps July but is mixed across regimes. Better spike price forecasts could help some events, yet ordinary-market value should not depend on them. Confirm the actual retailer tariff, battery wear and export terms before interpreting these simulated AUD as household savings. No reactive override is introduced here.

**Limits.** Five selected 48-hour windows and three earlier days are development diagnostics, not an independent test. July–November has been reused; no December 2025–February 2026 data was read. Solar is a weather-based proxy, household demand is modeled, prices are historical and may be revised or published late, and the spot-linked retail tariff and battery wear are illustrative. Oracle benefits are upper diagnostic contrasts within episode coverage. Their interactions, forecast errors, finite horizon, candidate actions and 0.25 kWh state bins cannot be uniquely separated from these runs. The 12-hour baseline timing was reused from the earlier run, so wall-time comparisons across horizons include different machine loads. The oracle episode-edge padding error was corrected before the final ablation report; affected cases were rerun.

## Figures and reproducibility

[Observed SOC, actions and cumulative net](../plots/mpc_bottleneck_v1/traces_observed.png); [capped traces](../plots/mpc_bottleneck_v1/traces_capped.png); [observed input ablation](../plots/mpc_bottleneck_v1/ablation_observed.png); [capped input ablation](../plots/mpc_bottleneck_v1/ablation_capped.png); [observed sensitivity](../plots/mpc_bottleneck_v1/sensitivity_observed.png); [capped sensitivity](../plots/mpc_bottleneck_v1/sensitivity_capped.png); [reused development windows](../plots/mpc_bottleneck_v1/reused_development_windows.png). Decision-input figures for the three original days are also in that plot directory.

Run `.venv\Scripts\python.exe -m solaralpha.mpc_bottleneck --stage all` then `.venv\Scripts\python.exe -m solaralpha.mpc_bottleneck_report`. The checkpoint records original-result, saved-prediction, episode, response, selection and configuration SHA-256 fingerprints and resumes verified runs. `data/derived/mpc_bottleneck_v1/results.json` contains all per-policy metrics and five-minute traces; `diagnostics.json` records the retrospective error and counterfactual calculations. Model outputs were loaded from frozen archives or re-inferred with the same frozen model for capped feature histories. No price model was retrained.
