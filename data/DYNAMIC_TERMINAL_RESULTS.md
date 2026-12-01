# Economically grounded MPC terminal valuation: development results

This is an **offline development diagnostic**, not an independently validated controller. The frozen 144-point hybrid price forecasts, main-horizon solar/load persistence, battery physics, candidate actions, 0.25 kWh forward bins, tariff and wear are unchanged. December 2025–February 2026 held-out data and hardware were not accessed. [Prespecified methods and windows](DYNAMIC_TERMINAL_SPEC.md).

## Mathematics and information boundary

One five-minute reward is `sell × exports − buy × imports − $0.05 × discharged AC kWh`. MPC maximises the sum of **predicted** rewards for 144 intervals plus `T(E_144)`. This terminal term approximates continuation opportunities after the plan; it is not a second copy of interval profit. For a fixed linear value, `T(E)=0.95 × λ × E`. The dynamic heuristic sets λ to the nonnegative median of forecast sell prices in the existing plan's final hour minus wear. That hour is still inside the main horizon. It assumes constant marginal sale value and ignores household import avoidance.

The continuation method forecasts a further six hours from *completed* same-UTC-interval observations one day earlier. It solves backward `J_k(E)=max_a [r_k(E,a)+J_(k+1)(E_next)]` with simulator economics and a fixed $0.15/kWh far-end boundary. `V(E)=J_0(E)−J_0(E_min)` becomes the main MPC's state-dependent terminal function. This is Bellman's principle: a best plan from the terminal state supplies the value of that state. The marginal economic value of stored energy is the change in V for an additional deliverable AC kWh, estimated by adjacent 0.25 kWh bins. A same-information linear secant removes the shape of V; a direct 18-hour plan tests approximate equivalence at representative decisions. Neither seasonal observations nor the far-end boundary are future truth. The evaluator always uses realised net reward plus `0.95 × $0.20 × (final kWh − initial kWh)` once per episode.

## Original three days: observed prices

Three-day sums have separate 50% SOC resets and are dominated by the November price event:

| Policy | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | Δ adjusted vs threshold | Δ adjusted vs self |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | 27.273 | 25.962 | 30.643 | 23.872 | 50.431 | 3.071 | 1.310 | 81.186 | 16.349 | 16.349 | -2.466 | 32.061 |
| fixed_015 | 31.796 | 29.724 | 32.240 | 8.268 | 46.262 | 1.989 | 2.071 | 101.273 | 4.653 | 4.653 | -0.869 | 33.658 |
| dynamic_linear | 34.057 | 31.300 | 31.182 | 5.897 | 57.510 | 1.481 | 2.757 | 115.592 | 2.541 | 2.541 | -1.928 | 32.599 |
| continuation | 31.142 | 28.967 | 30.622 | 12.982 | 54.861 | 2.653 | 2.175 | 100.872 | 7.068 | 7.068 | -2.488 | 32.039 |
| tail_secant | 31.578 | 29.129 | 29.978 | 11.435 | 57.142 | 2.692 | 2.449 | 107.975 | 5.489 | 5.489 | -3.131 | 31.396 |
| decision_threshold | 32.492 | 30.402 | 33.109 | 3.871 | 40.814 | 1.944 | 2.089 | 103.075 | 0.068 | 0.068 | 0.000 | 34.527 |
| decision_self | -2.066 | -4.124 | -1.417 | 3.911 | 40.495 | 2.372 | 2.058 | 101.764 | 0.068 | 0.068 | -34.527 | 0.000 |


### 2025-07-04

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -0.371 | -1.138 | -0.526 | -0.098 | -0.014 | -0.098 | -0.014 | 2.456 | 1.925 | 0.000 | 0.767 | 35.713 | 0.000 | 0.000 | 28.0%/92.5%/60.7% | 73.5 | 21.2 |
| fixed_015 | 0.274 | -0.595 | -0.593 | 0.446 | -0.081 | 0.446 | -0.081 | 1.457 | 4.088 | 0.000 | 0.869 | 36.642 | 0.030 | 0.030 | 28.0%/89.0%/50.0% | 67.8 | 19.5 |
| dynamic_linear | 0.957 | -0.034 | -0.993 | 1.006 | -0.481 | 1.006 | -0.481 | 1.366 | 9.052 | 0.000 | 0.992 | 36.495 | 0.030 | 0.030 | 25.4%/78.2%/33.2% | 73.7 | 21.2 |
| continuation | -0.431 | -1.167 | -0.670 | -0.127 | -0.158 | -0.127 | -0.158 | 2.955 | 3.126 | 0.000 | 0.736 | 33.793 | 1.617 | 1.617 | 33.4%/93.8%/58.7% | 95.9 | 27.6 |
| tail_secant | 0.227 | -0.662 | -0.628 | 0.378 | -0.116 | 0.378 | -0.116 | 2.423 | 4.833 | 0.000 | 0.888 | 37.642 | 0.529 | 0.529 | 29.9%/92.8%/50.6% | 69.1 | 19.9 |
| decision_threshold | -0.292 | -1.040 | -0.512 | 0.000 | 0.000 | 0.000 | 0.000 | 1.638 | 1.611 | 0.000 | 0.749 | 34.482 | 0.000 | 0.000 | 28.0%/89.8%/59.3% | 0.0 | 0.0 |
| decision_self | -0.292 | -1.040 | -0.512 | 0.000 | 0.000 | 0.000 | 0.000 | 1.638 | 1.611 | 0.000 | 0.749 | 34.482 | 0.000 | 0.000 | 28.0%/89.8%/59.3% | 0.0 | 0.0 |


Terminal marginal values are reported per deliverable AC kWh. For continuation, the diagnostic marginal is evaluated at the current SOC; the planner looks up the full V(E) at each candidate horizon-end state.

| Valuation | Minimum | Median | Maximum | Zero decisions | Negative decisions |
| --- | --- | --- | --- | --- | --- |
| dynamic_linear | 0.000 | 0.060 | 0.233 | 7.3% | 0.0% |
| continuation | 0.043 | 0.150 | 0.321 | 0.0% | 0.0% |
| tail_secant | 0.075 | 0.178 | 0.258 | 0.0% | 0.0% |


### 2025-09-20

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -3.219 | -3.306 | -0.801 | -2.052 | -0.816 | -2.052 | -0.816 | 11.661 | 25.511 | 1.992 | 0.086 | 17.516 | 10.439 | 10.439 | 50.0%/100.0%/93.9% | 54.0 | 15.6 |
| fixed_015 | -0.901 | -1.454 | -0.186 | -0.201 | -0.201 | -0.201 | -0.201 | 2.099 | 22.093 | 1.688 | 0.554 | 30.370 | 1.322 | 1.322 | 38.9%/100.0%/72.3% | 1400.8 | 403.5 |
| dynamic_linear | -0.097 | -1.097 | -1.212 | 0.157 | -1.227 | 0.157 | -1.227 | 0.793 | 27.951 | 1.221 | 1.000 | 41.519 | 0.059 | 0.059 | 31.8%/99.9%/48.0% | 60.9 | 17.5 |
| continuation | -0.714 | -1.499 | -1.288 | -0.245 | -1.302 | -0.245 | -1.302 | 2.767 | 27.907 | 1.898 | 0.785 | 34.279 | 2.009 | 2.009 | 41.2%/100.0%/53.7% | 79.6 | 22.9 |
| tail_secant | -0.458 | -1.356 | -1.512 | -0.103 | -1.527 | -0.103 | -1.527 | 2.160 | 29.208 | 1.781 | 0.898 | 37.015 | 1.598 | 1.598 | 39.7%/100.0%/47.3% | 58.1 | 16.7 |
| decision_threshold | -0.636 | -1.254 | 0.015 | 0.000 | 0.000 | 0.000 | 0.000 | 1.003 | 20.959 | 1.589 | 0.617 | 33.048 | 0.059 | 0.059 | 34.4%/100.0%/72.3% | 0.0 | 0.0 |
| decision_self | -0.636 | -1.254 | 0.015 | 0.000 | 0.000 | 0.000 | 0.000 | 1.003 | 20.959 | 1.589 | 0.617 | 33.048 | 0.059 | 0.059 | 34.4%/100.0%/72.3% | 0.0 | 0.0 |


Terminal marginal values are reported per deliverable AC kWh. For continuation, the diagnostic marginal is evaluated at the current SOC; the planner looks up the full V(E) at each candidate horizon-end state.

| Valuation | Minimum | Median | Maximum | Zero decisions | Negative decisions |
| --- | --- | --- | --- | --- | --- |
| dynamic_linear | 0.000 | 0.000 | 0.032 | 76.0% | 0.0% |
| continuation | -0.028 | 0.150 | 0.173 | 0.0% | 36.5% |
| tail_secant | -0.024 | 0.147 | 0.165 | 0.0% | 19.1% |


### 2025-11-26

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | 30.863 | 30.406 | 31.971 | -2.291 | -1.636 | 32.236 | 32.890 | 9.755 | 22.995 | 1.079 | 0.457 | 27.956 | 5.910 | 5.910 | 44.4%/99.3%/77.5% | 91.4 | 26.3 |
| fixed_015 | 32.422 | 31.773 | 33.020 | -0.923 | -0.587 | 33.604 | 33.939 | 4.712 | 20.081 | 0.302 | 0.649 | 34.260 | 3.301 | 3.301 | 36.0%/100.0%/71.9% | 49.7 | 14.3 |
| dynamic_linear | 33.197 | 32.431 | 33.387 | -0.265 | -0.220 | 34.261 | 34.307 | 3.739 | 20.506 | 0.260 | 0.766 | 37.578 | 2.453 | 2.453 | 31.5%/100.0%/66.8% | 59.4 | 17.1 |
| continuation | 32.287 | 31.633 | 32.579 | -1.063 | -1.028 | 33.463 | 33.499 | 7.260 | 23.828 | 0.756 | 0.654 | 32.800 | 3.441 | 3.441 | 42.2%/100.0%/66.6% | 77.3 | 22.3 |
| tail_secant | 31.809 | 31.147 | 32.119 | -1.549 | -1.488 | 32.977 | 33.039 | 6.851 | 23.100 | 0.911 | 0.663 | 33.318 | 3.362 | 3.362 | 39.8%/100.0%/67.1% | 53.9 | 15.5 |
| decision_threshold | 33.420 | 32.696 | 33.607 | 0.000 | 0.000 | 34.527 | 34.527 | 1.230 | 18.244 | 0.355 | 0.723 | 35.545 | 0.010 | 0.010 | 35.4%/100.0%/66.0% | 0.0 | 0.0 |
| decision_self | -1.138 | -1.830 | -0.920 | -34.527 | -34.527 | 0.000 | 0.000 | 1.271 | 17.925 | 0.783 | 0.692 | 34.234 | 0.010 | 0.010 | 35.4%/100.0%/66.0% | 0.0 | 0.0 |


Terminal marginal values are reported per deliverable AC kWh. For continuation, the diagnostic marginal is evaluated at the current SOC; the planner looks up the full V(E) at each candidate horizon-end state.

| Valuation | Minimum | Median | Maximum | Zero decisions | Negative decisions |
| --- | --- | --- | --- | --- | --- |
| dynamic_linear | 0.000 | 0.048 | 0.115 | 10.4% | 0.0% |
| continuation | -0.023 | 0.150 | 0.253 | 0.0% | 33.3% |
| tail_secant | -0.020 | 0.150 | 0.286 | 0.0% | 9.7% |


Ordinary and negative-price days without original >$1.10/kWh spikes (July 4 plus September 20), adjusted AUD:

| Policy | Two-day adjusted AUD | Δ vs threshold AUD |
| --- | --- | --- |
| fixed_020 | -1.327 | -0.830 |
| fixed_015 | -0.779 | -0.282 |
| dynamic_linear | -2.205 | -1.707 |
| continuation | -1.958 | -1.460 |
| tail_secant | -2.141 | -1.643 |
| decision_threshold | -0.498 | 0.000 |
| decision_self | -0.498 | 0.000 |


## Original three days: capped prices

The $1.10/kWh counterfactual also caps earlier price features and previous-day tail prices; it still permits high-price opportunities.

Three-day sums have separate 50% SOC resets and are dominated by the November price event:

| Policy | Cash AUD | Net AUD | Adjusted AUD | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | Δ adjusted vs threshold | Δ adjusted vs self |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -3.858 | -5.231 | -0.764 | 23.834 | 51.624 | 2.891 | 1.374 | 82.662 | 16.349 | 16.349 | -1.873 | 0.754 |
| fixed_015 | 0.661 | -1.453 | 0.894 | 8.727 | 47.382 | 2.171 | 2.114 | 102.116 | 4.653 | 4.653 | -0.215 | 2.413 |
| dynamic_linear | 3.140 | 0.190 | -0.560 | 5.982 | 60.466 | 1.697 | 2.950 | 120.210 | 1.968 | 1.968 | -1.669 | 0.958 |
| continuation | 0.210 | -2.047 | -0.777 | 11.631 | 55.735 | 2.381 | 2.257 | 102.194 | 7.250 | 7.250 | -1.886 | 0.741 |
| tail_secant | 1.188 | -1.457 | -1.371 | 10.972 | 60.692 | 2.484 | 2.645 | 112.004 | 5.012 | 5.012 | -2.480 | 0.147 |
| decision_threshold | 0.492 | -1.598 | 1.109 | 3.871 | 40.814 | 1.944 | 2.089 | 103.075 | 0.068 | 0.068 | 0.000 | 2.628 |
| decision_self | -2.167 | -4.225 | -1.519 | 3.911 | 40.495 | 2.372 | 2.058 | 101.764 | 0.068 | 0.068 | -2.628 | 0.000 |


### 2025-07-04

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -0.371 | -1.138 | -0.526 | -0.098 | -0.014 | -0.098 | -0.014 | 2.456 | 1.925 | 0.000 | 0.767 | 35.713 | 0.000 | 0.000 | 28.0%/92.5%/60.7% | 115.7 | 33.3 |
| fixed_015 | 0.274 | -0.595 | -0.593 | 0.446 | -0.081 | 0.446 | -0.081 | 1.457 | 4.088 | 0.000 | 0.869 | 36.642 | 0.030 | 0.030 | 28.0%/89.0%/50.0% | 67.8 | 19.5 |
| dynamic_linear | 0.957 | -0.034 | -0.993 | 1.006 | -0.481 | 1.006 | -0.481 | 1.366 | 9.052 | 0.000 | 0.992 | 36.495 | 0.030 | 0.030 | 25.4%/78.2%/33.2% | 72.2 | 20.8 |
| continuation | -0.431 | -1.167 | -0.670 | -0.127 | -0.158 | -0.127 | -0.158 | 2.955 | 3.126 | 0.000 | 0.736 | 33.793 | 1.617 | 1.617 | 33.4%/93.8%/58.7% | 97.2 | 28.0 |
| tail_secant | 0.227 | -0.662 | -0.628 | 0.378 | -0.116 | 0.378 | -0.116 | 2.423 | 4.833 | 0.000 | 0.888 | 37.642 | 0.529 | 0.529 | 29.9%/92.8%/50.6% | 71.7 | 20.6 |
| decision_threshold | -0.292 | -1.040 | -0.512 | 0.000 | 0.000 | 0.000 | 0.000 | 1.638 | 1.611 | 0.000 | 0.749 | 34.482 | 0.000 | 0.000 | 28.0%/89.8%/59.3% | 0.0 | 0.0 |
| decision_self | -0.292 | -1.040 | -0.512 | 0.000 | 0.000 | 0.000 | 0.000 | 1.638 | 1.611 | 0.000 | 0.749 | 34.482 | 0.000 | 0.000 | 28.0%/89.8%/59.3% | 0.0 | 0.0 |


Terminal marginal values are reported per deliverable AC kWh. For continuation, the diagnostic marginal is evaluated at the current SOC; the planner looks up the full V(E) at each candidate horizon-end state.

| Valuation | Minimum | Median | Maximum | Zero decisions | Negative decisions |
| --- | --- | --- | --- | --- | --- |
| dynamic_linear | 0.000 | 0.060 | 0.233 | 7.3% | 0.0% |
| continuation | 0.043 | 0.150 | 0.321 | 0.0% | 0.0% |
| tail_secant | 0.075 | 0.178 | 0.258 | 0.0% | 0.0% |


### 2025-09-20

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -3.219 | -3.306 | -0.801 | -2.052 | -0.816 | -2.052 | -0.816 | 11.661 | 25.511 | 1.992 | 0.086 | 17.516 | 10.439 | 10.439 | 50.0%/100.0%/93.9% | 78.7 | 22.7 |
| fixed_015 | -0.901 | -1.454 | -0.186 | -0.201 | -0.201 | -0.201 | -0.201 | 2.099 | 22.093 | 1.688 | 0.554 | 30.370 | 1.322 | 1.322 | 38.9%/100.0%/72.3% | 1400.8 | 403.5 |
| dynamic_linear | -0.097 | -1.097 | -1.212 | 0.157 | -1.227 | 0.157 | -1.227 | 0.793 | 27.951 | 1.221 | 1.000 | 41.519 | 0.059 | 0.059 | 31.8%/99.9%/48.0% | 81.7 | 23.5 |
| continuation | -0.714 | -1.499 | -1.288 | -0.245 | -1.302 | -0.245 | -1.302 | 2.767 | 27.907 | 1.898 | 0.785 | 34.279 | 2.009 | 2.009 | 41.2%/100.0%/53.7% | 127.8 | 36.8 |
| tail_secant | -0.458 | -1.356 | -1.512 | -0.103 | -1.527 | -0.103 | -1.527 | 2.160 | 29.208 | 1.781 | 0.898 | 37.015 | 1.598 | 1.598 | 39.7%/100.0%/47.3% | 91.2 | 26.3 |
| decision_threshold | -0.636 | -1.254 | 0.015 | 0.000 | 0.000 | 0.000 | 0.000 | 1.003 | 20.959 | 1.589 | 0.617 | 33.048 | 0.059 | 0.059 | 34.4%/100.0%/72.3% | 0.0 | 0.0 |
| decision_self | -0.636 | -1.254 | 0.015 | 0.000 | 0.000 | 0.000 | 0.000 | 1.003 | 20.959 | 1.589 | 0.617 | 33.048 | 0.059 | 0.059 | 34.4%/100.0%/72.3% | 0.0 | 0.0 |


Terminal marginal values are reported per deliverable AC kWh. For continuation, the diagnostic marginal is evaluated at the current SOC; the planner looks up the full V(E) at each candidate horizon-end state.

| Valuation | Minimum | Median | Maximum | Zero decisions | Negative decisions |
| --- | --- | --- | --- | --- | --- |
| dynamic_linear | 0.000 | 0.000 | 0.032 | 76.0% | 0.0% |
| continuation | -0.028 | 0.150 | 0.173 | 0.0% | 36.5% |
| tail_secant | -0.024 | 0.147 | 0.165 | 0.0% | 19.1% |


### 2025-11-26

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -0.267 | -0.788 | 0.563 | -1.484 | -1.044 | 1.144 | 1.584 | 9.717 | 24.187 | 0.899 | 0.521 | 29.432 | 5.910 | 5.910 | 44.4%/100.0%/73.7% | 85.1 | 24.5 |
| fixed_015 | 1.287 | 0.596 | 1.674 | -0.100 | 0.067 | 2.527 | 2.694 | 5.171 | 21.201 | 0.484 | 0.691 | 35.103 | 3.301 | 3.301 | 36.0%/100.0%/68.9% | 49.2 | 14.2 |
| dynamic_linear | 2.280 | 1.321 | 1.645 | 0.625 | 0.038 | 3.253 | 2.666 | 3.823 | 23.462 | 0.476 | 0.958 | 42.195 | 1.880 | 1.880 | 30.4%/100.0%/55.7% | 95.1 | 27.4 |
| continuation | 1.354 | 0.619 | 1.180 | -0.077 | -0.426 | 2.550 | 2.201 | 5.909 | 24.702 | 0.484 | 0.736 | 34.122 | 3.623 | 3.623 | 41.9%/100.0%/59.9% | 121.4 | 35.0 |
| tail_secant | 1.419 | 0.561 | 0.770 | -0.135 | -0.837 | 2.492 | 1.791 | 6.388 | 26.650 | 0.703 | 0.858 | 37.346 | 2.885 | 2.885 | 39.5%/100.0%/53.7% | 88.6 | 25.5 |
| decision_threshold | 1.420 | 0.696 | 1.607 | 0.000 | 0.000 | 2.628 | 2.628 | 1.230 | 18.244 | 0.355 | 0.723 | 35.545 | 0.010 | 0.010 | 35.4%/100.0%/66.0% | 0.0 | 0.0 |
| decision_self | -1.239 | -1.931 | -1.021 | -2.628 | -2.628 | 0.000 | 0.000 | 1.271 | 17.925 | 0.783 | 0.692 | 34.234 | 0.010 | 0.010 | 35.4%/100.0%/66.0% | 0.0 | 0.0 |


Terminal marginal values are reported per deliverable AC kWh. For continuation, the diagnostic marginal is evaluated at the current SOC; the planner looks up the full V(E) at each candidate horizon-end state.

| Valuation | Minimum | Median | Maximum | Zero decisions | Negative decisions |
| --- | --- | --- | --- | --- | --- |
| dynamic_linear | 0.000 | 0.026 | 0.093 | 37.2% | 0.0% |
| continuation | -0.022 | 0.150 | 0.253 | 0.0% | 30.9% |
| tail_secant | -0.020 | 0.150 | 0.194 | 0.0% | 9.7% |


## Contiguous 48-hour windows

The three January–June windows were the only selection evidence. The last two windows are reused July–November development evaluation, with the four-method tuning choice frozen before their results. Each window has one continuous battery state and no midnight reset. The tail-derived secant is a mechanism control and was not eligible for selection.

### Tuning

#### 2025-02-10 through the following day

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | 2.549 | 1.129 | 2.237 | 0.612 | 0.070 | 1.726 | 1.184 | 8.234 | 28.180 | 1.355 | 1.421 | 66.038 | 2.948 | 2.948 | 24.2%/100.0%/69.4% | 59.7 | 34.4 |
| fixed_015 | 2.508 | 1.163 | 2.271 | 0.646 | 0.104 | 1.760 | 1.218 | 6.732 | 26.674 | 1.523 | 1.345 | 62.852 | 0.131 | 0.131 | 20.0%/100.0%/69.4% | 58.4 | 33.7 |
| dynamic_linear | 1.767 | 0.738 | -0.946 | 0.222 | -3.114 | 1.336 | -2.000 | 9.178 | 43.502 | 3.302 | 1.028 | 34.021 | 4.787 | 4.787 | 20.0%/50.0%/20.4% | 109.4 | 63.0 |
| continuation | 3.053 | 1.557 | 2.209 | 1.040 | 0.041 | 2.155 | 1.155 | 6.689 | 29.333 | 1.027 | 1.496 | 66.670 | 4.110 | 4.078 | 20.1%/100.0%/61.4% | 150.1 | 86.5 |
| tail_secant | 3.474 | 1.776 | 1.660 | 1.260 | -0.508 | 2.374 | 0.606 | 6.123 | 32.089 | 1.523 | 1.698 | 70.929 | 0.377 | 0.377 | 20.0%/100.0%/48.0% | 110.3 | 63.6 |
| decision_threshold | 1.782 | 0.516 | 2.168 | 0.000 | 0.000 | 1.114 | 1.114 | 5.096 | 22.973 | 0.754 | 1.265 | 62.490 | 0.043 | 0.043 | 20.0%/100.0%/79.0% | 0.0 | 0.0 |
| decision_self | 0.609 | -0.598 | 1.053 | -1.114 | -1.114 | 0.000 | 0.000 | 2.659 | 20.008 | 1.410 | 1.207 | 60.016 | 0.043 | 0.043 | 26.9%/100.0%/79.0% | 0.0 | 0.0 |


#### 2025-02-20 through the following day

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -5.773 | -6.297 | -4.641 | -4.344 | -4.072 | -4.344 | -4.072 | 24.855 | 25.124 | 0.000 | 0.525 | 31.300 | 15.671 | 15.671 | 41.9%/100.0%/79.1% | 50.7 | 29.2 |
| fixed_015 | -1.068 | -2.302 | -0.692 | -0.349 | -0.124 | -0.349 | -0.124 | 6.427 | 5.424 | 0.000 | 1.234 | 60.942 | 1.898 | 1.898 | 28.1%/100.0%/78.2% | 59.9 | 34.5 |
| dynamic_linear | -0.063 | -1.668 | -1.810 | 0.285 | -1.241 | 0.285 | -1.241 | 2.942 | 10.843 | 0.000 | 1.605 | 66.862 | 0.112 | 0.112 | 26.3%/86.3%/47.5% | 120.5 | 69.4 |
| continuation | -1.115 | -2.387 | -1.097 | -0.434 | -0.529 | -0.434 | -0.529 | 7.245 | 7.936 | 0.000 | 1.272 | 60.761 | 2.688 | 2.688 | 33.1%/100.0%/72.6% | 147.1 | 84.7 |
| tail_secant | -1.347 | -2.928 | -2.769 | -0.975 | -2.200 | -0.975 | -2.200 | 12.226 | 18.507 | 0.000 | 1.581 | 67.533 | 2.181 | 2.181 | 28.1%/100.0%/52.8% | 105.1 | 60.6 |
| decision_threshold | -0.617 | -1.953 | -0.568 | 0.000 | 0.000 | 0.000 | 0.000 | 3.314 | 3.339 | 0.000 | 1.336 | 64.001 | 0.000 | 0.000 | 26.3%/96.0%/74.3% | 0.0 | 0.0 |
| decision_self | -0.617 | -1.953 | -0.568 | 0.000 | 0.000 | 0.000 | 0.000 | 3.314 | 3.339 | 0.000 | 1.336 | 64.001 | 0.000 | 0.000 | 26.3%/96.0%/74.3% | 0.0 | 0.0 |


#### 2025-05-21 through the following day

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -8.336 | -8.872 | -10.582 | 0.263 | 0.263 | 0.263 | 0.263 | 27.758 | 1.017 | 0.000 | 0.536 | 13.127 | 2.394 | 2.394 | 20.0%/50.0%/20.0% | 62.9 | 36.2 |
| fixed_015 | -8.422 | -8.958 | -10.668 | 0.178 | 0.178 | 0.178 | 0.178 | 27.884 | 1.142 | 0.000 | 0.536 | 13.127 | 0.938 | 0.938 | 20.0%/50.0%/20.0% | 63.2 | 36.4 |
| dynamic_linear | -8.850 | -9.317 | -11.027 | -0.181 | -0.181 | -0.181 | -0.181 | 28.920 | 2.327 | 0.000 | 0.467 | 10.220 | 3.214 | 3.214 | 20.0%/50.0%/20.0% | 110.3 | 63.6 |
| continuation | -8.133 | -8.726 | -10.436 | 0.410 | 0.410 | 0.410 | 0.410 | 27.890 | 1.027 | 0.000 | 0.592 | 15.506 | 11.159 | 11.157 | 20.0%/50.0%/20.0% | 157.7 | 90.9 |
| tail_secant | -8.321 | -8.838 | -10.548 | 0.297 | 0.297 | 0.297 | 0.297 | 27.694 | 0.992 | 0.000 | 0.517 | 12.335 | 3.133 | 3.133 | 20.0%/50.0%/20.0% | 114.7 | 66.1 |
| decision_threshold | -8.637 | -9.136 | -10.846 | 0.000 | 0.000 | 0.000 | 0.000 | 27.871 | 1.211 | 0.000 | 0.498 | 11.542 | 0.000 | 0.000 | 20.0%/50.0%/20.0% | 0.0 | 0.0 |
| decision_self | -8.637 | -9.136 | -10.846 | 0.000 | 0.000 | 0.000 | 0.000 | 27.871 | 1.211 | 0.000 | 0.498 | 11.542 | 0.000 | 0.000 | 20.0%/50.0%/20.0% | 0.0 | 0.0 |


### Evaluation

#### 2025-08-08 through the following day

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -1.800 | -3.049 | -3.857 | -0.571 | 0.091 | -0.571 | 0.091 | 7.983 | 2.567 | 0.000 | 1.250 | 48.217 | 5.148 | 5.148 | 31.2%/72.1%/35.8% | 65.0 | 37.5 |
| fixed_015 | -1.233 | -2.616 | -3.992 | -0.138 | -0.043 | -0.138 | -0.043 | 5.725 | 3.169 | 0.000 | 1.383 | 50.676 | 2.663 | 2.663 | 21.7%/68.2%/25.9% | 65.9 | 38.0 |
| dynamic_linear | -2.743 | -3.696 | -5.382 | -1.218 | -1.433 | -1.218 | -1.433 | 13.902 | 13.988 | 0.000 | 0.954 | 30.868 | 6.663 | 6.663 | 20.0%/50.0%/20.4% | 117.2 | 67.6 |
| continuation | -2.392 | -3.527 | -3.914 | -1.049 | 0.035 | -1.049 | 0.035 | 10.265 | 2.761 | 0.000 | 1.135 | 45.727 | 7.722 | 7.722 | 39.0%/80.4%/43.2% | 166.7 | 96.0 |
| tail_secant | -1.574 | -2.876 | -3.932 | -0.398 | 0.017 | -0.398 | 0.017 | 7.156 | 2.998 | 0.000 | 1.303 | 49.074 | 4.335 | 4.335 | 27.2%/78.2%/31.5% | 118.5 | 68.3 |
| decision_threshold | -1.063 | -2.478 | -3.948 | 0.000 | 0.000 | 0.000 | 0.000 | 5.117 | 3.014 | 0.000 | 1.415 | 51.530 | 0.000 | 0.000 | 20.0%/67.2%/24.2% | 0.0 | 0.0 |
| decision_self | -1.063 | -2.478 | -3.948 | 0.000 | 0.000 | 0.000 | 0.000 | 5.117 | 3.014 | 0.000 | 1.415 | 51.530 | 0.000 | 0.000 | 20.0%/67.2%/24.2% | 0.0 | 0.0 |


#### 2025-10-11 through the following day

| Policy | Cash AUD | Net AUD | Adjusted AUD | Δ net vs threshold | Δ adjusted vs threshold | Δ net vs self | Δ adjusted vs self | Import kWh | Export kWh | Curtail kWh | Wear AUD | Throughput kWh | Hold above reserve kWh | Physically displaceable kWh | SOC min/max/final | Mean decision ms | Episode runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_020 | -3.824 | -4.606 | -3.141 | -2.159 | -1.929 | -2.159 | -1.929 | 12.737 | 49.459 | 3.436 | 0.783 | 41.110 | 10.314 | 10.314 | 47.7%/100.0%/75.7% | 46.5 | 26.8 |
| fixed_015 | -1.192 | -2.477 | -1.242 | -0.030 | -0.030 | -0.030 | -0.030 | 2.751 | 41.154 | 1.946 | 1.285 | 61.019 | 0.810 | 0.810 | 33.2%/100.0%/71.7% | 52.9 | 30.5 |
| dynamic_linear | 0.050 | -1.913 | -2.823 | 0.534 | -1.611 | 0.534 | -1.611 | 1.838 | 50.863 | 1.748 | 1.962 | 77.674 | 0.021 | 0.021 | 25.9%/100.0%/34.0% | 99.7 | 57.5 |
| continuation | -1.459 | -2.977 | -2.248 | -0.530 | -1.036 | -0.530 | -1.036 | 5.693 | 46.364 | 1.975 | 1.519 | 68.066 | 3.810 | 3.810 | 35.5%/100.0%/62.8% | 133.0 | 76.6 |
| tail_secant | -0.922 | -2.644 | -2.483 | -0.197 | -1.271 | -0.197 | -1.271 | 4.507 | 47.890 | 1.969 | 1.722 | 73.502 | 2.342 | 2.342 | 27.2%/100.0%/52.8% | 98.0 | 56.5 |
| decision_threshold | -1.146 | -2.447 | -1.212 | 0.000 | 0.000 | 0.000 | 0.000 | 2.208 | 39.526 | 2.996 | 1.301 | 61.678 | 0.102 | 0.102 | 32.1%/100.0%/71.7% | 0.0 | 0.0 |
| decision_self | -1.146 | -2.447 | -1.212 | 0.000 | 0.000 | 0.000 | 0.000 | 2.208 | 39.526 | 2.996 | 1.301 | 61.678 | 0.102 | 0.102 | 32.1%/100.0%/71.7% | 0.0 | 0.0 |


The tuning-only four-method selection is **fixed_015**. Its three-window adjusted totals (AUD) were continuation -9.325, dynamic_linear -13.783, fixed_015 -9.089, fixed_020 -12.985. This is provisional development selection, not a deployment decision.

## Same-state decisions and numerical approximation

Each row below reuses the original $0.20 policy's starting SOC and completed reading. It holds the 144-point forecast and seasonal tail fixed while changing only terminal valuation. A direct 18-hour plan receives the identical main plus tail forecasts and $0.15 far-end boundary. Any first-action difference from continuation is due to the forward bin merge, backward 0.25 kWh lattice/interpolation or tie handling, rather than additional information.

| Scenario:day | Decision local | SOC before | Final-hour λ | Tail secant λ | .20 kW | .15 kW | Heuristic kW | Continuation kW | Secant kW | Direct 18h kW | 18h matches? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| capped:2025-07-04 | 2025-07-04T08:05:00+10:00 | 28.0% | 0.161 | 0.196 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 | 0.00 | no |
| capped:2025-09-20 | 2025-09-20T18:45:00+10:00 | 96.5% | 0.000 | -0.002 | 0.00 | -1.76 | -1.76 | -1.76 | -1.76 | -1.76 | yes |
| capped:2025-11-26 | 2025-11-26T19:00:00+11:00 | 99.5% | 0.015 | 0.045 | 0.00 | 0.00 | -1.79 | -1.79 | -1.79 | 0.00 | no |
| observed:2025-07-04 | 2025-07-04T08:05:00+10:00 | 28.0% | 0.161 | 0.196 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 | 0.00 | no |
| observed:2025-09-20 | 2025-09-20T18:45:00+10:00 | 96.5% | 0.000 | -0.002 | 0.00 | -1.76 | -1.76 | -1.76 | -1.76 | -1.76 | yes |
| observed:2025-11-26 | 2025-11-26T19:00:00+11:00 | 98.8% | 0.035 | 0.045 | 0.00 | 0.00 | -1.79 | 0.00 | -1.79 | 0.00 | yes |


A grid-aligned hand case reproduces the direct extension's first action; a separate hand case with a between-bin transition does not. The continuation lookup is linearly interpolated, its Bellman step uses the exact `battery_transition` before interpolation, and no monotonicity or concavity was imposed. The far-end $0.15 value moves the terminal approximation rather than removing it.

## What the comparisons show

**Measured financial outcome.** On the three independently reset days, observed-price adjusted sums are $30.643 fixed $0.20, $32.240 fixed $0.15, $31.182 dynamic linear, $30.622 continuation and $33.109 threshold. Under the price cap they are −$0.764, $0.894, −$0.560, −$0.777 and $1.109, respectively. The July and September days have no original >$1.10/kWh cap events; none of the new valuations beats the threshold there. The uncapped three-day sum is strongly affected by November, and the cap still leaves valuable price events. There is no demonstrated spike-independent improvement.

**Frozen selection and reused evaluation.** Fixed $0.15 wins the three 48-hour tuning windows at −$9.089 adjusted, followed by continuation at −$9.325; dynamic linear reaches −$13.783. On the two reused development windows, fixed $0.15 earns −$5.234, continuation −$6.162, dynamic linear −$8.205 and threshold −$5.161. Thus the previously selected fixed control remains provisional, while none of the new methods improves this comparison.

**Information versus value shape.** The continuation and tail-derived secant receive exactly the same previous-day six-hour trajectory and $0.15 far-end boundary. The nonlinear continuation beats its linear secant by $2.332 across tuning and $0.253 across reused evaluation, so state dependence affects decisions under this approximation. Both trail fixed $0.15 on the reused total; extra seasonal information did not establish an incremental financial benefit. The control does not isolate forecast accuracy or guarantee that the backward lattice and forward bins agree.

**Holding and terminal energy.** Across tuning, held imports above reserve are 2.97 kWh fixed $0.15 versus 17.96 kWh continuation; on reused evaluation they are 3.47 versus 11.53 kWh. The new value therefore does not cure this bottleneck. On the original observed days, dynamic linear cuts total imports from 8.27 to 5.90 kWh relative to fixed $0.15 and raises net reward from $29.724 to $31.300, yet its lower ending battery energy reduces *evaluator-adjusted* reward from $32.240 to $31.182. This is why net and adjusted results must stay separate.

**Representative decisions and numerical limit.** At 20 September 18:45, the same 96.5% starting SOC and forecast yield a hold with fixed $0.20 but a 1.76 kW discharge with fixed $0.15, the final-hour heuristic and continuation. The heuristic's marginal value is zero there; the continuation curve near full SOC has a low or negative adjacent-bin marginal because extra energy can crowd out later charging in the modeled tail. At 26 November 19:00 observed prices, the dynamic linear and tail secant discharge 1.79 kW but the nonlinear continuation holds. A marginal read at the *current* SOC does not by itself determine that first action: the planner compares whole 12-hour paths and their ending SOC values. Only three of six direct 18-hour and 12-hour-plus-continuation same-state first actions agree. With identical forecasts and far-end value, this is evidence that discretisation, interpolation and forward bin merging matter; the tabulated continuation is not an exact 18-hour substitute.

**Cost and limits.** Mean decision time across 48-hour windows is about 60 ms for fixed $0.15, 111 ms for dynamic linear and 151 ms for continuation. These wall times include Python value-function calls and seasonal-tail computation; they are not hardware latency guarantees. The previous-day profile is an intentionally inexpensive forecast, not measured forecast skill. Poor seasonal forecast accuracy, the modeled tariff and household load, and the numerical approximations are plausible contributors to the weak result, not individually proven causes. The five windows were already used in controller development; none is an independent test.

## Valuation and reward plots

[September policy traces](../plots/dynamic_terminal_v1/policy_traces_2025-09-20.png), [November policy traces](../plots/dynamic_terminal_v1/policy_traces_2025-11-26.png), [September value timeline](../plots/dynamic_terminal_v1/valuation_timeline_2025-09-20.png), [November value timeline](../plots/dynamic_terminal_v1/valuation_timeline_2025-11-26.png), [September continuation functions](../plots/dynamic_terminal_v1/continuation_curves_2025-09-20.png), [November continuation functions](../plots/dynamic_terminal_v1/continuation_curves_2025-11-26.png), [five development windows](../plots/dynamic_terminal_v1/development_windows.png). The machine-readable [curve file](derived/dynamic_terminal_v1/continuation_curves.json) retains values and adjacent-bin marginals at three decision times on each representative day.

## Interpretation and safeguards

The report's policy tables give gross cash, net reward after modeled wear, and the separately fixed evaluator-adjusted reward; their differences must not be collapsed. Holding imports above reserve are physical observations; displaceable imports are a same-state full-discharge counterfactual, not proof that discharging would improve a full plan. Seasonal price, solar and household load are previous-day *realised* values used as decision-safe forecasts. They need not be accurate, may reflect revised historical data, and are not actual household measurements or retailer quotes. No model was trained. Numerical values and policy traces are checkpointed in `data/derived/dynamic_terminal_v1/results.json` with input hashes. Run `.venv\Scripts\python.exe -m solaralpha.dynamic_terminal_experiment --stage all` then `.venv\Scripts\python.exe -m solaralpha.dynamic_terminal_report`.
