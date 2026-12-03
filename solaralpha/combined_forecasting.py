"""Decision-time-safe price/solar/demand inputs for the unchanged MPC planner.

This module never reads future episode observations. Offline oracle substitution
is isolated in the experiment runner.
"""

from dataclasses import replace
from datetime import timezone

import numpy as np

from solaralpha.demand_forecasting.interface import target_times as demand_targets
from solaralpha.forecast_mpc_experiment import PriceForecastProvider
from solaralpha.solar_mpc_experiment import validated_solar


HORIZON = 144


def validated_demand(response, decision, identifier, horizon=HORIZON):
    """Return bounded kW values only for one exact, fresh decision response."""
    expected = demand_targets(decision)
    if response is None or response.decision_start_utc != decision:
        return None
    if (response.model_identifier != identifier or response.unit != "kW modeled household demand"
            or not response.input_valid or response.input_status != "fresh"
            or response.input_reading_age_minutes != 0
            or response.target_interval_starts_utc != expected
            or len(response.predicted_demand_kw) != HORIZON):
        return None
    values=np.asarray(response.predicted_demand_kw,dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>20):
        return None
    return values[:horizon]


class CombinedProvider:
    """Validated independent fields; each invalid field falls back to persistence."""

    def __init__(self, prices, solar=None, solar_identifier=None,
                 demand=None, demand_identifier=None):
        self.prices=prices
        self.solar=solar
        self.solar_identifier=solar_identifier
        self.demand=demand
        self.demand_identifier=demand_identifier
        self.price_fallbacks=0
        self.solar_fallbacks=0
        self.demand_fallbacks=0
        if (solar is None)!=(solar_identifier is None) or (demand is None)!=(demand_identifier is None):
            raise ValueError("Forecast table and identifier must be supplied together")

    def forecast(self,view,config,horizon):
        price_provider=PriceForecastProvider(self.prices)
        base=price_provider.forecast(view,config,horizon)
        self.price_fallbacks+=price_provider.fallbacks
        if not base:
            return []
        t=view.time.astimezone(timezone.utc)
        solar=None;demand=None
        if self.solar is not None:
            solar=validated_solar(self.solar.get(t),t,self.solar_identifier,horizon)
            if solar is None:
                self.solar_fallbacks+=1
        if self.demand is not None:
            demand=validated_demand(self.demand.get(t),t,self.demand_identifier,horizon)
            if demand is None:
                self.demand_fallbacks+=1
        if solar is None and demand is None:
            return base
        if (solar is not None and len(solar)!=len(base)) or (demand is not None and len(demand)!=len(base)):
            raise ValueError("Combined forecast horizon differs from price horizon")
        return [replace(obs,
                        solar_kw=obs.solar_kw if solar is None else float(solar[i]),
                        load_kw=obs.load_kw if demand is None else float(demand[i]))
                for i,obs in enumerate(base)]
