"""Decision-time terminal-value functions for offline, forecast-driven MPC.

The seasonal continuation reads only observations at least 365 minutes old at
each decision. It never receives the currently settling or future observation.
"""

from dataclasses import dataclass
from datetime import timedelta, timezone
from math import floor, isfinite
from statistics import median

import numpy as np

from solaralpha.solar_sim import Observation, battery_transition


MAIN_STEPS = 144
TAIL_STEPS = 72
ENERGY_BIN_KWH = 0.25
FAR_END_VALUE_AUD_PER_AC_KWH = 0.15


@dataclass(frozen=True)
class LinearTerminalValue:
    eta_discharge: float
    marginal_aud_per_deliverable_kwh: float
    reference_energy_kwh: float = 0.0

    def __post_init__(self):
        if not all(isfinite(v) for v in (self.eta_discharge,
                                         self.marginal_aud_per_deliverable_kwh,
                                         self.reference_energy_kwh)):
            raise ValueError("Nonfinite linear terminal value")

    def __call__(self, energy_kwh):
        return (self.eta_discharge * self.marginal_aud_per_deliverable_kwh *
                (energy_kwh - self.reference_energy_kwh))


@dataclass(frozen=True)
class TabulatedTerminalValue:
    grid_kwh: tuple
    values_aud: tuple

    def __post_init__(self):
        if len(self.grid_kwh) < 2 or len(self.grid_kwh) != len(self.values_aud):
            raise ValueError("Terminal value grid must have matching points")
        if any(not isfinite(x) for x in (*self.grid_kwh, *self.values_aud)):
            raise ValueError("Nonfinite terminal value grid")
        if any(b <= a for a, b in zip(self.grid_kwh, self.grid_kwh[1:])):
            raise ValueError("Terminal energy grid must increase")
        spacing = self.grid_kwh[1] - self.grid_kwh[0]
        if any(abs((b - a) - spacing) > 1e-9
               for a, b in zip(self.grid_kwh, self.grid_kwh[1:])):
            raise ValueError("Terminal energy grid must be uniform")

    def __call__(self, energy_kwh):
        if not isfinite(energy_kwh) or not self.grid_kwh[0] - 1e-8 <= energy_kwh <= self.grid_kwh[-1] + 1e-8:
            raise ValueError("Terminal energy outside feasible battery range")
        energy = min(max(energy_kwh, self.grid_kwh[0]), self.grid_kwh[-1])
        spacing = self.grid_kwh[1] - self.grid_kwh[0]
        position = (energy - self.grid_kwh[0]) / spacing
        lo = min(int(floor(position)), len(self.grid_kwh) - 2)
        fraction = position - lo
        return self.values_aud[lo] + fraction * (self.values_aud[lo + 1] - self.values_aud[lo])

    def marginal_per_deliverable_kwh(self, eta_discharge):
        spacing = self.grid_kwh[1] - self.grid_kwh[0]
        return tuple((b - a) / (eta_discharge * spacing)
                     for a, b in zip(self.values_aud, self.values_aud[1:]))


def dynamic_linear_terminal(main_forecast, config):
    """Final-hour export opportunity proxy; it does not forecast past hour 12."""
    if len(main_forecast) != MAIN_STEPS:
        raise ValueError("Expected exactly 144 main forecast observations")
    last_hour = main_forecast[-12:]
    if any(b.time - a.time != timedelta(minutes=5) for a, b in zip(last_hour, last_hour[1:])):
        raise ValueError("Final-hour forecast timestamps are not consecutive")
    sell = median(obs.sell_price for obs in last_hour)
    return LinearTerminalValue(config.eta_discharge,
                               max(0.0, sell - config.wear_per_kwh))


class SeasonalTailForecaster:
    """Use same UTC interval one day earlier, strictly before decision time."""

    def __init__(self, completed_history):
        self.history = completed_history

    def forecast(self, view, config, main_steps=MAIN_STEPS, tail_steps=TAIL_STEPS):
        if main_steps != MAIN_STEPS or tail_steps != TAIL_STEPS:
            raise ValueError("Frozen 12-hour plus six-hour design changed")
        decision_utc = view.time.astimezone(timezone.utc)
        result = []
        for offset in range(main_steps, main_steps + tail_steps):
            target_utc = decision_utc + timedelta(minutes=5 * offset)
            source_utc = target_utc - timedelta(days=1)
            if source_utc >= decision_utc:
                raise ValueError("Seasonal source is not completed at decision time")
            source = self.history.get(source_utc)
            if source is None or source.time.astimezone(timezone.utc) != source_utc:
                raise ValueError(f"Missing completed seasonal interval {source_utc}")
            result.append(Observation(target_utc.astimezone(view.time.tzinfo),
                                      source.solar_kw, source.load_kw,
                                      source.buy_price, source.sell_price))
        return result


def energy_grid(config, spacing=ENERGY_BIN_KWH):
    minimum = config.capacity_kwh * config.reserve
    n = round((config.capacity_kwh - minimum) / spacing)
    if abs(minimum + n * spacing - config.capacity_kwh) > 1e-9:
        raise ValueError("Battery capacity/reserve do not align to the terminal grid")
    return np.linspace(minimum, config.capacity_kwh, n + 1, dtype=np.float64)


class TailTransitionCache:
    """Cache simulator-exact one-step economics for reused seasonal intervals."""

    def __init__(self, config, grid):
        self.config = config
        self.grid = grid
        self.tables = {}

    def table(self, obs):
        key = (obs.solar_kw, obs.load_kw, obs.buy_price, obs.sell_price)
        if key not in self.tables:
            requests = tuple(dict.fromkeys((0.0, obs.solar_kw - obs.load_kw,
                                            -self.config.discharge_kw, self.config.charge_kw)))
            next_energy = np.empty((len(self.grid), len(requests)), dtype=np.float64)
            reward = np.empty_like(next_energy)
            for i, energy in enumerate(self.grid):
                for j, request in enumerate(requests):
                    next_energy[i, j], info = battery_transition(
                        self.config, float(energy), obs, request)
                    reward[i, j] = info["reward"]
            self.tables[key] = (next_energy, reward)
        return self.tables[key]


def continuation_value(tail_forecast, config, transition_cache=None, *,
                       grid_spacing=ENERGY_BIN_KWH, return_reserve_value=False):
    """Backward 72-step Bellman value, relative to energy at reserve."""
    if len(tail_forecast) != TAIL_STEPS:
        raise ValueError("Expected exactly 72 tail forecast observations")
    if any(b.time - a.time != timedelta(minutes=5)
           for a, b in zip(tail_forecast, tail_forecast[1:])):
        raise ValueError("Tail timestamps are not consecutive")
    grid = energy_grid(config, grid_spacing)
    cache = transition_cache or TailTransitionCache(config, grid)
    if len(cache.grid) != len(grid) or not np.allclose(cache.grid, grid):
        raise ValueError("Transition cache has a different energy grid")
    future = config.eta_discharge * FAR_END_VALUE_AUD_PER_AC_KWH * grid
    for obs in reversed(tail_forecast):
        next_energy, reward = cache.table(obs)
        future = np.max(reward + np.interp(next_energy, grid, future), axis=1)
    reserve_value = float(future[0])
    values = future - reserve_value
    result = TabulatedTerminalValue(tuple(float(x) for x in grid),
                                    tuple(float(x) for x in values))
    return (result, reserve_value) if return_reserve_value else result


def secant_linear_terminal(value, config):
    """Same tail information, with its nonlinear shape removed."""
    slope_stored = (value.values_aud[-1] - value.values_aud[0]) / (
        value.grid_kwh[-1] - value.grid_kwh[0])
    return LinearTerminalValue(config.eta_discharge,
                               slope_stored / config.eta_discharge,
                               value.grid_kwh[0])
