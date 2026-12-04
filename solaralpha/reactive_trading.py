"""Causal, optional one-step trading overlay for an existing MPC request.

This module receives DecisionView history, never episode settlement observations.
Positive battery power charges; negative power discharges (AC kW).
"""

from dataclasses import dataclass
from math import isfinite

from solaralpha.solar_sim import Observation, battery_transition


HIGH_SELL = .30
LOW_BUY = .08
MIN_ADVANTAGE_AUD = .02
INTERNAL_VALUE = .15


@dataclass(frozen=True)
class Reaction:
    request_kw: float
    mpc_request_kw: float
    executed_proxy_kw: float
    mpc_proxy_kw: float
    direction: str | None
    score_advantage_aud: float
    price_age_intervals: int | None

    @property
    def overridden(self):
        return abs(self.executed_proxy_kw - self.mpc_proxy_kw) > 1e-9


def choose_reaction(history, config, mpc_request_kw, *, delay=0, confirmed=False):
    """Compare physically clipped actions using only completed readings.

    history contains past and current DecisionViews in chronological order.
    delay=0 selects the most recently completed five-minute price; delay=1
    selects the preceding one. Solar/load remain the latest completed values.
    """
    if delay not in (0, 1, 2):
        raise ValueError("Additional price delay must be 0, 1 or 2 intervals")
    current = history[-1]
    unchanged = Reaction(float(mpc_request_kw), float(mpc_request_kw),
                         float(mpc_request_kw), float(mpc_request_kw),
                         None, 0., None)
    if len(history) <= delay:
        return unchanged
    signal = history[-1-delay]
    if (signal.last_buy_price is None or signal.last_sell_price is None or
            current.last_solar_kw is None or current.last_load_kw is None or
            not all(isfinite(v) for v in (signal.last_buy_price,
                                           signal.last_sell_price,
                                           current.last_solar_kw,
                                           current.last_load_kw))):
        return unchanged
    high = signal.last_sell_price >= HIGH_SELL
    low = signal.last_buy_price <= LOW_BUY
    if confirmed:
        if len(history) <= delay + 1:
            return unchanged
        older = history[-2-delay]
        high = high and older.last_sell_price is not None and older.last_sell_price >= HIGH_SELL
        low = low and older.last_buy_price is not None and older.last_buy_price <= LOW_BUY
    if not (high or low):
        return unchanged
    direction = "high_sell" if high else "low_buy"
    proxy = Observation(current.time, current.last_solar_kw, current.last_load_kw,
                        signal.last_buy_price, signal.last_sell_price)
    energy = current.soc * config.capacity_kwh
    weight = config.eta_discharge * INTERNAL_VALUE

    def outcome(request):
        after, info = battery_transition(config, energy, proxy, request)
        return info["reward"] + weight * after, info["power_kw"]

    base_score, base_power = outcome(mpc_request_kw)
    surplus = proxy.solar_kw - proxy.load_kw
    allowed = ((0., surplus, -config.discharge_kw) if high else
               (0., surplus, config.charge_kw))
    best_score, best_request, best_power = base_score, float(mpc_request_kw), base_power
    for request in allowed:
        score, power = outcome(request)
        if score > best_score + 1e-12:
            best_score, best_request, best_power = score, request, power
    advantage = best_score - base_score
    if advantage < MIN_ADVANTAGE_AUD or abs(best_power-base_power) <= 1e-9:
        return Reaction(float(mpc_request_kw), float(mpc_request_kw), base_power,
                        base_power, direction, max(0., advantage), delay+1)
    return Reaction(float(best_request), float(mpc_request_kw), best_power,
                    base_power, direction, advantage, delay+1)


class ReactiveController:
    """Wrap frozen MPC. Baseline shortcut is used only at identical SOC."""

    def __init__(self, planner, *, delay=0, confirmed=False,
                 baseline_actions=None, baseline_soc=None):
        self.planner = planner
        self.delay = delay
        self.confirmed = confirmed
        self.baseline_actions = baseline_actions
        self.baseline_soc = baseline_soc
        self.history = []
        self.reactions = []
        self.reused_baseline_decisions = 0

    def __call__(self, view, config, index):
        self.history.append(view)
        if (self.baseline_actions is not None and
                abs(view.soc - (config.initial_soc if index == 0
                                else self.baseline_soc[index-1])) <= 1e-9):
            mpc = float(self.baseline_actions[index])
            self.reused_baseline_decisions += 1
        else:
            mpc = self.planner(view, config, index)
        decision = choose_reaction(self.history, config, mpc,
                                   delay=self.delay, confirmed=self.confirmed)
        self.reactions.append(decision)
        return decision.request_kw
