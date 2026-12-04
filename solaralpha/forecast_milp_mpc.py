"""Forecast-only receding-horizon HiGHS controller with deterministic DP fallback.

Only a DecisionView and a validated forecast provider enter this ordinary agent.
Historical settlement observations and oracle substitutions belong to runners.
"""

from dataclasses import replace
from datetime import timedelta, timezone
from math import isfinite
from time import perf_counter

from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.perfect_foresight import NoFeasibleIncumbentError, optimize_episode
from solaralpha.solar_sim import Observation, battery_transition


HORIZON = 144
INTERNAL_VALUE = .15
MONETARY_GAP_AUD = .01


class _StaticForecast:
    def __init__(self, forecast):
        self._forecast = forecast

    def forecast(self, view, config, horizon):
        if horizon != len(self._forecast) or self._forecast[0].time != view.time:
            raise ValueError("Cached forecast and decision are misaligned")
        return self._forecast


def validate_trajectory(view, config, forecast, horizon=HORIZON):
    """Fail closed on missing, stale, nonfinite or mistimed predictions."""
    if len(forecast) != horizon or view.time.tzinfo is None:
        return False
    first = view.time.astimezone(timezone.utc)
    step = timedelta(hours=config.dt)
    for i, obs in enumerate(forecast):
        if (not isinstance(obs, Observation) or obs.time.tzinfo is None or
                obs.time.astimezone(timezone.utc) != first+i*step or
                not all(isfinite(v) for v in (obs.solar_kw, obs.load_kw,
                                               obs.buy_price, obs.sell_price)) or
                obs.solar_kw < 0 or obs.load_kw < 0):
            return False
    return True


class ForecastMilpMPC:
    def __init__(self, provider, *, time_limit_s=1.,
                 monetary_gap_aud=MONETARY_GAP_AUD, threads=1):
        if not isfinite(time_limit_s) or time_limit_s <= 0:
            raise ValueError("time_limit_s must be positive and finite")
        if not isfinite(monetary_gap_aud) or monetary_gap_aud < 0:
            raise ValueError("monetary_gap_aud must be finite and nonnegative")
        if not isinstance(threads,int) or threads<1:
            raise ValueError("threads must be a positive integer")
        self.provider = provider
        self.time_limit_s = time_limit_s
        self.monetary_gap_aud = monetary_gap_aud
        self.threads = threads
        self.records = []

    def __call__(self, view, config, index):
        start=perf_counter()
        forecast_start=perf_counter()
        forecast=self.provider.forecast(view,config,HORIZON)
        forecast_s=perf_counter()-forecast_start
        record={"decision_utc":view.time.astimezone(timezone.utc).isoformat(),
                "index":index,"forecast_lookup_s":forecast_s,
                "initial_soc":view.soc,"fallback":False,"status":None,
                "objective_aud":None,"bound_aud":None,"absolute_gap_aud":None,
                "relative_gap":None,"model_runtime_s":0.,"solver_runtime_s":0.,
                "solver_total_s":0.,"replay_agrees":None}

        def fallback(reason):
            record["fallback"]=True
            record["fallback_reason"]=reason
            if validate_trajectory(view,config,forecast):
                action=forecast_action(view,config,_StaticForecast(forecast),HORIZON,
                                       DEFAULT_ENERGY_BIN_KWH,INTERNAL_VALUE)
            else:
                # The DP planner cannot safely consume a corrupt forecast.
                # Holding is a deterministic physical fallback in that case.
                action=0.
            record["request_kw"]=action
            record["decision_total_s"]=perf_counter()-start
            self.records.append(record)
            return action

        if not validate_trajectory(view,config,forecast):
            return fallback("invalid_forecast_hold")
        try:
            answer=optimize_episode(
                replace(config,initial_soc=view.soc),forecast,
                time_limit_s=self.time_limit_s,mip_rel_gap=1e-9,
                mip_abs_gap=self.monetary_gap_aud,
                threads=self.threads,
                terminal_value_per_kwh=INTERNAL_VALUE)
        except NoFeasibleIncumbentError as exc:
            record.update(status=exc.status,bound_aud=exc.bound if isfinite(exc.bound) else None,
                          relative_gap=exc.relative_gap if isfinite(exc.relative_gap) else None,
                          solver_runtime_s=exc.runtime_s)
            return fallback("no_feasible_incumbent")
        except (RuntimeError,ValueError) as exc:
            record["status"]=type(exc).__name__
            return fallback("solver_error")
        gap=answer.objective_bound-answer.objective
        record.update(status=answer.status,objective_aud=answer.objective,
                      bound_aud=answer.objective_bound,
                      absolute_gap_aud=gap,
                      relative_gap=answer.relative_gap,
                      model_runtime_s=answer.model_runtime_s,
                      solver_runtime_s=answer.solver_runtime_s,
                      solver_total_s=answer.total_runtime_s,
                      replay_agrees=answer.replay_agrees,
                      planned_terminal_soc=answer.metrics["final_soc"],
                      predicted_export_revenue_aud=answer.metrics["export_revenue"],
                      predicted_import_expense_aud=answer.metrics["import_cost"],
                      predicted_wear_aud=answer.metrics["wear"])
        if (not answer.replay_agrees or not isfinite(gap) or gap < -1e-4 or
                gap > self.monetary_gap_aud+1e-5):
            return fallback("invalid_or_wide_bound")
        request=float(answer.actions_kw[0])
        _, executed=battery_transition(config,view.soc*config.capacity_kwh,
                                       forecast[0],request)
        if abs(executed["power_kw"]-request)>2e-5:
            return fallback("first_action_clipped")
        record["request_kw"]=request
        record["predicted_executed_kw"]=executed["power_kw"]
        record["decision_total_s"]=perf_counter()-start
        self.records.append(record)
        return request
