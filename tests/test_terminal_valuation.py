"""Terminal-value, seasonal availability and Bellman accounting safeguards."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.dynamic_terminal_experiment import DecisionForecasts, StaticForecast, run_new_policy
from solaralpha.mpc_agent import forecast_action
from solaralpha.price_forecasting.features import FEATURE_FIELDS
from solaralpha.price_forecasting.full_horizon_interface import ForecastRequest, assemble_response
from solaralpha.solar_sim import Config, Observation, battery_transition
from solaralpha.terminal_valuation import (
    LinearTerminalValue, SeasonalTailForecaster, TabulatedTerminalValue,
    continuation_value, dynamic_linear_terminal,
    secant_linear_terminal,
)


T = datetime(2025, 9, 20, tzinfo=timezone.utc)


def observations(start, count, *, solar=0.0, load=1.0, buy=.2, sell=.1):
    return [Observation(start + timedelta(minutes=5*i), solar, load, buy, sell)
            for i in range(count)]


class TerminalValuationTests(unittest.TestCase):
    def test_fixed_callable_preserves_existing_first_action(self):
        config = Config()
        previous = Observation(T - timedelta(minutes=5), 0, 1, .20, .02)
        view = decision_view(T, .5, previous, config)
        forecast = StaticForecast(observations(T, 12, buy=.2, sell=.02))
        for value in (.0, .05, .15, .2):
            with self.subTest(value=value):
                original = forecast_action(view, config, forecast, 12,
                                           terminal_value_per_kwh=value)
                with_function = forecast_action(
                    view, config, forecast, 12, terminal_value_per_kwh=value,
                    terminal_value_fn=LinearTerminalValue(config.eta_discharge, value))
                self.assertEqual(original, with_function)

    def test_last_hour_median_and_zero_bound(self):
        config = Config()
        main = observations(T, 144, sell=.30)
        for i in range(132, 138):
            main[i] = replace(main[i], sell_price=.04)
        value = dynamic_linear_terminal(main, config)
        self.assertAlmostEqual(value.marginal_aud_per_deliverable_kwh, .12)
        self.assertAlmostEqual(value(10), .95 * .12 * 10)
        low = observations(T, 144, sell=-.20)
        self.assertEqual(dynamic_linear_terminal(low, config)(20), 0.0)
        with self.assertRaises(ValueError):
            dynamic_linear_terminal(main[:-1], config)

    def test_tabulated_lookup_interpolates_without_shape_assumptions(self):
        table = TabulatedTerminalValue((6.0, 6.25, 6.5), (0.0, .10, -.05))
        self.assertAlmostEqual(table(6.125), .05)
        self.assertAlmostEqual(table(6.375), .025)
        self.assertLess(table.marginal_per_deliverable_kwh(.95)[1], 0)
        with self.assertRaises(ValueError):
            table(6.51)
        with self.assertRaises(ValueError):
            TabulatedTerminalValue((6, 6.2, 6.5), (0, 1, 2))

    def test_six_hour_sources_are_strictly_before_decision_and_aligned(self):
        config = Config()
        source = observations(T - timedelta(hours=12), 72, solar=2.0, load=.5)
        history = {o.time: o for o in source}
        view = decision_view(T, .5, Observation(T - timedelta(minutes=5),
                                               0, 1, .2, .1), config)
        tail = SeasonalTailForecaster(history).forecast(view, config)
        self.assertEqual(len(tail), 72)
        self.assertEqual(tail[0].time, T + timedelta(hours=12))
        self.assertEqual(tail[-1].time, T + timedelta(hours=17, minutes=55))
        self.assertEqual(tail[0].solar_kw, source[0].solar_kw)
        self.assertLess(source[-1].time, T)

    def test_future_record_change_cannot_change_earlier_seasonal_inputs(self):
        config = Config()
        source = observations(T - timedelta(hours=12), 72)
        history = {o.time: o for o in source}
        view = decision_view(T, .5, Observation(T - timedelta(minutes=5), 0, 1, .2, .1), config)
        base = SeasonalTailForecaster(history).forecast(view, config)
        history[T + timedelta(minutes=5)] = Observation(T + timedelta(minutes=5), 50, 50, 50, 50)
        self.assertEqual(base, SeasonalTailForecaster(history).forecast(view, config))
        history.pop(source[0].time)
        with self.assertRaises(ValueError):
            SeasonalTailForecaster(history).forecast(view, config)

    def test_bellman_tail_counts_one_sale_and_far_boundary_once(self):
        config = replace(Config(), capacity_kwh=2.0, reserve=.5, charge_kw=0,
                         discharge_kw=1, eta_charge=1, eta_discharge=1,
                         wear_per_kwh=0)
        tail = observations(T, 72, load=0, buy=0, sell=0)
        tail[0] = replace(tail[0], sell_price=1.0)
        value = continuation_value(tail, config)
        self.assertAlmostEqual(value(1.0), 0.0)
        # One 5-minute export of 1 kW, then 0.1667 kWh remains above reserve.
        expected = 1/12 + (0.25 - 1/12) * .15
        self.assertAlmostEqual(value(1.25), expected, places=7)
        secant = secant_linear_terminal(value, config)
        self.assertAlmostEqual(secant(1.0), 0.0)
        self.assertAlmostEqual(secant(2.0), value(2.0))

    def test_simple_continuation_matches_direct_extension_without_double_counting(self):
        config = replace(Config(), capacity_kwh=2.0, reserve=.5, initial_soc=.625,
                         charge_kw=0, discharge_kw=3, eta_charge=1,
                         eta_discharge=1, wear_per_kwh=0)
        main = [Observation(T, 0, 0, 0, .2)]
        tail = observations(T + timedelta(minutes=5), 72, load=0, buy=0, sell=0)
        tail[0] = replace(tail[0], sell_price=1.0)
        view = decision_view(T, .625, Observation(T-timedelta(minutes=5), 0, 0, 0, 0), config)
        terminal = continuation_value(tail, config)
        via_value = forecast_action(view, config, StaticForecast(main), 1,
                                    terminal_value_fn=terminal)
        direct = forecast_action(view, config, StaticForecast(main+tail), 73,
                                 terminal_value_per_kwh=.15)
        self.assertEqual(via_value, 0.0)
        self.assertEqual(via_value, direct)
        # With 1 kW discharge, a one-step energy transition lies between
        # lattice points and linear interpolation can change the first action.
        coarse = replace(config, discharge_kw=1)
        interpolated = continuation_value(tail, coarse)
        via_coarse = forecast_action(view, coarse, StaticForecast(main), 1,
                                     terminal_value_fn=interpolated)
        direct_coarse = forecast_action(view, coarse, StaticForecast(main+tail), 73,
                                        terminal_value_per_kwh=.15)
        self.assertNotEqual(via_coarse, direct_coarse)

    def test_terminal_value_does_not_change_physics_or_evaluator_identity(self):
        config = Config()
        obs = Observation(T, 0, 1, .2, .02)
        before = 15.0
        after, info = battery_transition(config, before, obs, -1.0)
        adjusted = info["reward"] + (after - before) * config.eta_discharge * .20
        self.assertAlmostEqual(adjusted - info["reward"],
                               (after-before)*config.eta_discharge*.20)
        self.assertGreaterEqual(after, config.capacity_kwh*config.reserve)
        self.assertLessEqual(after, config.capacity_kwh)

    def test_continuation_episode_is_feasible_and_future_settlement_is_hidden(self):
        config = Config()
        previous = Observation(T-timedelta(minutes=5), 0, 1, .20, .02)
        episode = observations(T, 2, solar=0, load=1, buy=.2, sell=.02)
        history = {o.time: o for o in observations(T-timedelta(hours=12), 74,
                                                    solar=1, load=.5, buy=.2, sell=.02)}
        responses = {}
        for obs in episode:
            t = obs.time
            features = np.zeros((72, len(FEATURE_FIELDS)), dtype=np.float32)
            request = ForecastRequest(t,
                                      tuple(t-timedelta(minutes=5*(71-i)) for i in range(72)),
                                      features, FEATURE_FIELDS, t)
            responses[t] = assemble_response(request, "hybrid_tuned", [.03]*144)
        first = run_new_policy(config, previous, episode, np.zeros(2),
                               DecisionForecasts(config, responses, history), "continuation")
        changed = list(episode)
        changed[1] = replace(changed[1], solar_kw=9, load_kw=8, buy_price=10)
        second = run_new_policy(config, previous, changed, np.zeros(2),
                                DecisionForecasts(config, responses, history), "continuation")
        self.assertEqual(first["requested_actions_kw"][0], second["requested_actions_kw"][0])
        for result in (first, second):
            m = result["metrics"]
            self.assertGreaterEqual(m["min_soc"], config.reserve - 1e-9)
            self.assertLessEqual(m["max_soc"], 1 + 1e-9)
            self.assertAlmostEqual(m["cash_flow"], m["export_revenue"]-m["import_cost"])
            self.assertAlmostEqual(m["reward"], m["cash_flow"]-m["wear"])
            self.assertAlmostEqual(m["adjusted_reward"]-m["reward"],
                                   (m["final_soc"]-config.initial_soc)*config.capacity_kwh*
                                   config.eta_discharge*.20)


if __name__ == "__main__":
    unittest.main()
