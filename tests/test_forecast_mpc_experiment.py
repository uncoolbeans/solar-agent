"""Decision-time and accounting safeguards for the offline financial runner."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.forecast_mpc_experiment import (
    HORIZON, PriceForecastProvider, _enrich, build_requests, evaluate_day,
    hybrid_prices, safe_model_response,
)
from solaralpha.forecasting import persistence_forecast
from solaralpha.mpc_agent import forecast_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.price_forecasting.features import FEATURE_FIELDS, PricePoint
from solaralpha.price_forecasting.full_horizon_interface import (
    ForecastRequest, assemble_response,
)
from solaralpha.solar_sim import Config, Observation
from solaralpha.tariffs import ILLUSTRATIVE_SPOT_LINKED


UTC = timezone.utc


def request_at(t, latest=0.10):
    x = np.zeros((72, len(FEATURE_FIELDS)), dtype=np.float32)
    x[-1, FEATURE_FIELDS.index("price_lag_5m_aud_per_kwh")] = latest
    return ForecastRequest(t, tuple(t - timedelta(minutes=5 * (71 - i)) for i in range(72)),
                           x, FEATURE_FIELDS, t)


class TestForecastMPC(unittest.TestCase):
    def test_alignment_tariffs_and_identical_solar_load(self):
        t = datetime(2025, 7, 4, tzinfo=UTC)
        response = assemble_response(request_at(t), "direct", [0.4] * HORIZON)
        view = decision_view(t, 0.5, Observation(t - timedelta(minutes=5), 2, 1, 0.27, 0.09), Config())
        provider = PriceForecastProvider({t: response})
        forecast = provider.forecast(view, Config(), HORIZON)
        baseline = persistence_forecast(view, Config(), HORIZON)
        self.assertEqual(len(forecast), HORIZON)
        self.assertEqual(tuple(x.time for x in forecast), response.target_interval_starts_utc)
        self.assertEqual([(x.solar_kw, x.load_kw) for x in forecast],
                         [(x.solar_kw, x.load_kw) for x in baseline])
        self.assertEqual((forecast[0].buy_price, forecast[0].sell_price),
                         ILLUSTRATIVE_SPOT_LINKED.prices(0.4))

    def test_failure_stale_and_missing_forecasts_use_safe_persistence(self):
        t = datetime(2025, 7, 4, tzinfo=UTC)
        request = request_at(t)
        good = assemble_response(request, "direct", [0.4] * HORIZON)
        stale = replace(good, input_valid=False)
        previous = Observation(t - timedelta(minutes=5), 1, 2, 0.27, 0.09)
        view = decision_view(t, 0.5, previous, Config())
        for response in (None, stale, replace(good, target_interval_starts_utc=good.target_interval_starts_utc[::-1])):
            with self.subTest(response=response is not None):
                provider = PriceForecastProvider({t: response})
                self.assertEqual(provider.forecast(view, Config(), HORIZON),
                                 persistence_forecast(view, Config(), HORIZON))
                self.assertEqual(provider.fallbacks, 1)
        class Broken:
            def forecast(self, _request):
                raise RuntimeError("test failure")
        self.assertIsNone(safe_model_response(Broken(), request)[0])

    def test_hybrid_uses_frozen_choice_positions(self):
        direct = tuple(float(i) for i in range(HORIZON))
        choices = ("persistence", "direct") + ("direct",) * (HORIZON - 2)
        result = hybrid_prices(direct, -1.0, choices)
        self.assertEqual(result[:3], (-1.0, 1.0, 2.0))

    def test_future_price_change_cannot_change_earlier_features(self):
        from solaralpha.historical_pipeline import sydney_zone
        zone = sydney_zone()
        start = datetime(2025, 6, 26, tzinfo=zone).astimezone(UTC)
        points = []
        for i in range(2700):
            utc = start + timedelta(minutes=5 * i)
            local = utc.astimezone(zone)
            points.append(PricePoint(utc, local, 0.1 + i * 1e-5, 7000.0,
                                     "validation", False, local.fold))
        base, _ = build_requests(points, ("2025-07-04",))
        first_index = int((datetime(2025, 7, 4, tzinfo=zone).astimezone(UTC) - start)
                          / timedelta(minutes=5))
        modified = list(points)
        modified[first_index + 5] = replace(modified[first_index + 5],
                                             price_aud_per_kwh=10.0)
        changed, _ = build_requests(modified, ("2025-07-04",))
        np.testing.assert_array_equal(base["2025-07-04"][0].feature_history,
                                      changed["2025-07-04"][0].feature_history)
        self.assertNotEqual(base["2025-07-04"][6].feature_history[-1, 10],
                            changed["2025-07-04"][6].feature_history[-1, 10])

    def test_settlement_uses_actual_prices_and_only_first_action(self):
        c = Config()
        t = datetime(2025, 7, 4, tzinfo=UTC)
        previous = Observation(t - timedelta(minutes=5), 0.0, 1.0, 0.27, 0.09)
        actual = [Observation(t, 0.0, 1.0, 1.17, 0.99)]
        provider = PriceForecastProvider({t: assemble_response(request_at(t), "direct", [0.02] * HORIZON)})
        metrics, rows = run_episode(c, actual,
                                    lambda view, config, index: forecast_action(
                                        view, config, provider, HORIZON),
                                    initial_previous=previous)
        self.assertEqual(len(rows), 1)
        self.assertEqual(provider.fallbacks, 0)
        self.assertAlmostEqual(metrics["cash_flow"],
                               rows[0][1]["export_revenue"] - rows[0][1]["import_cost"])
        self.assertAlmostEqual(rows[0][1]["import_cost"],
                               rows[0][1]["import_kwh"] * actual[0].buy_price)

    def test_matched_policies_and_physical_accounting(self):
        c = Config()
        t = datetime(2025, 7, 4, tzinfo=UTC)
        previous = Observation(t - timedelta(minutes=5), 0.0, 1.0, 0.27, 0.09)
        episode = [Observation(t + timedelta(minutes=5 * i), 0.0, 1.0, 0.27, 0.09)
                   for i in range(2)]
        predictions = {name: {obs.time: assemble_response(request_at(obs.time), name, [0.10] * HORIZON)
                              for obs in episode}
                       for name in ("direct", "hybrid_fixed", "hybrid_tuned", "tcn")}
        results = evaluate_day(c, episode, previous, np.asarray([0.1, 0.1]),
                               predictions, include_optimum=False)
        self.assertAlmostEqual(results["direct"]["metrics"]["adjusted_reward"],
                               results["persistence_mpc"]["metrics"]["adjusted_reward"])
        for entry in results.values():
            m = entry["metrics"]
            self.assertAlmostEqual(m["cash_flow"], m["export_revenue"] - m["import_cost"])
            self.assertAlmostEqual(m["reward"], m["cash_flow"] - m["wear"])
            self.assertGreaterEqual(m["min_soc"], c.reserve - 1e-9)
            self.assertLessEqual(m["max_soc"], 1.0 + 1e-9)
            self.assertAlmostEqual(m["equivalent_full_cycles"],
                                   m["throughput_kwh"] / (2 * c.capacity_kwh))
            self.assertEqual(len(entry["trace"]), len(episode))


if __name__ == "__main__":
    unittest.main()
