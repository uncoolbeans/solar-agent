"""Small, synthetic safeguards for the offline controller diagnostics."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.forecast_mpc_experiment import HORIZON, PriceForecastProvider
from solaralpha.forecasting import persistence_forecast
from solaralpha.mpc_bottleneck import (
    EVALUATE_WINDOWS, TUNE_WINDOWS, OfflineAblationForecaster, OracleInputs,
    _best_tuning, day_pair, run_policy,
)
from solaralpha.price_forecasting.features import FEATURE_FIELDS
from solaralpha.price_forecasting.full_horizon_interface import ForecastRequest, assemble_response
from solaralpha.solar_sim import Config, Observation


T = datetime(2025, 7, 4, tzinfo=timezone.utc)


def response_at(t=T):
    history = np.zeros((72, len(FEATURE_FIELDS)), dtype=np.float32)
    request = ForecastRequest(t, tuple(t - timedelta(minutes=5 * (71 - i)) for i in range(72)),
                              history, FEATURE_FIELDS, t)
    return assemble_response(request, "hybrid_tuned", [0.10 + i / 1000 for i in range(HORIZON)])


class TestMPCBottleneck(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.previous = Observation(T - timedelta(minutes=5), 1.0, 2.0, 0.27, 0.09)
        self.view = decision_view(T, 0.5, self.previous, self.config)
        self.episode = [Observation(T + timedelta(minutes=5 * i), 3.0 + i,
                                    4.0 + i, 0.37 + i, 0.19 + i) for i in range(2)]
        self.response = response_at()

    def test_independent_oracle_fields_and_boundary_padding(self):
        baseline = OfflineAblationForecaster(self.episode, 0, self.response,
                                              OracleInputs()).forecast(self.view, self.config, 3)
        for oracle, fields in ((OracleInputs(price=True), ("buy_price", "sell_price")),
                               (OracleInputs(solar=True), ("solar_kw",)),
                               (OracleInputs(load=True), ("load_kw",)),
                               (OracleInputs(solar=True, load=True), ("solar_kw", "load_kw"))):
            with self.subTest(oracle=oracle):
                result = OfflineAblationForecaster(self.episode, 0, self.response,
                                                    oracle).forecast(self.view, self.config, 3)
                for field in ("buy_price", "sell_price", "solar_kw", "load_kw"):
                    expected = getattr(self.episode[0] if field in fields else baseline[0], field)
                    self.assertEqual(getattr(result[0], field), expected)
                # No recorded future value is available after the episode.
                expected_padding = persistence_forecast(self.view, self.config, 3)[2]
                for field in fields:
                    reference = baseline[2] if field in ("buy_price", "sell_price") else expected_padding
                    self.assertEqual(getattr(result[2], field), getattr(reference, field))

    def test_future_truth_does_not_change_ordinary_forecast(self):
        a = OfflineAblationForecaster(self.episode, 0, self.response,
                                      OracleInputs()).forecast(self.view, self.config, 2)
        modified = [replace(self.episode[0], solar_kw=50, load_kw=50, buy_price=50),
                    self.episode[1]]
        b = OfflineAblationForecaster(modified, 0, self.response,
                                      OracleInputs()).forecast(self.view, self.config, 2)
        self.assertEqual(a, b)

    def test_existing_full_forecast_works_with_exact_short_prefix(self):
        provider = PriceForecastProvider({T: self.response})
        short = provider.forecast(self.view, self.config, 12)
        full = provider.forecast(self.view, self.config, HORIZON)
        self.assertEqual(short, full[:12])
        self.assertEqual(provider.fallbacks, 0)
        malformed = replace(self.response,
                            target_interval_starts_utc=self.response.target_interval_starts_utc[1:])
        fallback = PriceForecastProvider({T: malformed})
        self.assertEqual(fallback.forecast(self.view, self.config, 12),
                         persistence_forecast(self.view, self.config, 12))
        self.assertEqual(fallback.fallbacks, 1)

    def test_internal_terminal_value_does_not_change_evaluation_formula(self):
        with patch("solaralpha.mpc_bottleneck.forecast_action", return_value=0.0) as action:
            low = run_policy(self.config, self.episode, self.previous, np.zeros(2),
                             {T: self.response}, horizon=12, internal_value=0.0)
            high = run_policy(self.config, self.episode, self.previous, np.zeros(2),
                              {T: self.response}, horizon=12, internal_value=0.2)
        self.assertEqual(action.call_args.args[-1], 0.2)
        self.assertEqual(low["metrics"]["adjusted_reward"], high["metrics"]["adjusted_reward"])
        for result in (low, high):
            m = result["metrics"]
            expected = (m["reward"] + (m["final_soc"] - self.config.initial_soc)
                        * self.config.capacity_kwh * self.config.eta_discharge * 0.2)
            self.assertAlmostEqual(m["adjusted_reward"], expected)

    def test_internal_value_can_change_action_without_changing_evaluator_value(self):
        response = replace(self.response,
                           predicted_wholesale_aud_per_kwh=(0.03,) * HORIZON)
        observation = [Observation(T, 0.0, 1.0, 0.20, 0.02)]
        prior = replace(self.previous, solar_kw=0.0, load_kw=1.0,
                        buy_price=0.20, sell_price=0.02)
        low = run_policy(self.config, observation, prior, np.zeros(1),
                         {T: response}, horizon=1, internal_value=0.0)
        high = run_policy(self.config, observation, prior, np.zeros(1),
                          {T: response}, horizon=1, internal_value=0.2)
        self.assertEqual(low["trace"][0]["action_kw"], -1.0)
        self.assertEqual(high["trace"][0]["action_kw"], 0.0)
        for result in (low, high):
            m = result["metrics"]
            self.assertAlmostEqual(m["adjusted_reward"] - m["reward"],
                                   (m["final_soc"] - self.config.initial_soc)
                                   * self.config.capacity_kwh * self.config.eta_discharge * .20)

    def test_forecast_and_settlement_are_separate(self):
        response = {T: self.response}
        first = [replace(self.episode[0], solar_kw=0.0)]
        altered = [replace(first[0], buy_price=5.0, sell_price=5.0)]
        a = run_policy(self.config, first, self.previous, np.zeros(1), response, horizon=12)
        b = run_policy(self.config, altered, self.previous, np.zeros(1), response, horizon=12)
        self.assertEqual(a["requested_actions_kw"], b["requested_actions_kw"])
        self.assertNotEqual(a["metrics"]["cash_flow"], b["metrics"]["cash_flow"])

    def test_tuning_choice_uses_only_tuning_windows_and_defined_tie_break(self):
        entries = {window: {str(value): {"metrics": {"adjusted_reward": score,
                                                      "throughput_kwh": throughput}}
                            for value, score, throughput in ((0.0, 1.0, 3.0),
                                                              (0.2, 1.002, 4.0))}
                   for window in TUNE_WINDOWS}
        self.assertEqual(_best_tuning(entries, (0.0, 0.2))["selected"], 0.0)
        for window in TUNE_WINDOWS:
            entries[window]["0.2"]["metrics"]["adjusted_reward"] = 1.1
        self.assertEqual(_best_tuning(entries, (0.0, 0.2))["selected"], 0.2)
        self.assertTrue(all(day_pair(start)[1] < "2025-07-01" for start in TUNE_WINDOWS))
        self.assertTrue(all("2025-07-01" <= start and day_pair(start)[1] < "2025-12-01"
                            for start in EVALUATE_WINDOWS))
        self.assertNotIn("2025-01-13", TUNE_WINDOWS)


if __name__ == "__main__":
    unittest.main()
