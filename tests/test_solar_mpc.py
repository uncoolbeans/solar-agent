"""Decision-time and physical safeguards for the offline solar/MPC comparison."""

import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from solaralpha.decision_time import decision_view
from solaralpha.historical_pipeline import ROOT
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH, forecast_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_forecasting.dataset import bound_forecast
from solaralpha.solar_forecasting.interface import (
    SolarForecaster, SolarRequest, SolarResponse, target_times,
)
from solaralpha.solar_mpc_experiment import (
    EVALUATOR_VALUE, HORIZON, INTERNAL_VALUE, OfflineSolarOracleProvider,
    SolarPriceProvider, choose_crossover, freeze_crossover, validated_solar,
)
from solaralpha.solar_sim import Config, Observation


def fixtures():
    config = Config()
    t = datetime(2025, 7, 4, tzinfo=timezone.utc)
    previous = Observation(t-timedelta(minutes=5), 2.0, 1.0, .25, .07)
    view = decision_view(t, .5, previous, config)
    prices = SimpleNamespace(input_valid=True, unit="AUD/kWh", decision_start_utc=t,
                             target_interval_starts_utc=target_times(t),
                             predicted_wholesale_aud_per_kwh=(.08,)*HORIZON)
    solar = SolarResponse(t, target_times(t), (3.0,)*HORIZON,
                          "solar_xgb_v1", 0.0, True, "fresh")
    return config, t, view, prices, solar


class SolarMPCSafetyTests(unittest.TestCase):
    def test_fixed_controller_configuration(self):
        self.assertEqual(HORIZON, 144)
        self.assertEqual(DEFAULT_ENERGY_BIN_KWH, .25)
        self.assertEqual(INTERNAL_VALUE, .15)
        self.assertEqual(EVALUATOR_VALUE, .20)

    def test_tuning_only_crossover_rule(self):
        clear = np.full(144, .4)
        xgb = np.full(144, .3)
        clear[:12] = .1
        xgb[:12] = .6
        metrics = {"clear_adjusted_persistence": {"per_horizon_mae_kw": clear.tolist()},
                   "solar_xgb_v1": {"per_horizon_mae_kw": xgb.tolist()}}
        decision = choose_crossover(metrics)
        self.assertTrue(decision["constructed"])
        self.assertEqual(decision["crossover_steps"], 12)
        no_gain = {"clear_adjusted_persistence": {"per_horizon_mae_kw": [.3]*144},
                   "solar_xgb_v1": {"per_horizon_mae_kw": [.3]*144}}
        self.assertFalse(choose_crossover(no_gain)["constructed"])

    def test_frozen_saved_selection_refuses_mutation(self):
        path = ROOT/"tests/_solar_mpc_selection_test.json"
        try:
            selected = freeze_crossover(path)
            self.assertEqual(freeze_crossover(path), selected)
            changed = dict(selected)
            changed["decision"] = {"constructed": False}
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(ValueError):
                freeze_crossover(path)
        finally:
            path.unlink(missing_ok=True)

    def test_exact_order_bounds_and_freshness(self):
        _, t, _, _, solar = fixtures()
        self.assertEqual(len(validated_solar(solar, t, "solar_xgb_v1")), 144)
        self.assertIsNone(validated_solar(replace(solar, input_valid=False), t,
                                          "solar_xgb_v1"))
        self.assertIsNone(validated_solar(replace(solar, predicted_solar_kw=(11.0,)*144),
                                          t, "solar_xgb_v1"))
        self.assertIsNone(validated_solar(replace(solar,
            target_interval_starts_utc=tuple(reversed(solar.target_interval_starts_utc))),
            t, "solar_xgb_v1"))
        self.assertIsNone(validated_solar(solar, t+timedelta(minutes=5), "solar_xgb_v1"))

    def test_night_mask_is_separate_from_original_persistence(self):
        raw = np.array([2.0, 2.0])
        masked = bound_forecast(raw, np.array([1.0, 0.0]))
        self.assertEqual(list(masked), [2.0, 0.0])
        self.assertNotEqual(list(raw), list(masked))

    def test_adapter_fallback_and_price_settlement_isolation(self):
        config, t, view, price, solar = fixtures()
        provider = SolarPriceProvider({t: price}, {t: solar}, "solar_xgb_v1")
        forecast = provider.forecast(view, config, 144)
        self.assertEqual(forecast[0].solar_kw, 3.0)
        self.assertAlmostEqual(forecast[0].buy_price, .08 + .17)
        self.assertAlmostEqual(forecast[0].load_kw, 1.0)
        self.assertEqual(provider.solar_fallbacks, 0)
        stale = SolarPriceProvider({t: price}, {t: replace(solar, input_valid=False)},
                                   "solar_xgb_v1")
        self.assertEqual(stale.forecast(view, config, 144)[0].solar_kw, 2.0)
        self.assertEqual(stale.solar_fallbacks, 1)
        # Forecast price and solar do not replace the actual BatteryEnv observation.
        actual = Observation(t, .5, 1.0, .4, .2)
        self.assertNotEqual(actual.solar_kw, forecast[0].solar_kw)
        self.assertNotEqual(actual.buy_price, forecast[0].buy_price)

    def test_only_offline_oracle_sees_future_and_edge_falls_back(self):
        config, t, view, price, solar = fixtures()
        ordinary = SolarPriceProvider({t: price}, {t: solar}, "solar_xgb_v1")
        before = ordinary.forecast(view, config, 144)
        episode = [Observation(t, 6.0, 1.0, .4, .2)]
        oracle = OfflineSolarOracleProvider({t: price}, episode, 0)
        predicted = oracle.forecast(view, config, 144)
        self.assertEqual(predicted[0].solar_kw, 6.0)
        self.assertEqual(predicted[1].solar_kw, 2.0)
        self.assertEqual(predicted[1].buy_price, before[1].buy_price)
        episode[0] = replace(episode[0], solar_kw=9.0)
        self.assertEqual(ordinary.forecast(view, config, 144), before)
        self.assertEqual(oracle.forecast(view, config, 144)[0].solar_kw, 9.0)

    def test_batched_saved_interface_matches_single_contract(self):
        class ConstantModel:
            def __init__(self):
                self.calls = 0

            def predict(self, features):
                self.calls += 1
                return np.full(len(features), 2.0, dtype=np.float32)

        model = ConstantModel()
        forecaster = SolarForecaster(np.zeros(288), model)
        t = datetime(2025, 7, 4, 0, 0, tzinfo=timezone.utc)
        requests = [SolarRequest(t+timedelta(minutes=5*i),
                                 t+timedelta(minutes=5*i)-timedelta(hours=25),
                                 (1.0,)*300, t+timedelta(minutes=5*i))
                    for i in range(2)]
        combined = forecaster.forecast_many(requests)
        self.assertEqual(model.calls, 1)
        self.assertEqual(len(combined), 2)
        self.assertEqual(combined, [forecaster.forecast(r) for r in requests])

    def test_forecast_action_ignores_unseen_settlement_change(self):
        config, t, _, price, solar = fixtures()
        previous = Observation(t-timedelta(minutes=5), 2.0, 1.0, .25, .07)
        def replay(actual_solar):
            provider = SolarPriceProvider({t: price}, {t: solar}, "solar_xgb_v1")
            requested = []
            def controller(view, c, index):
                action = forecast_action(view, c, provider, HORIZON,
                                         DEFAULT_ENERGY_BIN_KWH, INTERNAL_VALUE)
                requested.append(action)
                return action
            metrics, _ = run_episode(config, [Observation(t, actual_solar, 1.0, .4, .2)],
                                     controller, EVALUATOR_VALUE, previous)
            return requested[0], metrics["reward"]
        first_action, first_reward = replay(.5)
        changed_action, changed_reward = replay(8.0)
        self.assertEqual(first_action, changed_action)
        self.assertNotEqual(first_reward, changed_reward)


if __name__ == "__main__":
    unittest.main()
