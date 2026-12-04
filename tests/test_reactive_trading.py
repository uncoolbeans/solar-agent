"""Causal reactive-layer tests on small simulator fixtures."""

import unittest
from datetime import datetime, timedelta, timezone

from solaralpha.decision_time import DecisionView
from solaralpha.continuous_financial import PROVISIONAL_POLICY, PERSISTENCE_BENCHMARK_POLICY
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.reactive_trading import ReactiveController, choose_reaction
from solaralpha.solar_sim import Config, Observation, battery_transition


START = datetime(2025, 2, 1, tzinfo=timezone.utc)


def view(i, buy=.27, sell=.09, *, soc=.8, solar=0., load=1.):
    t = START + timedelta(minutes=5*i)
    return DecisionView(t, soc, t, solar, load, buy, sell)


class ReactiveTradingTests(unittest.TestCase):
    def test_reviewed_provisional_controller_pointer(self):
        self.assertEqual(PROVISIONAL_POLICY, "combined")
        self.assertEqual(PERSISTENCE_BENCHMARK_POLICY, "original")

    def test_completed_price_only_and_extra_delays(self):
        past = [view(0), view(1, 1.0, .83), view(2)]
        config = Config()
        immediate = choose_reaction(past, config, 0., delay=0)
        delayed = choose_reaction(past, config, 0., delay=1)
        self.assertFalse(immediate.overridden)
        self.assertTrue(delayed.overridden)
        self.assertEqual(delayed.request_kw, -config.discharge_kw)
        self.assertEqual(delayed.price_age_intervals, 2)
        self.assertFalse(choose_reaction(past, config, 0., delay=2).overridden)
        # A later reading cannot retroactively affect the earlier decision.
        self.assertEqual(choose_reaction(past[:2], config, 0.).request_kw,
                         choose_reaction(past[:2]+[view(2, 99., 99.)],
                                         config, 0., delay=1).request_kw)

    def test_confirmation_needs_two_published_prices(self):
        config = Config()
        one = [view(0), view(1, 1., .83)]
        self.assertTrue(choose_reaction(one, config, 0.).overridden)
        self.assertFalse(choose_reaction(one, config, 0., confirmed=True).overridden)
        self.assertTrue(choose_reaction(one+[view(2, 1., .83)], config, 0.,
                                        confirmed=True).overridden)

    def test_physical_limits_and_economic_margin(self):
        config = Config()
        full = [view(0, -.1, -.2, soc=1.)]
        self.assertFalse(choose_reaction(full, config, 0.).overridden)
        reserve = [view(0, 1., .83, soc=config.reserve)]
        self.assertFalse(choose_reaction(reserve, config, 0.).overridden)
        curtailed = [view(0, 1., .83, solar=8., load=0.)]
        self.assertFalse(choose_reaction(curtailed, config, 0.).overridden)
        small = [view(0, .37, .30, soc=.201)]
        self.assertFalse(choose_reaction(small, config, 0.).overridden)

    def test_settlement_is_hidden_and_inactive_path_matches(self):
        config = Config()
        previous = Observation(START-timedelta(minutes=5), 0., 1., .27, .09)
        observations = [Observation(START+timedelta(minutes=5*i), 0., 1.,
                                    .27, .09) for i in range(3)]
        actions = [0., 0., 0.]
        reference, rows = run_episode(config, observations,
                                      lambda _v, _c, i: actions[i], .20, previous)
        controller = ReactiveController(lambda *_: self.fail("Unneeded replan"),
                                        baseline_actions=actions,
                                        baseline_soc=[r[1]["soc"] for r in rows])
        observed, replay = run_episode(config, observations, controller, .20, previous)
        for key in ("cash_flow", "reward", "adjusted_reward", "import_kwh",
                    "export_kwh", "wear", "final_soc"):
            self.assertEqual(reference[key], observed[key])
        self.assertEqual(rows, replay)
        self.assertEqual(controller.reused_baseline_decisions, 3)
        self.assertFalse(controller.reactions[1].overridden)
        # Current truth affects the reward but not the action at that decision.
        altered = list(observations)
        altered[0] = Observation(START, 0., 1., 100., 90.)
        seen = []
        run_episode(config, altered, lambda v, c, i:
                    seen.append(choose_reaction([v], c, 0.).request_kw) or 0.,
                    .20, previous)
        self.assertEqual(seen[0], 0.)

    def test_wear_accounting_for_fixed_action(self):
        config = Config()
        obs = Observation(START, 0., 1., .27, .8)
        _, info = battery_transition(config, 20., obs, -5.)
        discharged = -info["power_kw"]*config.dt
        cash = info["export_revenue"]-info["import_cost"]
        self.assertAlmostEqual(info["reward"], cash-.05*discharged)
        self.assertAlmostEqual(cash-.10*discharged,
                               info["reward"]-.05*discharged)


if __name__ == "__main__":
    unittest.main()
