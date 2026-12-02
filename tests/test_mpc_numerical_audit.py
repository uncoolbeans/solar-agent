"""Objective normalization and bounded MPC audit regression checks."""

import json
import unittest
from dataclasses import replace
from datetime import datetime,timedelta,timezone

from solaralpha.historical_pipeline import ROOT
from solaralpha.mpc_numerical_audit import RESULT, trace_plan
from solaralpha.perfect_foresight import optimize_episode
from solaralpha.solar_sim import Config, Observation
from solaralpha.terminal_valuation import continuation_value


T=datetime(2025,9,20,tzinfo=timezone.utc)


class NumericalAuditTests(unittest.TestCase):
    def test_normalized_direct_and_continuation_match_grid_aligned_hand_case(self):
        c=replace(Config(),capacity_kwh=2,reserve=.5,initial_soc=.625,
                  charge_kw=0,discharge_kw=0,eta_charge=1,eta_discharge=1)
        main=[Observation(T,0,0,0,0)]
        tail=[Observation(T+timedelta(minutes=5*(i+1)),0,0,0,0) for i in range(72)]
        value,reserve_constant=continuation_value(tail,c,return_reserve_value=True)
        direct=trace_plan(c,1.25,main+tail,.25,None,normalization=reserve_constant)
        continuation=trace_plan(c,1.25,main,.25,value)
        self.assertAlmostEqual(direct["predicted_objective_normalized_aud"],
                               continuation["predicted_objective_normalized_aud"],places=9)
        self.assertEqual(direct["requested_kw"],continuation["requested_kw"])

    def test_continuous_reference_respects_custom_terminal_and_replays(self):
        c=replace(Config(),capacity_kwh=2,reserve=.5,initial_soc=.625,
                  charge_kw=0,discharge_kw=0,eta_charge=1,eta_discharge=1)
        obs=[Observation(T,0,0,.2,.1)]
        old=optimize_episode(c,obs,terminal_value_per_kwh=.20)
        new=optimize_episode(c,obs,terminal_value_per_kwh=.15)
        self.assertTrue(old.proven_optimal and new.proven_optimal)
        self.assertTrue(old.replay_agrees and new.replay_agrees)
        self.assertAlmostEqual(old.objective,new.objective)
        self.assertAlmostEqual(new.metrics["adjusted_reward"],new.objective,places=7)

    def test_saved_same_state_audit_exposes_bounded_pruning_loss(self):
        cases=json.loads(RESULT.read_text(encoding="utf-8"))["cases"]
        self.assertEqual(len(cases),6)
        capped=cases["capped:2025-11-26"]["resolutions"]
        coarse=capped["0.25"]["continuation_12h"]
        self.assertLess(coarse["next_best_first_gap_aud"],0)
        self.assertGreater(coarse["two_survivors_per_bin"]["predicted_objective_normalized_aud"],
                           coarse["predicted_objective_normalized_aud"])
        self.assertNotEqual(coarse["requested_kw"],capped["0.25"]["direct_18h"]["requested_kw"])
        self.assertEqual(capped["0.125"]["continuation_12h"]["requested_kw"],
                         capped["0.125"]["direct_18h"]["requested_kw"])
        self.assertTrue(cases["observed:2025-09-20"]["continuous_milp"]["proven_optimal"])


if __name__=="__main__":
    unittest.main()
