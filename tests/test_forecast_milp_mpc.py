"""Bounded MILP controller, same-objective and causal-fallback fixtures."""

import unittest
from dataclasses import replace
from datetime import datetime,timedelta,timezone
from unittest.mock import patch

from solaralpha.decision_time import decision_view
from solaralpha.forecast_milp_mpc import ForecastMilpMPC,validate_trajectory
from solaralpha.mpc_agent import forecast_action
from solaralpha.perfect_foresight import NoFeasibleIncumbentError,optimize_episode
from solaralpha.solar_sim import Config,Observation,battery_transition


START=datetime(2025,2,10,tzinfo=timezone.utc)


class FixedProvider:
    def __init__(self,values):
        self.values=values
        self.calls=0

    def forecast(self,view,config,horizon):
        self.calls+=1
        return self.values[:horizon]


def forecast(first_buy=-.5):
    return [Observation(START+timedelta(minutes=5*i),0.,0.,
                        first_buy if i==0 else .17,-.01) for i in range(144)]


class ForecastMilpTests(unittest.TestCase):
    def test_explicit_solver_threads_after_default_solver(self):
        # HiGHS initialises its scheduler globally; order within a test
        # process must not make an explicitly single-threaded solve fail.
        values=forecast()[:2]
        self.assertTrue(optimize_episode(Config(),values,time_limit_s=2.).replay_agrees)
        self.assertTrue(optimize_episode(Config(),values,time_limit_s=2.,threads=1).replay_agrees)

    def test_trajectory_validation_and_future_change_is_not_input(self):
        c=Config()
        previous=Observation(START-timedelta(minutes=5),0.,1.,.2,.02)
        view=decision_view(START,.99,previous,c)
        values=forecast()
        self.assertTrue(validate_trajectory(view,c,values))
        altered=list(values)
        altered[10]=replace(altered[10],time=altered[10].time+timedelta(minutes=5))
        self.assertFalse(validate_trajectory(view,c,altered))
        # No current settlement observation is passed to the controller.
        a=ForecastMilpMPC(FixedProvider(values),time_limit_s=2.)(view,c,0)
        b=ForecastMilpMPC(FixedProvider(values),time_limit_s=2.)(view,c,0)
        self.assertAlmostEqual(a,b,places=7)

    def test_continuous_action_replays_and_terminal_objective(self):
        c=replace(Config(),initial_soc=.99)
        values=forecast()
        solved=optimize_episode(c,values,time_limit_s=2.,mip_abs_gap=.001,
                                threads=1,terminal_value_per_kwh=.15)
        self.assertTrue(solved.replay_agrees)
        self.assertGreater(solved.actions_kw[0],0.)
        self.assertLess(solved.actions_kw[0],c.charge_kw)
        self.assertAlmostEqual(solved.actions_kw[0],solved.rows[0][1]["power_kw"],places=6)
        self.assertAlmostEqual(solved.objective+c.capacity_kwh*c.initial_soc*.95*.15,
            solved.metrics["reward"]+c.capacity_kwh*solved.metrics["final_soc"]*.95*.15,
            places=5)

    def test_fixed_first_action_and_no_future_terminal_constraint(self):
        c=Config()
        values=forecast()[:2]
        free=optimize_episode(c,values,time_limit_s=2.,threads=1,
                              terminal_value_per_kwh=.15)
        fixed=optimize_episode(c,values,time_limit_s=2.,threads=1,
                               terminal_value_per_kwh=.15,fixed_first_action_kw=0.)
        self.assertTrue(fixed.replay_agrees)
        self.assertAlmostEqual(fixed.rows[0][1]["power_kw"],0.,places=7)
        self.assertLessEqual(fixed.objective,free.objective+1e-6)
        self.assertNotAlmostEqual(free.metrics["final_soc"],c.initial_soc,places=5)

    def test_no_incumbent_falls_back_to_unchanged_dp_on_same_forecast(self):
        c=Config()
        previous=Observation(START-timedelta(minutes=5),0.,1.,.2,.02)
        view=decision_view(START,.5,previous,c)
        values=forecast()
        expected=forecast_action(view,c,FixedProvider(values),144,.25,.15)
        controller=ForecastMilpMPC(FixedProvider(values),time_limit_s=.01)
        with patch("solaralpha.forecast_milp_mpc.optimize_episode",
                   side_effect=NoFeasibleIncumbentError("kTimeLimit",1.,.01,1.)):
            action=controller(view,c,0)
        self.assertEqual(action,expected)
        self.assertEqual(controller.records[0]["fallback_reason"],"no_feasible_incumbent")
        self.assertTrue(controller.records[0]["fallback"])

    def test_invalid_price_and_physical_first_action(self):
        c=Config()
        previous=Observation(START-timedelta(minutes=5),0.,1.,.2,.02)
        view=decision_view(START,.5,previous,c)
        values=forecast()
        controller=ForecastMilpMPC(FixedProvider(values),time_limit_s=2.)
        request=controller(view,c,0)
        _,info=battery_transition(c,view.soc*c.capacity_kwh,values[0],request)
        self.assertAlmostEqual(request,info["power_kw"],places=5)
        self.assertFalse(controller.records[0]["fallback"])
        bad=list(values)
        bad[0]=replace(bad[0],buy_price=float("nan"))
        self.assertFalse(validate_trajectory(view,c,bad))
        corrupt=ForecastMilpMPC(FixedProvider(bad),time_limit_s=2.)
        self.assertEqual(corrupt(view,c,0),0.)
        self.assertEqual(corrupt.records[0]["fallback_reason"],"invalid_forecast_hold")


if __name__=="__main__":
    unittest.main()
