"""Continuous replay, accounting, closure and new equal-SOC MILP modes."""

import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from solaralpha.continuous_financial import (EPISODES, MAIN_DAYS, closing_request,
                                            load_cache,load_continuous,prepare_cache,case_path)
from solaralpha.perfect_foresight import optimize_episode
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_sim import Config, Observation, battery_transition
from solaralpha.terminal_sensitivity import episode_hash


class ContinuousFinancialTests(unittest.TestCase):
    def test_selected_episodes_carry_one_contiguous_energy_path(self):
        for key in EPISODES:
            previous,main,extension,spot,_=load_continuous(key)
            self.assertEqual(len(main),MAIN_DAYS*288)
            self.assertEqual(len(extension),576)
            self.assertEqual(len(spot),len(main)+len(extension))
            all_rows=[previous,*main,*extension]
            self.assertTrue(all(all_rows[i+1].time-all_rows[i].time==timedelta(minutes=5)
                                for i in range(len(all_rows)-1)))
            self.assertEqual(main[0].time.date().isoformat(),EPISODES[key])

    def test_final_decision_retains_full_ordinary_forecast_horizon(self):
        manifest=prepare_cache()
        previous,main,extension,_,_=load_continuous("feb")
        tables=load_cache("feb",manifest)
        t=main[-1].time.astimezone(timezone.utc)
        for name in ("price","solar_clear","solar_hybrid","demand_xgb","demand_calendar"):
            response=tables[name].get(t)
            self.assertTrue(response.input_valid)
            self.assertEqual(len(response.target_interval_starts_utc),144)
            self.assertEqual(response.target_interval_starts_utc[0],t)
            self.assertEqual(response.target_interval_starts_utc[-1],
                             t+timedelta(minutes=715))
            self.assertGreater(response.target_interval_starts_utc[-1],
                               main[-1].time.astimezone(timezone.utc))
            self.assertLess(response.target_interval_starts_utc[-1],
                            extension[-1].time.astimezone(timezone.utc))

    def test_saved_mpc_soc_carries_through_midnight(self):
        case=json.loads(case_path("feb").read_text(encoding="utf-8"))
        entry=case["policies"]["original"]
        path=Path(entry["trace_file"])
        with np.load(path) as saved:
            soc=saved["soc"].copy()
            action=saved["action_kw"].copy()
        _,main,_,_,_=load_continuous("feb")
        c=Config();prior_energy=[]
        for i in range(288,len(main),288):
            prior=soc[i-1]*c.capacity_kwh
            next_energy,info=battery_transition(c,prior,main[i],float(action[i]))
            self.assertAlmostEqual(next_energy/c.capacity_kwh,soc[i],places=9)
            prior_energy.append(prior)
        self.assertTrue(any(abs(e-c.capacity_kwh*c.initial_soc)>.1 for e in prior_energy))

    def test_saved_combined_accounting_uses_discharge_efficiency(self):
        path="data/derived/combined_mpc_v1/results.json"
        with open(path,encoding="utf-8") as stream:
            saved=json.load(stream)
        c=Config()
        for case in saved["episodes"].values():
            for policy in case["policies"].values():
                m=policy["metrics"]
                self.assertAlmostEqual(m["cash_flow"],m["export_revenue"]-m["import_cost"],places=6)
                self.assertAlmostEqual(m["reward"],m["cash_flow"]-m["wear"],places=6)
                self.assertAlmostEqual(m["adjusted_reward"],
                                       m["reward"]+c.eta_discharge*.20*
                                       (m["final_soc"]-c.initial_soc)*c.capacity_kwh,places=6)

    def test_closing_request_is_causal_and_respects_physics(self):
        c=Config();t=datetime(2025,5,16,tzinfo=timezone.utc)
        current=Observation(t,0.,1.,.20,.05)
        target=c.capacity_kwh*c.initial_soc
        for start in (c.reserve*c.capacity_kwh,27.):
            energy=start
            for i in range(100):
                view=SimpleNamespace(soc=energy/c.capacity_kwh)
                request=closing_request(view,c,target)
                energy,info=battery_transition(c,energy,current,request)
                self.assertLessEqual(abs(info["power_kw"]),c.charge_kw+1e-10)
                if abs(energy-target)<1e-8:
                    break
            self.assertAlmostEqual(energy,target,places=7)
            self.assertEqual(closing_request(SimpleNamespace(soc=energy/c.capacity_kwh),c,target),0.)

    def test_real_48_hour_closure_uses_simulator_transactions(self):
        case=json.loads(case_path("feb").read_text(encoding="utf-8"))
        entry=case["policies"]["decision_self"]
        with np.load(Path(entry["trace_file"])) as saved:
            actions=saved["action_kw"].copy()
        previous,main,extension,_,_=load_continuous("feb")
        c=Config();target=c.capacity_kwh*c.initial_soc
        def controller(view,config,i):
            return (float(actions[i]) if i<len(main) else
                    closing_request(view,config,target))
        full,rows=run_episode(c,main+extension,controller,.20,previous)
        self.assertAlmostEqual(sum(info["reward"] for _,info,_ in rows[:len(main)]),
                               entry["metrics"]["reward"],places=7)
        self.assertAlmostEqual(rows[len(main)-1][1]["soc"],
                               entry["metrics"]["final_soc"],places=8)
        self.assertAlmostEqual(full["final_soc"]*c.capacity_kwh,target,places=5)
        self.assertAlmostEqual(full["adjusted_reward"],full["reward"],places=5)
        self.assertGreater(sum(info["import_cost"] for _,info,_ in rows[len(main):]),0.)

    def test_equal_soc_milp_cash_and_net_objectives(self):
        c=Config()
        t=datetime(2025,2,1,tzinfo=timezone.utc)
        episode=[Observation(t,0.,0.,-.01,-.02),
                 Observation(t+timedelta(minutes=5),0.,0.,.20,0.)]
        cash=optimize_episode(c,episode,objective_mode="cash_equal",time_limit_s=30)
        net=optimize_episode(c,episode,objective_mode="net_equal",time_limit_s=30)
        for result,metric in ((cash,"cash_flow"),(net,"reward")):
            self.assertTrue(result.proven_optimal)
            self.assertTrue(result.replay_agrees)
            self.assertAlmostEqual(result.metrics["final_soc"],c.initial_soc,places=7)
            self.assertAlmostEqual(result.objective,result.metrics[metric],places=7)
            self.assertAlmostEqual(result.objective,result.objective_bound,places=7)
        self.assertGreater(cash.metrics["cash_flow"],net.metrics["cash_flow"]+1e-5)
        self.assertLess(cash.metrics["reward"],net.metrics["reward"]-1e-5)

    def test_all_saved_policies_use_the_same_episode_inputs(self):
        for key in EPISODES:
            case=json.loads(case_path(key).read_text(encoding="utf-8"))
            _,main,_,_,_=load_continuous(key)
            expected=episode_hash(main)
            self.assertEqual(len(case["policies"]),9)
            for entry in case["policies"].values():
                self.assertEqual(entry["source_hash"],expected)
                self.assertEqual(len(entry["daily"]),MAIN_DAYS)
                self.assertEqual(entry["spot_split"]["ordinary"]["intervals"]+
                                 entry["spot_split"]["spike_tagged"]["intervals"],
                                 len(main))

    def test_saved_closure_is_paid_and_equal_energy(self):
        c=Config();target=c.capacity_kwh*c.initial_soc
        for key in EPISODES:
            case=json.loads(case_path(key).read_text(encoding="utf-8"))
            for name,entry in case["policies"].items():
                if name=="no_battery":
                    continue
                closed=entry["closing"]
                self.assertTrue(closed["target_reached"])
                self.assertAlmostEqual(closed["end_energy_kwh"],target,places=5)
                self.assertAlmostEqual(closed["full_cash_flow_aud"],
                                       entry["metrics"]["cash_flow"]+
                                       closed["extension_cash_aud"],places=7)
                self.assertAlmostEqual(closed["full_net_reward_aud"],
                                       entry["metrics"]["reward"]+
                                       closed["extension_net_aud"],places=7)
                self.assertAlmostEqual(closed["full_adjusted_reward_aud"],
                                       closed["full_net_reward_aud"],places=5)

    def test_starting_energy_saved_prefix_is_exact(self):
        path=Path("data/derived/continuous_financial_v1/start_energy_sensitivity.json")
        sensitivity=json.loads(path.read_text(encoding="utf-8"))["cases"]
        for key in ("feb","aug"):
            case=json.loads(case_path(key).read_text(encoding="utf-8"))
            for name in ("original","combined"):
                entry=case["policies"][name]
                with np.load(Path(entry["trace_file"])) as saved:
                    expected=(float(saved["cumulative_cash_aud"][575]),
                              float(saved["cumulative_net_aud"][575]),
                              float(saved["soc"][575]))
                actual=sensitivity[f"{key}:0.5:{name}"]["metrics"]
                for value,reference in zip((actual["cash_flow"],actual["reward"],
                                            actual["final_soc"]),expected):
                    self.assertAlmostEqual(value,reference,places=8)


if __name__=="__main__":
    unittest.main()
