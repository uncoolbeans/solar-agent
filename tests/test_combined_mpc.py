"""Combined decision-time adapter, oracle isolation and frozen selection tests."""

import unittest
import json
from hashlib import sha256
from dataclasses import replace
from datetime import datetime,timedelta,timezone
from types import SimpleNamespace

from solaralpha.combined_forecasting import CombinedProvider,validated_demand
from solaralpha.combined_mpc_experiment import OUTPUT,OfflineEpisodeOracle,_frozen_selection
from solaralpha.decision_time import decision_view
from solaralpha.demand_forecasting.interface import DemandResponse,target_times
from solaralpha.mpc_agent import DEFAULT_ENERGY_BIN_KWH,forecast_action
from solaralpha.oracle_diagnostic import run_episode
from solaralpha.solar_forecasting.interface import SolarResponse
from solaralpha.solar_sim import Config,Observation
from solaralpha.economic_opportunity import SOURCE as SOLAR_RESULT


def fixtures():
    config=Config()
    t=datetime(2025,7,4,tzinfo=timezone.utc)
    previous=Observation(t-timedelta(minutes=5),2.,1.,.25,.07)
    view=decision_view(t,.5,previous,config)
    targets=target_times(t)
    price=SimpleNamespace(input_valid=True,unit="AUD/kWh",decision_start_utc=t,
                          target_interval_starts_utc=targets,
                          predicted_wholesale_aud_per_kwh=(.08,)*144)
    solar=SolarResponse(t,targets,(3.,)*144,"solar_hybrid_tuned",0.,True,"fresh")
    demand=DemandResponse(t,targets,(1.5,)*144,"demand_xgb_v1",0.,True,"fresh")
    return config,t,previous,view,price,solar,demand


class CombinedMPCTests(unittest.TestCase):
    def test_exact_demand_response_validation(self):
        _,t,_,_,_,_,demand=fixtures()
        self.assertEqual(len(validated_demand(demand,t,"demand_xgb_v1")),144)
        self.assertIsNone(validated_demand(replace(demand,input_valid=False),t,"demand_xgb_v1"))
        self.assertIsNone(validated_demand(replace(demand,input_reading_age_minutes=5),t,"demand_xgb_v1"))
        self.assertIsNone(validated_demand(replace(demand,unit="kWh"),t,"demand_xgb_v1"))
        self.assertIsNone(validated_demand(replace(demand,predicted_demand_kw=(21.,)*144),t,"demand_xgb_v1"))
        self.assertIsNone(validated_demand(replace(demand,target_interval_starts_utc=tuple(reversed(demand.target_interval_starts_utc))),t,"demand_xgb_v1"))
        self.assertIsNone(validated_demand(demand,t+timedelta(minutes=5),"demand_xgb_v1"))

    def test_combined_fields_and_independent_fallbacks(self):
        c,t,_,view,price,solar,demand=fixtures()
        provider=CombinedProvider({t:price},{t:solar},"solar_hybrid_tuned",
                                  {t:demand},"demand_xgb_v1")
        forecast=provider.forecast(view,c,144)
        self.assertEqual(forecast[0].solar_kw,3.)
        self.assertEqual(forecast[0].load_kw,1.5)
        self.assertAlmostEqual(forecast[0].buy_price,.25)
        self.assertEqual((provider.price_fallbacks,provider.solar_fallbacks,
                          provider.demand_fallbacks),(0,0,0))
        bad=CombinedProvider({t:price},{t:replace(solar,input_valid=False)},
                             "solar_hybrid_tuned",{t:demand},"demand_xgb_v1")
        forecast=bad.forecast(view,c,144)
        self.assertEqual((forecast[0].solar_kw,forecast[0].load_kw),(2.,1.5))
        self.assertEqual((bad.solar_fallbacks,bad.demand_fallbacks),(1,0))
        bad=CombinedProvider({t:price},{t:solar},"solar_hybrid_tuned",
                             {t:replace(demand,input_valid=False)},"demand_xgb_v1")
        forecast=bad.forecast(view,c,144)
        self.assertEqual((forecast[0].solar_kw,forecast[0].load_kw),(3.,1.))
        self.assertEqual((bad.solar_fallbacks,bad.demand_fallbacks),(0,1))

    def test_offline_oracle_uses_truth_only_inside_episode(self):
        c,t,_,view,price,solar,demand=fixtures()
        ordinary=CombinedProvider({t:price},{t:solar},"solar_hybrid_tuned",
                                  {t:demand},"demand_xgb_v1")
        before=ordinary.forecast(view,c,144)
        episode=[Observation(t,8.,2.,.5,.3)]
        oracle=OfflineEpisodeOracle(ordinary,episode,0,price=True,solar=True,demand=True)
        after=oracle.forecast(view,c,144)
        self.assertEqual((after[0].solar_kw,after[0].load_kw,after[0].buy_price),(8.,2.,.5))
        self.assertEqual((after[1].solar_kw,after[1].load_kw,after[1].buy_price),
                         (before[1].solar_kw,before[1].load_kw,before[1].buy_price))
        self.assertEqual(oracle.edge_steps,143)
        episode[0]=replace(episode[0],load_kw=9.)
        self.assertEqual(ordinary.forecast(view,c,144),before)
        self.assertEqual(oracle.forecast(view,c,144)[0].load_kw,9.)

    def test_settlement_uses_actual_demand_not_forecast_demand(self):
        c,t,previous,_,price,solar,demand=fixtures()
        def replay(actual_load):
            provider=CombinedProvider({t:price},{t:solar},"solar_hybrid_tuned",
                                      {t:demand},"demand_xgb_v1")
            chosen=[]
            def controller(view,config,_index):
                action=forecast_action(view,config,provider,144,DEFAULT_ENERGY_BIN_KWH,.15)
                chosen.append(action)
                return action
            metrics,_=run_episode(c,[Observation(t,.5,actual_load,.4,.2)],controller,.20,previous)
            return chosen[0],metrics["reward"]
        first_action,first_reward=replay(.5)
        later_action,later_reward=replay(5.)
        self.assertEqual(first_action,later_action)
        self.assertNotEqual(first_reward,later_reward)

    def test_selection_uses_only_tuning_windows(self):
        from solaralpha.mpc_bottleneck import TUNE_WINDOWS
        case={"policies":{name:{"metrics":{"adjusted_reward":float(i)}}
                          for i,name in enumerate(("original","solar_only","demand_only","combined"))}}
        result={"episodes":{day:case for day in TUNE_WINDOWS}}
        selected=_frozen_selection(result)
        self.assertEqual(selected["selected"],"combined")
        result["episodes"]["2025-08-08"]={"policies":{"original":{"metrics":{"adjusted_reward":999}}}}
        self.assertEqual(_frozen_selection(result),selected)

    def test_saved_practical_checkpoint_preserves_original_control(self):
        result=json.loads(OUTPUT.read_text(encoding="utf-8"))
        old=json.loads(SOLAR_RESULT.read_text(encoding="utf-8"))
        self.assertEqual(result["metadata"]["solar_result_sha256"],
                         sha256(SOLAR_RESULT.read_bytes()).hexdigest())
        self.assertEqual(result["tuning_selection"]["selected"],"original")
        self.assertEqual(len(result["episodes"]),11)
        for day in ("2025-02-10","2025-08-08","observed:2025-11-26"):
            self.assertAlmostEqual(result["episodes"][day]["policies"]["original"]["metrics"]["adjusted_reward"],
                                   old["episodes"][day]["policies"]["solar_persistence_original"]["metrics"]["adjusted_reward"])


if __name__=="__main__":
    unittest.main()
