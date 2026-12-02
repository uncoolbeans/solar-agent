"""Economic audit replay and physical reference safeguards."""

import unittest
from datetime import datetime, timezone
from hashlib import sha256
import json

from solaralpha.economic_opportunity import OUTPUT, SOURCE, WINDOWS, no_battery, screen_opportunities
from solaralpha.solar_sim import Config, Observation


class EconomicOpportunityTests(unittest.TestCase):
    def test_no_battery_export_limit_and_negative_price(self):
        c=Config()
        t=datetime(2025,1,1,tzinfo=timezone.utc)
        obs=[Observation(t,10,1,.2,-.1),Observation(t,0,2,.2,.1)]
        m=no_battery(obs,c)
        self.assertAlmostEqual(m["export_kwh"],5/12)
        self.assertAlmostEqual(m["curtailed_kwh"],4/12)
        self.assertAlmostEqual(m["import_kwh"],2/12)
        self.assertAlmostEqual(m["cash_flow"],-(5/12)*.1-(2/12)*.2)
        self.assertEqual(m["wear"],0)

    def test_arbitrage_screen_and_efficiency_formula(self):
        c=Config()
        t=datetime(2025,1,1,tzinfo=timezone.utc)
        episode=[Observation(t,0,1,.10,.01),Observation(t,0,1,.30,.25)]
        info=screen_opportunities(episode,[0,0],c)
        self.assertAlmostEqual(info["eta_round_trip"],.9025)
        self.assertEqual(info["grid_charge_screen_intervals"],1)
        self.assertAlmostEqual(info["grid_resale_break_even_future_sell_at_median_buy"],
                               .20/.9025+.05)

    def test_five_certified_saved_windows_and_source_identity(self):
        saved=json.loads(OUTPUT.read_text(encoding="utf-8"))
        self.assertEqual(set(saved["windows"]),set(WINDOWS))
        self.assertEqual(saved["metadata"]["source_sha256"],sha256(SOURCE.read_bytes()).hexdigest())
        for window in saved["windows"].values():
            milp=window["milp"]
            self.assertEqual(milp["status"],"kOptimal")
            self.assertLessEqual(milp["relative_gap"],1e-7)
            self.assertTrue(milp["replay_agrees"])
            self.assertLessEqual(milp["max_replay_error"],2e-5)
            self.assertEqual(len(milp["actions_kw"]),576)


if __name__=="__main__":
    unittest.main()
