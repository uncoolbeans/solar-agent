"""Demand target, chronology, leakage, DST, bounds and saved-inference checks."""

import unittest
from dataclasses import replace
from datetime import date, timedelta, timezone

import numpy as np

from solaralpha.demand_forecasting.dataset import (
    FEATURE_NAMES, HORIZONS, WINDOW, baseline_predictions, bound_forecast,
    feature_rows, load_data, sampled_hourly_origins, target_matrix,
)
from solaralpha.demand_forecasting.experiment import load_model
from solaralpha.demand_forecasting.interface import (
    DemandForecaster, DemandRequest, assemble_response, features_from_history,
    validate_request,
)


class DemandForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.origin = int(cls.data.eligible["evaluate"][1000])
        cls.model, cls.metadata = load_model()
        t = cls.data.times[cls.origin]
        cls.request = DemandRequest(t,cls.data.times[cls.origin-WINDOW],
                                    tuple(float(v) for v in cls.data.demand[cls.origin-WINDOW:cls.origin]),t)

    def test_exact_target_alignment_and_partitions(self):
        d=self.data;i=self.origin
        targets=target_matrix(d,[i])[0]
        self.assertEqual(targets.shape,(144,))
        self.assertEqual(HORIZONS[0],0)
        self.assertEqual(HORIZONS[-1],715)
        self.assertEqual(d.times[i+143]-d.times[i],timedelta(minutes=715))
        self.assertEqual(targets[0],d.demand[i])
        self.assertEqual(targets[-1],d.demand[i+143])
        for part,code in (("train",0),("tune",1),("evaluate",2)):
            origins=d.eligible[part]
            self.assertTrue(np.all(d.codes[origins]==code))
            self.assertTrue(np.all(d.codes[origins+143]==code))
            self.assertTrue(np.all(d.prev_day[origins+143]<origins))
            self.assertTrue(np.all(d.prev_week[origins+143]<origins))
        self.assertFalse(any(date(2025,1,13)<=d.local[int(x)].date()<=date(2025,1,19)
                             for x in d.eligible["tune"]))

    def test_training_only_profile_and_origin_sampling(self):
        d=self.data
        for slot in (0,142,1200,2015):
            expected=np.median(d.demand[(d.codes==0)&(d.slot==slot)])
            self.assertAlmostEqual(float(d.profile[slot]),float(expected),places=6)
        sampled=sampled_hourly_origins(d,"train")
        self.assertLess(len(sampled),len(d.eligible["train"])/10)

    def test_future_demand_mutation_cannot_change_features(self):
        d=self.data;i=self.origin
        before=feature_rows(d,[i]).copy()
        original=d.demand[i:i+144].copy()
        old_prefix=d.prefix.copy();old_sq=d.prefix_sq.copy()
        try:
            d.demand[i:i+144]=19
            d.prefix[:]=np.concatenate(([0.],np.cumsum(d.demand,dtype=np.float64)))
            d.prefix_sq[:]=np.concatenate(([0.],np.cumsum(d.demand*d.demand,dtype=np.float64)))
            np.testing.assert_array_equal(feature_rows(d,[i]),before)
        finally:
            d.demand[i:i+144]=original;d.prefix[:]=old_prefix;d.prefix_sq[:]=old_sq

    def test_seasonal_sources_and_dst_are_completed(self):
        d=self.data;i=self.origin
        self.assertGreater(int(d.fallback_day.sum()+d.fallback_week.sum()),0)
        targets=i+np.arange(144)
        self.assertTrue(np.all(d.prev_day[targets]<i))
        self.assertTrue(np.all(d.prev_week[targets]<i))
        predictions=baseline_predictions(d,[i])
        self.assertTrue(all(x.shape==(1,144) for x in predictions.values()))
        self.assertEqual(d.times[-1].astimezone(timezone.utc).date().isoformat(),"2025-11-30")

    def test_saved_model_feature_parity_and_forecast_contract(self):
        d=self.data;i=self.origin
        forecaster=DemandForecaster.from_saved()
        x=features_from_history(self.request,forecaster.profile)
        self.assertEqual(x.shape,(144,len(FEATURE_NAMES)))
        np.testing.assert_allclose(x,feature_rows(d,[i]),atol=2e-5)
        response=forecaster.forecast(self.request)
        self.assertTrue(response.input_valid)
        self.assertEqual(len(response.predicted_demand_kw),144)
        self.assertEqual(response.target_interval_starts_utc[0],d.times[i])
        self.assertEqual(response.target_interval_starts_utc[-1],d.times[i]+timedelta(minutes=715))
        expected=bound_forecast(self.model.predict(feature_rows(d,[i])))
        np.testing.assert_allclose(response.predicted_demand_kw,expected,atol=1e-5)
        batched=forecaster.forecast_many((self.request,self.request))
        self.assertEqual(batched,[response,response])
        self.assertTrue(all(0<=v<=20 for v in response.predicted_demand_kw))

    def test_missing_stale_invalid_and_bounds(self):
        forecaster=DemandForecaster.from_saved()
        missing=list(self.request.completed_demand_kw);missing[-1]=None
        fallback=forecaster.forecast(replace(self.request,completed_demand_kw=tuple(missing)))
        self.assertFalse(fallback.input_valid)
        self.assertEqual(fallback.input_status,"missing")
        self.assertEqual(fallback.model_identifier,"training_calendar_fallback")
        stale=replace(self.request,decision_start_utc=self.request.decision_start_utc+timedelta(minutes=5))
        self.assertEqual(validate_request(stale)[2],"stale")
        self.assertFalse(forecaster.forecast(stale).input_valid)
        with self.assertRaises(ValueError):
            assemble_response(self.request,[0]*143,"invalid")
        with self.assertRaises(ValueError):
            assemble_response(self.request,[0]*143+[21],"invalid")
        with self.assertRaises(ValueError):
            validate_request(replace(self.request,latest_completed_interval_end_utc=
                                     self.request.decision_start_utc+timedelta(minutes=5)))
        self.assertTrue(np.array_equal(bound_forecast([-1,21]),[0,20]))


if __name__=="__main__":
    unittest.main()
