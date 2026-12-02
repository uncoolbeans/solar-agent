"""Solar-proxy target, availability, physical and saved-inference safeguards."""

import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from solaralpha.historical_pipeline import ROOT
from solaralpha.solar_forecasting.dataset import (
    FEATURE_NAMES, HORIZONS, WINDOW, baseline_predictions, bound_forecast,
    feature_rows, load_data, previous_local_day_index, sampled_hourly_origins,
    target_matrix,
)
from solaralpha.solar_forecasting.experiment import load_model
from solaralpha.solar_forecasting.interface import (
    SolarForecaster, SolarRequest, assemble_response, features_from_history,
    validate_request,
)


class SolarForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.origin = int(cls.data.eligible["evaluate"][1000])
        cls.model, cls.metadata = load_model()
        t = cls.data.times[cls.origin]
        cls.request = SolarRequest(t, cls.data.times[cls.origin-WINDOW],
                                   tuple(float(v) for v in cls.data.solar[cls.origin-WINDOW:cls.origin]),t)

    def test_source_proxy_grid_and_held_out_exclusion(self):
        d=self.data
        self.assertEqual(len(d.times),306720)
        self.assertEqual(d.times[-1].astimezone(timezone.utc).date().isoformat(),"2025-11-30")
        self.assertTrue(all(b-a==timedelta(minutes=5) for a,b in zip(d.times,d.times[1:])))
        expected=np.minimum(10,10*.83*d.radiation/1000)
        np.testing.assert_allclose(d.solar,expected,atol=1e-6)
        self.assertTrue(np.all(d.solar.reshape(-1,12).max(axis=1)==
                               d.solar.reshape(-1,12).min(axis=1)))

    def test_exact_horizon_targets_and_partition_boundary(self):
        d=self.data;i=self.origin
        truth=target_matrix(d,[i])[0]
        self.assertEqual(truth.shape,(144,))
        self.assertEqual(d.times[i+143]-d.times[i],timedelta(minutes=715))
        self.assertEqual(truth[0],d.solar[i])
        self.assertEqual(truth[-1],d.solar[i+143])
        for part,code in (("train",0),("tune",1),("evaluate",2)):
            origins=d.eligible[part]
            self.assertTrue(np.all(d.codes[origins]==code))
            self.assertTrue(np.all(d.codes[origins+143]==code))
            self.assertTrue(np.all(d.prev_index[origins+143]<origins))
        self.assertFalse(any(date.year==2025 and date.month==1 and 13<=date.day<=19
                             for date in (d.local[int(i)].date() for i in d.eligible["tune"])))

    def test_training_only_profile_and_rotating_train_origins(self):
        d=self.data
        for cell in (0,5*24+12,11*24+16):
            expected=np.median(d.solar[(d.codes==0)&(d.month_hour==cell)])
            self.assertAlmostEqual(float(d.profile[cell]),float(expected),places=6)
        sampled=sampled_hourly_origins(d,"train")
        self.assertLess(len(sampled),len(d.eligible["train"])/10)
        self.assertTrue(all(d.local[int(i)].minute//5==d.local[int(i)].date().toordinal()%12
                            for i in sampled[:1000]))
        prior=d.profile.copy()
        changed=d.solar.copy();changed[d.codes==2]=10
        np.testing.assert_array_equal(prior,d.profile)

    def test_future_solar_and_weather_mutation_does_not_change_features(self):
        d=self.data;i=self.origin
        before=feature_rows(d,[i]).copy()
        old_solar=d.solar.copy();old_rad=d.radiation.copy();old_cloud=d.cloud.copy()
        try:
            d.solar[i:i+144]=9
            d.radiation[i:i+144]=1400
            d.cloud[i:i+144]=100
            np.testing.assert_array_equal(feature_rows(d,[i]),before)
        finally:
            d.solar[:]=old_solar;d.radiation[:]=old_rad;d.cloud[:]=old_cloud

    def test_dst_previous_day_and_night_bounds(self):
        d=self.data
        self.assertGreater(int(d.prev_fallback.sum()),0)
        for i in np.flatnonzero(d.prev_fallback)[-20:]:
            source=d.prev_index[i]
            if source>=0:
                self.assertLess(source,i)
        predictions=baseline_predictions(d,[self.origin])
        targets=self.origin+np.arange(144)
        for values in predictions.values():
            self.assertEqual(values.shape,(1,144))
            self.assertTrue(np.all((values>=0)&(values<=10)))
            self.assertTrue(np.all(values[0,d.clear_kw[targets]==0]==0))
        self.assertTrue(np.array_equal(bound_forecast([-1,12],[0,2]),[0,10]))

    def test_saved_inference_feature_order_and_response(self):
        d=self.data;i=self.origin
        forecaster=SolarForecaster.from_saved()
        x,clear=features_from_history(self.request,forecaster.profile)
        self.assertEqual(x.shape,(144,len(FEATURE_NAMES)))
        np.testing.assert_allclose(x,feature_rows(d,[i]),atol=1e-5)
        response=forecaster.forecast(self.request)
        self.assertTrue(response.input_valid)
        self.assertEqual(response.model_identifier,"solar_xgb_v1")
        self.assertEqual(len(response.predicted_solar_kw),144)
        self.assertEqual(response.target_interval_starts_utc[0],d.times[i])
        self.assertEqual(response.target_interval_starts_utc[-1],d.times[i]+timedelta(minutes=715))
        expected=bound_forecast(self.model.predict(feature_rows(d,[i])),clear)
        np.testing.assert_allclose(response.predicted_solar_kw,expected,atol=1e-5)
        self.assertTrue(all(0<=v<=10 for v in response.predicted_solar_kw))

    def test_missing_stale_and_malformed_interface(self):
        forecaster=SolarForecaster.from_saved()
        missing=list(self.request.completed_solar_kw);missing[-1]=None
        response=forecaster.forecast(replace(self.request,completed_solar_kw=tuple(missing)))
        self.assertFalse(response.input_valid)
        self.assertEqual(response.input_status,"missing")
        self.assertEqual(response.model_identifier,"training_profile_fallback")
        stale=replace(self.request,decision_start_utc=self.request.decision_start_utc+timedelta(minutes=5))
        self.assertEqual(validate_request(stale)[2],"stale")
        self.assertFalse(forecaster.forecast(stale).input_valid)
        with self.assertRaises(ValueError):
            assemble_response(self.request,[0]*143,"bad")
        with self.assertRaises(ValueError):
            assemble_response(self.request,[0]*143+[11],"bad")
        with self.assertRaises(ValueError):
            validate_request(replace(self.request,latest_completed_interval_end_utc=
                                     self.request.decision_start_utc+timedelta(minutes=5)))


if __name__=="__main__":
    unittest.main()
