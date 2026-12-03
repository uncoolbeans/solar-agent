"""Alternative demand path identity, independent noise and safe feature tests."""

import unittest
from datetime import timedelta

import numpy as np

from solaralpha.demand_forecasting.dataset import feature_rows,load_data
from solaralpha.demand_forecasting.independent_noise import MODEL_DIR,build,noise_at_utc
from solaralpha.demand_forecasting.interface import DemandForecaster,DemandRequest,features_from_history


class IndependentNoiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original=load_data()
        cls.alternative,cls.manifest=build(cls.original)

    def test_timestamp_key_is_reproducible_and_order_independent(self):
        t=self.original.times[5000]
        self.assertEqual(noise_at_utc(t),noise_at_utc(t))
        self.assertNotEqual(noise_at_utc(t),noise_at_utc(t+timedelta(minutes=5)))

    def test_separate_path_and_nonrepeating_january_residuals(self):
        self.assertEqual(self.alternative.demand.shape,self.original.demand.shape)
        self.assertGreater(float(np.mean(np.abs(self.alternative.demand-self.original.demand))),.05)
        self.assertTrue(all(abs(v)<.1 for v in self.manifest["january_residual_correlations"].values()))
        self.assertTrue(all(v>.999 for v in self.manifest["frozen_january_residual_correlations"].values()))
        self.assertEqual(self.original.source_hashes,
                         {k:v for k,v in self.alternative.source_hashes.items() if k!="alternative_demand_v1"})

    def test_alternative_profile_training_only_and_future_leakage(self):
        d=self.alternative
        slot=143
        expected=np.median(d.demand[(d.codes==0)&(d.slot==slot)])
        self.assertAlmostEqual(float(d.profile[slot]),float(expected),places=6)
        i=int(d.eligible["evaluate"][1000])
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

    def test_separate_saved_model_inference_matches_alternative_features(self):
        d=self.alternative;i=int(d.eligible["evaluate"][1000]);t=d.times[i]
        request=DemandRequest(t,d.times[i-2028],
                              tuple(float(v) for v in d.demand[i-2028:i]),t)
        forecaster=DemandForecaster.from_saved(MODEL_DIR)
        np.testing.assert_allclose(features_from_history(request,forecaster.profile),
                                   feature_rows(d,[i]),atol=2e-5)
        response=forecaster.forecast(request)
        self.assertTrue(response.input_valid)
        self.assertEqual(len(response.predicted_demand_kw),144)
        self.assertTrue(all(0<=x<=20 for x in response.predicted_demand_kw))


if __name__=="__main__":
    unittest.main()
