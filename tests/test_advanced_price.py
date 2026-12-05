"""Causal feature, posterior and target-maturity regression fixtures."""

import unittest
import json

import xgboost as xgb

import numpy as np

from solaralpha.price_forecasting.advanced_features import NAMES,causal_extras
from solaralpha.price_forecasting.bayesian_price import (
    N_BUCKETS,posterior,online_predict,LATEST,
)
from solaralpha.price_forecasting.features import FEATURE_FIELDS
from solaralpha.price_forecasting.advanced_price_experiment import (
    FEATURE_CHOICE, _paths, matrix, point_scores, quantile_scores,
)
from solaralpha.price_forecasting.full_horizon_dataset import load_targets


class AdvancedPriceTests(unittest.TestCase):
    def test_completed_history_only_and_units(self):
        price=np.linspace(-.1,.2,310)
        demand=np.linspace(5000.,5500.,310)
        original=causal_extras(price,demand,np.asarray([290]))
        changed=price.copy();changed[290:]=100.
        future=causal_extras(changed,demand,np.asarray([290]))
        np.testing.assert_array_equal(original,future)
        changed_demand=demand.copy();changed_demand[290:]=1e6
        demand_future=causal_extras(price,changed_demand,np.asarray([290]))
        np.testing.assert_array_equal(original,demand_future)
        changed=price.copy();changed[289]=-.5
        past=causal_extras(changed,demand,np.asarray([290]))
        self.assertNotEqual(float(original[0,0]),float(past[0,0]))
        self.assertEqual(len(NAMES),6)

    def test_nig_posterior_and_predictive_uncertainty(self):
        loc,scale,df,mean_scale=posterior(np.asarray([1.]),np.asarray([2.]),
                                           np.asarray([4.]))
        self.assertAlmostEqual(float(loc[0]),2/11)
        self.assertAlmostEqual(float(df[0]),5.)
        self.assertGreater(float(scale[0]),float(mean_scale[0]))
        self.assertGreater(float(scale[0]),0.)

    def test_online_update_waits_until_target_has_finished(self):
        x=np.zeros((15,len(FEATURE_FIELDS)),dtype=np.float32)
        x[:,FEATURE_FIELDS.index("local_month")]=1.
        x[:,FEATURE_FIELDS.index("hour_cos")]=1.
        x[:,LATEST]=.1
        y=np.zeros(15)
        stats=(np.zeros(N_BUCKETS),np.zeros(N_BUCKETS),np.zeros(N_BUCKETS))
        epoch=np.arange(15,dtype=np.int64)*300
        initial=online_predict(x,y,epoch,60,stats)["point"]
        changed=y.copy();changed[0]=20.
        altered=online_predict(x,changed,epoch,60,stats)["point"]
        np.testing.assert_array_equal(initial[:13],altered[:13])
        self.assertNotEqual(float(initial[13]),float(altered[13]))

    def test_quantile_metrics_detect_crossing(self):
        actual=np.asarray([0.,1.])
        pred=np.asarray([[-1.,-.5,0.,.5,1.],[0.,2.,1.,3.,4.]])
        score=quantile_scores(actual,pred)
        self.assertAlmostEqual(score["crossing_fraction"],.5)
        self.assertEqual(score["coverage_10_90"],1.)

    def test_spike_tagging_uses_one_dollar_threshold(self):
        scored=point_scores(np.asarray([.5,1.,1.1]),np.asarray([.4,.8,.9]))
        self.assertAlmostEqual(scored["ordinary_mae"],.1)
        self.assertAlmostEqual(scored["spike_mae"],.2)
        self.assertEqual(scored["spike_1d"]["actual"],2)

    def test_saved_model_inference_and_feature_order(self):
        data=load_targets()
        path,meta_path,pred_path=_paths(15,"full")
        meta=json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(len(meta["feature_names"]),47)
        self.assertEqual(FEATURE_CHOICE["full"],tuple(range(6)))
        self.assertEqual(meta["common_tune_rows"],int(data.common["tune"].sum()))
        saved=np.load(pred_path,mmap_mode="r")
        model=xgb.XGBRegressor()
        model.load_model(path)
        rows=matrix(data,"tune","full")[data.common["tune"]][:16]
        np.testing.assert_allclose(model.predict(rows),saved[:16],rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
