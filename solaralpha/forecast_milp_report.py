"""Export every matched 48-hour policy's financial and physical metrics."""

import csv
import json

from solaralpha.forecast_milp_experiment import (
    OUT, PRIOR, WINDOWS, TUNE_WINDOWS, _episode,
)
from solaralpha.forecast_milp_financial import RESULT
from solaralpha.solar_sim import Config


POLICIES=("decision_self","decision_threshold","original","combined","forecast_milp")
METRICS=("export_revenue","import_cost","cash_flow","reward","adjusted_reward",
         "final_soc","min_soc","import_kwh","export_kwh","curtailed_kwh",
         "throughput_kwh","wear")
EXTRAS=("expensive_import_kwh","negative_spot_export_kwh",
        "negative_spot_export_cash_aud","ordinary_net_aud","spike_net_aud")
OUTPUT=OUT/"financial_all_policies.csv"


def main():
    saved=json.loads(RESULT.read_text(encoding="utf-8"))
    prior=json.loads(PRIOR.read_text(encoding="utf-8"))
    if set(saved["cases"])!=set(WINDOWS):
        raise ValueError("Complete all matched windows before exporting the table")
    config=Config()
    rows=[]
    for key in WINDOWS:
        _,episode,spot=_episode(key)
        if len(episode)!=len(spot):
            raise ValueError("Price and settlement rows differ")
        for policy in POLICIES:
            if policy=="forecast_milp":
                entry=saved["cases"][key]
                metrics=entry["metrics"]
                extra=dict(entry["extra"])
                extra.update(ordinary_net_aud=entry["spot_split"]["ordinary"]["net_aud"],
                             spike_net_aud=entry["spot_split"]["spike_tagged"]["net_aud"])
            else:
                entry=prior["episodes"][key]["policies"][policy]
                metrics=entry["metrics"]
                trace=entry["trace"]
                if len(trace)!=len(episode):
                    raise ValueError(f"Frozen trace length changed: {key} {policy}")
                extra={
                    "expensive_import_kwh":sum(r["import_kw"]*config.dt
                        for obs,r in zip(episode,trace) if obs.buy_price>=.30),
                    "negative_spot_export_kwh":sum(r["export_kw"]*config.dt
                        for price,r in zip(spot,trace) if price<0),
                    "negative_spot_export_cash_aud":sum(
                        r["export_kw"]*config.dt*obs.sell_price
                        for obs,price,r in zip(episode,spot,trace) if price<0),
                    "ordinary_net_aud":metrics["ordinary_interval_net_profit_aud"],
                    "spike_net_aud":metrics["extreme_interval_net_profit_aud"],
                }
            row={"window_start":key,
                 "partition":"tuning" if key in TUNE_WINDOWS else "reused_development",
                 "policy":policy,"initial_soc":config.initial_soc,
                 "spike_intervals":sum(float(price)>1.10 for price in spot)}
            row.update({name:metrics[name] for name in METRICS})
            row.update({name:extra[name] for name in EXTRAS})
            rows.append(row)
    with OUTPUT.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} matched policy rows to {OUTPUT}")


if __name__=="__main__":
    main()
