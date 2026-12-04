"""Generate development-only continuous financial tables and daily CSV."""

import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from solaralpha.continuous_financial import (EPISODES, MAIN_DAYS, MPC, OUT,
                                            POLICIES, RESULT, TUNING, REUSED,
                                            load_continuous, sha)
from solaralpha.historical_pipeline import ROOT
from solaralpha.solar_sim import Config


REPORT=ROOT/"data/CONTINUOUS_FINANCIAL_RESULTS.md"
DAILY=OUT/"daily_financial.csv"
LABELS={"no_battery":"No battery","decision_self":"Self-consumption",
        "decision_threshold":"Threshold","original":"Provisional MPC",
        "clear_solar":"Clear-sky solar MPC","hybrid_solar":"Hybrid solar MPC",
        "demand_xgb":"Demand XGBoost MPC","calendar_demand":"Calendar demand MPC",
        "combined":"Combined MPC"}


@lru_cache(maxsize=4)
def report_episode(key):
    return load_continuous(key)


def fmt(x,places=3):
    return "—" if x is None else f"{x:.{places}f}"


def sci(x):
    return "—" if x is None else f"{x:.2e}"


def total(cases,keys,name,field,*,closed=False):
    return sum(cases[key]["policies"][name]["closing"][field] if closed else
               cases[key]["policies"][name]["metrics"][field] for key in keys)


def _daily_csv(cases):
    with DAILY.open("w",encoding="utf-8",newline="") as stream:
        fields=("episode","partition","policy","local_day","receipts_aud","expense_aud",
                "wear_aud","cash_aud","net_aud","cumulative_cash_aud",
                "cumulative_net_aud","start_energy_kwh","end_energy_kwh")
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for key in EPISODES:
            case=cases[key]
            for name,entry in case["policies"].items():
                cash=net=0.
                for day,line in entry["daily"].items():
                    cash+=line["cash_aud"];net+=line["net_aud"]
                    writer.writerow({"episode":key,"partition":case["partition"],
                                     "policy":name,"local_day":day,
                                     **{field:line[field] for field in
                                        ("receipts_aud","expense_aud","wear_aud",
                                         "cash_aud","net_aud","start_energy_kwh",
                                         "end_energy_kwh")},
                                     "cumulative_cash_aud":cash,
                                     "cumulative_net_aud":net})


def _conditional(cases,key,name):
    entry=cases[key]["policies"][name]
    if name=="no_battery":
        return None
    trace=ROOT/entry["trace_file"]
    if sha(trace)!=entry["trace_sha256"]:
        raise ValueError("Continuous trace fingerprint changed")
    with np.load(trace) as saved:
        imports=saved["import_kwh"].copy()
        exports=saved["export_kwh"].copy()
        action=saved["action_kw"].copy()
    _,episode,_,spot,_=report_episode(key)
    if len(imports)!=len(episode):
        raise ValueError("Continuous diagnostic trace mismatch")
    buy=np.asarray([o.buy_price for o in episode])
    sell=np.asarray([o.sell_price for o in episode])
    solar=np.asarray([o.solar_kw for o in episode])
    load=np.asarray([o.load_kw for o in episode])
    expensive=buy>=.30
    negative=np.asarray(spot[:len(episode)])<0
    no_batt_expensive=sum(max(0.,o.load_kw-o.solar_kw)*Config().dt
                          for o,high in zip(episode,expensive) if high)
    base_import=np.maximum(0.,load-solar)*Config().dt
    incremental_grid_charge=np.maximum(0.,imports-base_import)
    recently_charged=np.zeros(len(action),dtype=bool)
    last=-1000
    for i in range(len(action)):
        recently_charged[i]=(action[i]<-1e-9 and i-last<=144)
        if action[i]>1e-9 and incremental_grid_charge[i]>1e-9:
            last=i
    discharge_recent=np.maximum(0.,-action[recently_charged])*Config().dt
    avoided_recent=np.minimum(discharge_recent,base_import[recently_charged])
    return {"expensive_import_kwh":float(imports[expensive].sum()),
            "expensive_import_avoided_vs_no_battery_kwh":float(no_batt_expensive-imports[expensive].sum()),
            "negative_spot_intervals":int(negative.sum()),
            "negative_spot_import_kwh":float(imports[negative].sum()),
            "negative_spot_export_kwh":float(exports[negative].sum()),
            "negative_spot_cash_aud":float(np.dot(exports[negative],sell[negative])-
                                           np.dot(imports[negative],buy[negative])),
            "discharge_with_recent_grid_charge_kwh":float(discharge_recent.sum()),
            "potential_import_avoidance_with_recent_grid_charge_kwh":float(avoided_recent.sum()),
            "exports_with_recent_grid_charge_kwh":float(exports[recently_charged].sum()),
            "grid_charge_at_zero_solar_kwh":float(np.maximum(
                0.,imports-base_import
            )[(action>1e-9)&(solar<=.01)].sum())}


def run():
    saved=json.loads(RESULT.read_text(encoding="utf-8"))
    cases=saved["episodes"]
    if set(cases)!=set(EPISODES) or any(set(c["policies"])!=set(POLICIES)
                                       for c in cases.values()):
        raise ValueError("Continuous report requires all matched policy episodes")
    _daily_csv(cases)
    milp_path=OUT/"milp_results.json"
    milp=json.loads(milp_path.read_text(encoding="utf-8")) if milp_path.exists() else None
    lines=["# Continuous financial development backtest", "",
           "[Fixed design](CONTINUOUS_FINANCIAL_EXPERIMENT_SPEC.md). Four calendar-selected, season-spaced **14-day continuous** episodes, each with 4,032 five-minute decisions and its own identical 15 kWh starting battery energy. The two tuning episodes are February and May; August and November are reused development evaluation. No daily SOC reset occurs. All forecasts are frozen and decision-time safe. Solar and household demand are modeled from retrospective ERA5, the retail tariff and equipment are hypothetical, and these dollars are not actual household bills.",
           "", "## Accounting verification and primary objective", "",
           "The previous code and 180 saved solar/combined financial policy checkpoints were rechecked (maximum accounting discrepancy 8.9e-16 AUD): `cash = export receipts − import expenditure`; `net = cash − modeled discharge wear`; `adjusted = net + 0.95 × 0.20 AUD/kWh × (final stored kWh − initial stored kWh)`. The 0.95 is discharge efficiency. The unchanged MPC uses `0.95 × 0.15 AUD/kWh × planned ending stored kWh` inside its predicted objective; the common initial-energy constant does not change its chosen action. The earlier combined-report equation omitted 0.95 in prose, now corrected; no numeric result or controller changed. This report treats cash, net return and incremental household savings as primary; adjusted reward is secondary. A negative absolute bill can still represent savings relative to the same-household control.",
           "", "The 96-decision feasibility benchmark measured 112 ms per provisional MPC decision and projected about 3.1 hours for all 24 MPC policy-episode runs if serial. Four independently checkpointed episode workers were used; the offline MILP also overlapped some computation. Observed per-policy wall and decision times below are feasibility measurements under shared CPU load, not a controlled speed ranking of forecast variants.",
           "", "## Natural 14-day operation", "",
           "Receipts, import expense, net cash and wear are **simulated**. A positive delta means the policy improved cash/net relative to the named matched battery controller. The no-battery row changes the equipment and is a separate ownership reference. Every battery policy starts at 15 kWh; all policies use the exact same realised five-minute inputs in each episode."]
    for key in EPISODES:
        case=cases[key]
        _,observations,_,spot,_=report_episode(key)
        market=(f"Modeled solar {sum(o.solar_kw for o in observations)*Config().dt:.1f} kWh; "
                f"modeled household demand {sum(o.load_kw for o in observations)*Config().dt:.1f} kWh; "
                f"{int(np.count_nonzero(spot[:len(observations)]<0))} negative-spot intervals; "
                f"maximum spot {max(spot[:len(observations)]):.3f} AUD/kWh.")
        p=case["policies"]
        self_cash=p["decision_self"]["metrics"]["cash_flow"]
        self_net=p["decision_self"]["metrics"]["reward"]
        thresh_cash=p["decision_threshold"]["metrics"]["cash_flow"]
        thresh_net=p["decision_threshold"]["metrics"]["reward"]
        lines += ["",f"### {key.upper()} — {case['start_local']} through day 14 ({case['partition']})", "",
                  market,"",
                  "| Policy | Export receipts AUD | Import expense AUD | Cash AUD | Net after wear AUD | Cash Δ self | Net Δ self | Cash Δ threshold | Net Δ threshold | Adjusted AUD | End kWh / SOC |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name in POLICIES:
            m=p[name]["metrics"]
            cash=m["cash_flow"];net=m["reward"]
            end=p[name]["end_energy_kwh"]
            end_text="—" if end is None else f"{fmt(end)} / {fmt(m['final_soc']*100,1)}%"
            values=(m["export_revenue"],m["import_cost"],cash,net,
                    cash-self_cash,net-self_net,cash-thresh_cash,net-thresh_net,
                    m["adjusted_reward"])
            lines.append("| "+LABELS[name]+" | "+" | ".join(fmt(x) for x in values)+
                         " | "+end_text+" |")
        lines += ["", "| Policy | Imports kWh | Charging-caused imports kWh | Exports kWh | Curtail kWh | Throughput kWh | Wear AUD | Min SOC | Mean decision ms | Episode wall s | Ordinary cash/net AUD | Spike cash/net AUD |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name in POLICIES:
            m=p[name]["metrics"];split=p[name]["spot_split"]
            values=(m["import_kwh"],m["import_due_to_charging_kwh"],
                    m["export_kwh"],m["curtailed_kwh"],m["throughput_kwh"],
                    m["wear"],m.get("min_soc"),m["decision_mean_ms"],
                    p[name]["wall_runtime_s"])
            ordinary=split["ordinary"];spike=split["spike_tagged"]
            lines.append("| "+LABELS[name]+" | "+" | ".join(fmt(x) for x in values)+
                         " | "+fmt(ordinary["cash_aud"])+"/"+fmt(ordinary["net_aud"])+
                         " | "+fmt(spike["cash_aud"])+"/"+fmt(spike["net_aud"])+" |")
        lines.append(f"\nThe original wholesale spot exceeded $1.10/kWh in {p['original']['spot_split']['spike_tagged']['intervals']} of 4,032 intervals. The spike split uses the original spot even in the hypothetical tariff; terminal inventory value is never assigned to an interval.")
    lines += ["", "## Aggregate and paired financial outcomes", "",
              "These are sums across **separately started** episodes within each chronological group; there is no midnight reset inside an episode. Controller selection uses only the two February/May tuning episodes. August/November remain reused development evaluation, not a fresh test.",
              "", "| Group | Policy | Cash AUD | Net AUD | Adjusted AUD | Cash Δ self | Net Δ self | Cash Δ threshold | Net Δ threshold | End energy mean kWh |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group,keys in (("Tuning",TUNING),("Reused evaluation",REUSED)):
        for name in POLICIES:
            cash=total(cases,keys,name,"cash_flow")
            net=total(cases,keys,name,"reward")
            adjusted=total(cases,keys,name,"adjusted_reward")
            energy=(None if name=="no_battery" else
                    sum(cases[k]["policies"][name]["end_energy_kwh"] for k in keys)/len(keys))
            values=(cash,net,adjusted,
                    cash-total(cases,keys,"decision_self","cash_flow"),
                    net-total(cases,keys,"decision_self","reward"),
                    cash-total(cases,keys,"decision_threshold","cash_flow"),
                    net-total(cases,keys,"decision_threshold","reward"),energy)
            lines.append("| "+group+" | "+LABELS[name]+" | "+" | ".join(fmt(x) for x in values)+" |")
    for field,label in (("cash_flow","cash"),("reward","net after wear")):
        tuning_leader=max(POLICIES[1:],key=lambda name:total(cases,TUNING,name,field))
        eval_leader=max(POLICIES[1:],key=lambda name:total(cases,REUSED,name,field))
        lines.append(f"\nTuning {label} leader: **{LABELS[tuning_leader]}** ({fmt(total(cases,TUNING,tuning_leader,field))} AUD). Reused evaluation {label} leader: **{LABELS[eval_leader]}** ({fmt(total(cases,REUSED,eval_leader,field))} AUD). This is a ranking on modeled development paths, not automatic controller promotion.")
    lines += ["", "### Ordinary versus spike-tagged settlement", "",
              "The original wholesale spot >$1.10/kWh criterion is fixed from earlier work. This is an additive interval accounting split of cash/net, not an alternative replay or a claim that only a spike caused a particular battery action.",
              "", "| Group | Policy | Ordinary cash AUD | Ordinary net AUD | Spike cash AUD | Spike net AUD | Ordinary net change vs self AUD |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for group,keys in (("Tuning",TUNING),("Reused evaluation",REUSED)):
        self_ordinary=sum(cases[k]["policies"]["decision_self"]["spot_split"]
                          ["ordinary"]["net_aud"] for k in keys)
        for name in POLICIES:
            split={category:{field:sum(cases[k]["policies"][name]
                                         ["spot_split"][category][field] for k in keys)
                             for field in ("cash_aud","net_aud")}
                   for category in ("ordinary","spike_tagged")}
            values=(split["ordinary"]["cash_aud"],
                    split["ordinary"]["net_aud"],
                    split["spike_tagged"]["cash_aud"],
                    split["spike_tagged"]["net_aud"],
                    split["ordinary"]["net_aud"]-self_ordinary)
            lines.append("| "+group+" | "+LABELS[name]+" | "+
                         " | ".join(fmt(x) for x in values)+" |")
    ordinary_tuning={name:sum(cases[k]["policies"][name]["spot_split"]
                               ["ordinary"]["net_aud"] for k in TUNING)
                     for name in POLICIES[1:]}
    ordinary_leader=max(ordinary_tuning,key=ordinary_tuning.get)
    lines.append(f"\nTuning ordinary-interval net leader: **{LABELS[ordinary_leader]}** ({fmt(ordinary_tuning[ordinary_leader])} AUD). This split is diagnostic because battery actions before spike intervals can still be influenced by forecasted ordinary prices and accumulated state; it is not a freshly optimized no-spike scenario.")
    lines += ["", "[Daily financial CSV](derived/continuous_financial_v1/daily_financial.csv) covers all policies; compressed battery-policy traces show cumulative cash/net, SOC, actions and flows without daily reset. Paired differences by day are plotted separately; do not annualise these selected weeks.",
              "", "## Mechanism diagnostics", "",
              "Grid charging below counts incremental grid draw caused by charging when modeled solar is ≤0.01 kW. Expensive import means realised illustrative buy price ≥$0.30/kWh. Avoidance is relative to the **no-battery** physical reference, so it combines battery ownership and dispatch; it is not a controller-only savings estimate. Negative-price figures use original realised wholesale spot <0. Battery energy has no identifiable provenance in this one-bus model, so subsequent discharge cannot be uniquely labelled as resale versus import avoidance.",
              "", "| Episode | Policy | High-price imports kWh | Avoided vs no battery kWh | Negative-price imports kWh | Negative-price exports kWh | Near-zero-solar grid charge kWh |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key in EPISODES:
        for name in POLICIES[1:]:
            m=_conditional(cases,key,name)
            lines.append("| "+key+" | "+LABELS[name]+" | "+" | ".join(fmt(m[x]) for x in
                         ("expensive_import_kwh","expensive_import_avoided_vs_no_battery_kwh",
                          "negative_spot_import_kwh","negative_spot_export_kwh",
                          "grid_charge_at_zero_solar_kwh"))+" |")
    lines += ["", "### Grid-charge follow-through screen", "",
              "The next table counts discharge and avoided household imports during intervals with at least one incremental grid-charge event in the preceding 12 hours. Each discharge interval is counted once. Exports in these intervals may also include solar. This is a temporal association, **not** a proof that a particular purchased kWh was later resold or avoided an import; the one-bus simulator does not track energy provenance.",
              "", "| Episode | Policy | Incremental charge-caused grid draw kWh | Discharge after recent grid charge kWh | Potential import avoidance then kWh | Exports then kWh | Negative-spot cash AUD |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key in EPISODES:
        for name in ("original","combined"):
            m=_conditional(cases,key,name)
            lines.append("| "+key+" | "+LABELS[name]+" | "+
                         fmt(cases[key]["policies"][name]["metrics"]["import_due_to_charging_kwh"])+
                         " | "+" | ".join(fmt(m[x]) for x in
                         ("discharge_with_recent_grid_charge_kwh",
                          "potential_import_avoidance_with_recent_grid_charge_kwh",
                          "exports_with_recent_grid_charge_kwh",
                          "negative_spot_cash_aud"))+" |")
    lines += ["", "## Equivalent ending stored energy: separate closing diagnostic", "",
              "The natural 14-day results above are untouched. Every battery policy then continues for the **same next 48 hours** using one causal rule that requests the exact charge or discharge needed toward 15 kWh, limited by existing power and simulator constraints, then holds. The rule sees current SOC only; all transactions, losses and wear are settled. The 16-day total is comparable across policies only where every final battery energy is within 1e-5 kWh of 15 kWh. It is an explicit closing diagnostic, not ordinary controller operation or free terminal energy."]
    all_closed=all("closing" in cases[k]["policies"][n] and
                   cases[k]["policies"][n]["closing"]["target_reached"]
                   for k in EPISODES for n in POLICIES[1:])
    if all_closed:
        for key in EPISODES:
            lines += ["",f"### {key.upper()} matched 16-day settlement", "",
                      "| Policy | Natural end kWh | Closing extension cash AUD | Closing extension wear AUD | Full cash AUD | Full net AUD | Final kWh | Cash change vs self | Net change vs self | Cash change vs threshold | Net change vs threshold |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            self_closed=cases[key]["policies"]["decision_self"]["closing"]
            threshold_closed=cases[key]["policies"]["decision_threshold"]["closing"]
            for name in POLICIES[1:]:
                entry=cases[key]["policies"][name];c=entry["closing"]
                values=(entry["end_energy_kwh"],c["extension_cash_aud"],
                        c["extension_wear_aud"],c["full_cash_flow_aud"],
                        c["full_net_reward_aud"],c["end_energy_kwh"],
                        c["full_cash_flow_aud"]-self_closed["full_cash_flow_aud"],
                        c["full_net_reward_aud"]-self_closed["full_net_reward_aud"],
                        c["full_cash_flow_aud"]-threshold_closed["full_cash_flow_aud"],
                        c["full_net_reward_aud"]-threshold_closed["full_net_reward_aud"])
                lines.append("| "+LABELS[name]+" | "+" | ".join(fmt(x) for x in values)+" |")
        for field,label in (("full_cash_flow_aud","cash"),("full_net_reward_aud","net")):
            for group,keys in (("tuning",TUNING),("reused evaluation",REUSED)):
                leader=max(POLICIES[1:],key=lambda n:total(cases,keys,n,field,closed=True))
                lines.append(f"\nEquivalent-ending-energy {group} {label} leader: **{LABELS[leader]}**, {fmt(total(cases,keys,leader,field,closed=True))} AUD across two separate matched 16-day settlements.")
        for group,keys in (("tuning",TUNING),("reused evaluation",REUSED)):
            cash_gain=(total(cases,keys,"combined","full_cash_flow_aud",closed=True)-
                       total(cases,keys,"original","full_cash_flow_aud",closed=True))
            net_gain=(total(cases,keys,"combined","full_net_reward_aud",closed=True)-
                      total(cases,keys,"original","full_net_reward_aud",closed=True))
            lines.append(f"\nCombined minus provisional under equal ending energy, {group}: {fmt(cash_gain)} AUD cash and {fmt(net_gain)} AUD net after wear.")
    else:
        lines.append("\nNot all policies reached equivalent ending energy in the common extension; no equal-ending-energy ranking is claimed. See the machine-readable checkpoint for each closure status.")
    sensitivity_path=OUT/"start_energy_sensitivity.json"
    sensitivity=(json.loads(sensitivity_path.read_text(encoding="utf-8"))
                 if sensitivity_path.exists() else None)
    expected_sensitivity={f"{key}:{soc:.1f}:{name}"
                          for key in ("feb","aug") for soc in (.3,.5,.7)
                          for name in ("original","combined")}
    if sensitivity and expected_sensitivity.issubset(sensitivity["cases"]):
        lines += ["", "## Starting battery energy sensitivity", "",
                  "Each case replays the first 48 hours of the named development episode. The two fixed MPC policies are replanned at 30% and 70% initial SOC; the 50% case replays its natural 14-day prefix. No settings or forecasts are retuned. These are short matching-input diagnostics, not independent data or evidence for changing the default 50% start.",
                  "", "| Episode | Start SOC | Policy | Cash AUD | Net AUD | Adjusted AUD | Final SOC | Cash change vs provisional AUD | Net change vs provisional AUD |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key in ("feb","aug"):
            for soc in (.3,.5,.7):
                original=sensitivity["cases"][f"{key}:{soc:.1f}:original"]["metrics"]
                for name in ("original","combined"):
                    m=sensitivity["cases"][f"{key}:{soc:.1f}:{name}"]["metrics"]
                    values=(m["cash_flow"],m["reward"],m["adjusted_reward"],
                            m["final_soc"]*100,m["cash_flow"]-original["cash_flow"],
                            m["reward"]-original["reward"])
                    lines.append("| "+key+" | "+fmt(soc*100,0)+"% | "+LABELS[name]+
                                 " | "+" | ".join(fmt(x) for x in values)+" |")
        lines.append("\n[Starting-energy comparison plot](../plots/continuous_financial_v1/start_energy_sensitivity.png).")
    else:
        lines += ["", "## Starting battery energy sensitivity", "",
                  "The bounded 30%, 50% and 70% initial-SOC diagnostic has not completed; no starting-energy robustness conclusion is claimed."]
    lines += ["", "## Whole-episode offline opportunity", "",
              "For interval length `dt = 1/12` hour, the battery constraint is `E[t+1] = E[t] + 0.95 × charge_kW[t] × dt − discharge_kW[t] × dt / 0.95`. The AC balance is `solar + grid_import + battery_discharge = household_load + grid_export + battery_charge + curtailment`, all in kW. The MILP bounds stored energy by reserve/capacity, battery power by 5 kW and export by 5 kW; binary modes prevent simultaneous charge/discharge or import/export and allow curtailment only when required by the export cap. These match the simulator, including negative prices.",
              "", "Whole-episode `cash = Σ dt × (grid_export × sell_price − grid_import × buy_price)`. `Net = cash − Σ dt × discharge_kW × wear_per_kWh`. The adjusted MILP maximises `net + 0.95 × 0.20 × (E[end] − E[start])`. The cash-equal and net-equal MILPs instead impose `E[end] = E[start] = 15 kWh` and maximise cash or net, respectively. There is no intermediate terminal bonus. These are offline perfect-foresight, continuous-action bounds, not deployable controls. Only identical intervals and endpoints permit direct comparisons. A 48-hour fallback proof is **not** a 14-day optimum. Solver objective, dual bound, gap and complete simulator replay are recorded below."]
    if milp:
        lines.append("\nInitial February runtime gate: **"+milp["gate"]+"**. This permits attempting all 14-day objectives; it does not imply they all certified. A `kOptimal` row with replay agreement and a small gap is certified for its stated interval only. A replayable `kTimeLimit` incumbent is an achievable offline schedule with a solver upper bound, not a proven optimum.")
        lines += ["", "| Episode | Interval | Objective | Status | Certified | Objective AUD | Bound AUD | Relative gap | Replay agrees | Replay max discrepancy | Solver s | Final kWh |",
                  "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
        scope_order={"main_14d":0,"with_closing_16d":1,"first_48h":2}
        rows=sorted(milp["runs"].values(),
                    key=lambda item:(list(EPISODES).index(item["episode"]),
                                     scope_order[item["scope"]],
                                     ("adjusted","cash_equal","net_equal")
                                     .index(item["objective_mode"])))
        for item in rows:
            m=item.get("metrics",{})
            lines.append("| "+item["episode"]+" | "+item["scope"]+" | "+item["objective_mode"]+
                         " | "+item["status"]+" | "+str(item["certified"])+
                         " | "+fmt(item.get("objective_aud"))+
                         " | "+fmt(item.get("objective_bound_aud"))+
                         " | "+sci(item.get("relative_gap"))+
                         " | "+str(item.get("replay_agrees","—"))+
                         " | "+sci(item.get("replay_max_error"))+
                         " | "+fmt(item.get("solver_runtime_s"))+
                         " | "+fmt(m.get("final_soc")*Config().capacity_kwh if m else None)+" |")
        lines += ["", "### Matched opportunity comparisons", "",
                  "The 14-day adjusted objective uses the same initial energy, observations and evaluator terminal formula as each natural policy, so its adjusted gap is comparable despite different ending energy. Cash/net equal-energy MILP values require a practical policy with the **same complete interval and endpoint** before a direct gap can be reported.",
                  "", "| Episode | Certified 14-day adjusted bound AUD | Gap above provisional adjusted AUD | Gap above combined adjusted AUD |",
                  "| --- | ---: | ---: | ---: |"]
        for key in EPISODES:
            item=milp["runs"].get(f"{key}:main_14d:adjusted",{})
            if item.get("certified"):
                value=item["objective_aud"]
                lines.append("| "+key+" | "+" | ".join(fmt(x) for x in
                             (value,
                              value-cases[key]["policies"]["original"]["metrics"]["adjusted_reward"],
                              value-cases[key]["policies"]["combined"]["metrics"]["adjusted_reward"]))+" |")
        full_certified=all(milp["runs"].get(f"{key}:with_closing_16d:{mode}",{})
                           .get("certified") for key in EPISODES
                           for mode in ("cash_equal","net_equal"))
        if full_certified and all_closed:
            lines += ["", "The following equal-inventory gaps use the exact same 16-day observations and 15 kWh start/end energy for the offline optimum and each causally closed practical policy.",
                      "", "| Episode | Objective | Certified optimum AUD | Gap above provisional AUD | Gap above combined AUD |",
                      "| --- | --- | ---: | ---: | ---: |"]
            for key in EPISODES:
                for mode,field in (("cash_equal","full_cash_flow_aud"),
                                   ("net_equal","full_net_reward_aud")):
                    value=milp["runs"][f"{key}:with_closing_16d:{mode}"]["objective_aud"]
                    lines.append("| "+key+" | "+mode+" | "+" | ".join(fmt(x) for x in
                                 (value,
                                  value-cases[key]["policies"]["original"]["closing"][field],
                                  value-cases[key]["policies"]["combined"]["closing"][field]))+" |")
        else:
            lines.append("\nFull 16-day equal-energy MILP certification is incomplete. Its 14-day equal-energy objectives are separately bounded opportunities; they are not subtracted from the practical 16-day closing outcomes. Certified first-48-hour fallbacks, when present, also have a different interval.")
    else:
        lines.append("\nMILP diagnostic has not finished; no whole-episode optimum is claimed.")
    natural_cash={group:total(cases,keys,"combined","cash_flow")-
                  total(cases,keys,"original","cash_flow")
                  for group,keys in (("tuning",TUNING),("reused evaluation",REUSED))}
    natural_net={group:total(cases,keys,"combined","reward")-
                 total(cases,keys,"original","reward")
                 for group,keys in (("tuning",TUNING),("reused evaluation",REUSED))}
    ordinary_net={group:sum(cases[k]["policies"]["combined"]["spot_split"]
                            ["ordinary"]["net_aud"]-
                            cases[k]["policies"]["original"]["spot_split"]
                            ["ordinary"]["net_aud"] for k in keys)
                  for group,keys in (("tuning",TUNING),("reused evaluation",REUSED))}
    endpoint={key:cases[key]["policies"]["combined"]["end_energy_kwh"]-
                  cases[key]["policies"]["original"]["end_energy_kwh"]
              for key in EPISODES}
    all_keys=tuple(EPISODES)
    def physical_change(field):
        return (total(cases,all_keys,"combined",field)-
                total(cases,all_keys,"original",field))
    high_import={name:sum(_conditional(cases,key,name)["expensive_import_kwh"]
                          for key in EPISODES)
                 for name in ("original","combined")}
    lines += ["", "## Interpretation and limits", "",
              f"Across the two separately started tuning episodes, combined minus provisional was {fmt(natural_cash['tuning'])} AUD cash and {fmt(natural_net['tuning'])} AUD net after wear; {fmt(ordinary_net['tuning'])} AUD of the net difference came from ordinary-spot intervals. On the two reused evaluation episodes, the same differences were {fmt(natural_cash['reused evaluation'])} AUD cash and {fmt(natural_net['reused evaluation'])} AUD net, all ordinary-spot because those episodes had no >$1.10/kWh spikes. These are observed simulated differences, not evidence of actual household savings. The combined controller's ending stored energy differed from provisional by "+", ".join(f"{key} {fmt(value)} kWh" for key,value in endpoint.items())+". Thus lower ending energy is visible in February but is not a consistent four-episode direction. The common closing procedure tests its financial effect directly.",
              "", f"Summed across these four separately started episodes, combined versus provisional changed grid imports by {fmt(physical_change('import_kwh'))} kWh, curtailment by {fmt(physical_change('curtailed_kwh'))} kWh, battery throughput by {fmt(physical_change('throughput_kwh'))} kWh and modeled wear by {fmt(physical_change('wear'))} AUD. Under the fixed >=$0.30/kWh illustrative buy-price screen, it imported {fmt(high_import['combined'])} versus {fmt(high_import['original'])} kWh. Thus the improvement coexists with substantially more cycling and wear, while expensive-interval imports and solar curtailment were lower. These are measured associations across paired replays, not proof that any one forecast feature caused the gain.",
              "", "Closing may be expensive because it deliberately ignores future prices; its result is an equal-inventory accounting experiment rather than an optimised retail strategy. The MILP can use future episode prices, solar and load and continuous battery actions, and its cash/net equal-energy objectives are different from the practical MPC's fixed internal objective. Do not treat its gap as forecast error alone. The development months have been repeatedly examined; no final summer test, actual tariff or home telemetry was accessed.",
              "", "See [daily cash/net trajectories](../plots/continuous_financial_v1/daily_cumulative.png), [SOC paths](../plots/continuous_financial_v1/soc_paths.png), [paired gains](../plots/continuous_financial_v1/paired_differences.png), [battery actions and grid flows](../plots/continuous_financial_v1/actions_grid_flows.png) and [closing costs](../plots/continuous_financial_v1/closing_costs.png). All machine-readable results and traces are under [`data/derived/continuous_financial_v1`](derived/continuous_financial_v1/results.json).", ""]
    REPORT.write_text("\n".join(lines),encoding="utf-8")
    return REPORT


if __name__=="__main__":
    run()
