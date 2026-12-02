"""Summarise the bounded same-state MPC approximation experiment."""

import json
from solaralpha.historical_pipeline import ROOT
from solaralpha.mpc_numerical_audit import RESULT


REPORT=ROOT/"data/MPC_NUMERICAL_AUDIT.md"


def table(headers,rows):
    return "| "+" | ".join(headers)+" |\n| "+" | ".join("---" for _ in headers)+" |\n"+"\n".join(
        "| "+" | ".join(str(v) for v in row)+" |" for row in rows)+"\n"


def render(raw):
    cases=raw["cases"]
    lines=["# Bounded MPC numerical audit", "",
           "This is a **same-state, predicted-objective diagnostic**, not a financial "
           "episode backtest or controller retuning. The six states are the saved "
           "July/September/November observed and capped decisions from the prior "
           "[dynamic-value study](DYNAMIC_TERMINAL_RESULTS.md). Main and tail "
           "forecasts, battery configuration, candidate requests and $0.15/kWh "
           "far-end value are identical within each comparison. "
           "[Prespecified audit design](SOLAR_FORECAST_EXPERIMENT_SPEC.md).", "",
           "## Objective normalization", "",
           "The direct 18-hour planner scores `sum_216 predicted interval rewards + "
           "0.95 × 0.15 × E_216`. The 12-hour continuation planner scores "
           "`sum_144 predicted interval rewards + V(E_144)`, where "
           "`V(E)=J_tail(E)−J_tail(E_min)`. For a comparable number, every direct "
           "score below also subtracts the **same** `J_tail(E_min)` constant. This "
           "does not change its action. The direct terminal SOC is at 18 hours; "
           "the continuation terminal SOC is at 12 hours and must not be read "
           "as the same physical instant. The instrumented recurrence checks its "
           "first request against the untouched `forecast_action` at each resolution.", "",
           "## Actions, scores and runtime by energy resolution", ""]
    rows=[]
    for case,entry in cases.items():
        for spacing in ("0.25","0.125","0.05"):
            v=entry["resolutions"][spacing]
            d=v["direct_18h"];c=v["continuation_12h"]
            rows.append((case,spacing,f"{d['requested_kw']:.3f}/{d['executed_kw']:.3f}",
                         f"{c['requested_kw']:.3f}/{c['executed_kw']:.3f}",
                         f"{d['predicted_objective_normalized_aud']:.5f}",
                         f"{c['predicted_objective_normalized_aud']:.5f}",
                         f"{v['objective_difference_aud']:.5f}",
                         f"{d['planned_terminal_soc']:.1%}/{c['planned_terminal_soc']:.1%}",
                         f"{d['runtime_s']:.3f}/{c['runtime_s']:.3f}",
                         f"{d['collisions']}/{c['collisions']}"))
    lines += ["Requests/executed actions are kW; scores and direct-minus-continuation "
              "differences are predicted AUD after the common constant subtraction. "
              "Runtime is seconds per single same-state planning call, not controller "
              "episode runtime. Collisions count candidate arrivals at already occupied "
              "battery-energy bins during each forward search.","",
              table(("Scenario:date","Bin kWh","Direct request/executed",
                     "Continuation request/executed","Direct objective AUD",
                     "Continuation objective AUD","Direct − continuation AUD",
                     "Terminal SOC 18h/12h","Runtime direct/continuation s",
                     "Within-bin collisions direct/continuation"),rows),""]
    rows=[]
    for case,entry in cases.items():
        v=entry["resolutions"]["0.25"]
        for method in ("direct_18h","continuation_12h"):
            m=v[method];reward_only=m["reward_only_pruning"];two=m["two_survivors_per_bin"]
            rows.append((case,method,f"{m['requested_kw']:.3f}",
                         f"{m['next_best_first_gap_aud']:.5f}",
                         f"{reward_only['requested_kw']:.3f}",
                         f"{reward_only['predicted_objective_normalized_aud']-m['predicted_objective_normalized_aud']:.5f}",
                         f"{two['requested_kw']:.3f}",
                         f"{two['predicted_objective_normalized_aud']-m['predicted_objective_normalized_aud']:.5f}",
                         m['replacements'],m['discarded']))
    lines += ["## Within-bin survivor and forced-first diagnostics", "",
              "The selected-versus-next-first score is computed by rerunning the same "
              "search with each possible first request fixed. A **negative** value "
              "means the original one-survivor pruning lost a better plan even under "
              "its own predicted objective. `Reward-only` removes the intermediate "
              "terminal term from the survivor ranking; `two per bin` retains two "
              "distinct exact-energy survivors. Both are diagnostic variants only. "
              "Objective deltas below are relative to the original one-survivor score.","",
              table(("Scenario:date","Method","Original first kW",
                     "Selected − next forced AUD","Reward-only first kW",
                     "Reward-only Δ AUD","Two/bin first kW","Two/bin Δ AUD",
                     "Replacements","Discarded"),rows),""]
    milp=[]
    for case,entry in cases.items():
        if "continuous_milp" in entry:
            m=entry["continuous_milp"]
            d=entry["resolutions"]["0.25"]["direct_18h"]
            milp.append((case,m['status'],f"{m['gap']:.2g}",
                         f"{m['objective_normalized_aud']:.5f}",
                         f"{d['predicted_objective_normalized_aud']:.5f}",
                         f"{m['objective_normalized_aud']-d['predicted_objective_normalized_aud']:.5f}",
                         f"{m['requested_kw']:.3f}/{m['executed_kw']:.3f}",
                         f"{m['terminal_soc']:.1%}",f"{m['runtime_s']:.3f}",
                         str(m['replay_agrees'])))
    lines += ["## Continuous-action offline reference", "",
              "HiGHS solves the **same predicted 216 intervals**, physical limits and "
              "$0.15 far-end objective but permits any continuous charge/discharge "
              "power. Its first action and optimum are therefore a broader-action "
              "reference, not a numerical ground truth for the four-request MPC. "
              "Only certified, simulator-replayed results are interpreted.","",
              table(("Scenario:date","Status","MIP gap","MILP objective AUD",
                     "Direct MPC AUD","MILP advantage AUD","MILP request/executed kW",
                     "18h SOC","Runtime s","Replay agrees"),milp),""]
    lines += ["## Interpretation and controller status", "",
              "At 20 September 18:45, direct and continuation both request about "
              "−1.76 kW at every tested resolution. Their 0.25 kWh normalized "
              "objectives differ by under $0.001, and the certified continuous MILP "
              "matches the direct objective within solver/replay tolerance. "
              "This sample does not indicate a meaningful numerical problem.","",
              "At capped 26 November 19:00, the 0.25 kWh continuation chooses "
              "discharge while direct planning chooses hold. Holding the first "
              "request fixed in the continuation search actually scores about "
              "$0.0057 **better** than its chosen discharge; retaining two survivors "
              "per bin recovers about $0.0170 and the hold. At 0.125 and 0.05 kWh "
              "the two planners also hold. This is direct evidence of a bounded "
              "one-survivor bin-merging error, not evidence that a different economic "
              "terminal value is needed. The continuous MILP finds about $0.0146 "
              "above direct MPC using its broader power choices, with the same hold "
              "first action.","",
              "At 4 July 08:05, continuation requests a small solar-surplus charge "
              "while direct planning holds at all three resolutions. The "
              "continuation's predicted advantage over its forced hold is only about "
              "$0.0007 at 0.25 kWh, so its *action* is near a tie under its own "
              "approximation. Direct planning prefers hold by about $0.0313. "
              "Refining the grid does not remove this discrepancy; the backward "
              "interpolated tail approximation remains a plausible cause. "
              "It is not valid to infer realised episode profit from these predicted "
              "single-decision gaps.","",
              "The largest demonstrated first-action numerical gaps here are cents "
              "or fractions of a cent in the **predicted** objective. Repeated "
              "replanning could accumulate effects, and this audit does not measure "
              "that episode-level impact. The original 12-hour, 0.25 kWh, fixed "
              "$0.15 controller remains unchanged. The 0.25 kWh pruning weakness "
              "is documented for a separately reviewed algorithmic milestone, "
              "without relabeling dynamic valuation itself as inferior. "
              "Run `.venv\\Scripts\\python.exe -m solaralpha.mpc_numerical_audit` "
              "to reproduce the checkpoint; the full action paths and forced-first "
              "scores are in `data/derived/solar_forecast_v1/mpc_numerical_audit.json`.",""]
    return "\n".join(lines)


def main():
    data=json.loads(RESULT.read_text(encoding="utf-8"))
    if len(data["cases"])!=6:
        raise ValueError("Numerical audit is incomplete")
    REPORT.write_text(render(data),encoding="utf-8")
    print("Wrote",REPORT)


if __name__=="__main__":
    main()
