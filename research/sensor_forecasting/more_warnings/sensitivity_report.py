"""Describe the registered spring sensitivity settings after the primary decision."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sources import AREAS, COHORTS, HERE, panel
from operating import issued, metrics, outcomes
from score_results import bootstrap, rule
from targets import build_cases

METHODS = {"reference":("reference",.25), "primary_schedule":("schedule",.25),
           "strict_schedule":("schedule",.10), "combined":("combined_two",.25), "permissive_combined":("combined_two",.50)}


def collect(cache):
    lock = json.loads((HERE/"development_lock.json").read_text())
    ev, alarms = [], []
    for key in COHORTS:
        sites,clock,speed,_,valid = panel(cache,key)
        cases = build_cases(sites,clock,speed,valid)
        lookups = outcomes(cases)
        with np.load(HERE/"forecasts"/f"{key}.npz") as scores:
            for name,(arm,budget) in METHODS.items():
                cut, reset = rule(lock,arm,budget)
                slots = [issued(s,cut,reset) for s in scores[arm]]
                m,aa,ee = metrics(cases,lookups,slots,detail=True)
                ev.extend((key,name,*r) for r in ee)
                alarms.extend((key,name,*r) for r in aa)
    events = pd.DataFrame(ev,columns=["cohort","arm","section","onset_order","onset_slot","hit"])
    al = pd.DataFrame(alarms,columns=["cohort","arm","section","issue_slot","outcome","onset_slot"])
    comparisons = [("strict_schedule","reference"),("combined","reference"),("permissive_combined","reference")]
    ci = bootstrap(events,lock,HERE,AREAS,COHORTS,False,requested=comparisons)
    ci.to_csv(HERE/"sensitivity_intervals.csv",index=False)
    rows = []
    for area in [*AREAS,"pooled"]:
        ev = events if area=="pooled" else events[events.cohort.str.startswith(area)]
        aa = al if area=="pooled" else al[al.cohort.str.startswith(area)]
        for name in METHODS:
            group = aa[aa.arm==name]
            hits = group[group.outcome=="hit"]
            false = sum(group.outcome=="false")
            unknown = sum(group.outcome=="unverified")
            e = (ev.arm==name).sum()
            assert len(hits)==ev[ev.arm==name].hit.sum()
            rows.append({"area":area,"method":name,"events":e,"warned":len(hits),"verified_false":false,
                         "unverified":unknown,"issued":len(group),"median_lead_minutes":((hits.onset_slot-hits.issue_slot)*15).median(),
                         "recall":len(hits)/e,"verified_precision":len(hits)/(len(hits)+false) if len(hits)+false else None})
    pd.DataFrame(rows).to_csv(HERE/"sensitivity_summary.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    collect(cli.parse_args().cache)
