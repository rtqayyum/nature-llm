"""Check feature visibility and trace sampled forecast matches to raw agency records."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from sources import CENTRES, CONFIRM, COHORTS, FRESH, HERE, MONTHLY, PRIOR, inventory, panel, sha
from common import sections_of
from census import site_eligibility
from episodes import WARMUP, link_runs, neighbors, site_runs
from predictors import make_packet


def visibility(arrays):
    sites, clock, speed, flow, valid = arrays
    original = make_packet(arrays)["pressure"]
    for parity in (0, 1):
        target = (sites.band_km.to_numpy()//5)%2 == parity
        keep = (sections_of(sites).band_km.to_numpy()//5)%2 == parity
        for issue in [WARMUP+5, WARMUP+13*96+32, len(clock)-16]:
            v, f, q = speed.copy(), flow.copy(), valid.copy()
            v[target], f[target], q[target] = 149., 10., True
            v[:,issue:], f[:,issue:], q[:,issue:] = 2., 70., True
            changed = make_packet((sites,clock,v,f,q))["pressure"]
            np.testing.assert_array_equal(changed[keep,issue-WARMUP], original[keep,issue-WARMUP])
    return 6


def read_raw(cache, cohort, site, manifest):
    raw = gzip.decompress((cache / ("raw_"+cohort) / f"{site}.json.gz").read_bytes())
    assert sha(raw) == manifest.loc[site,"sha256"]
    rows = pd.DataFrame(json.loads(raw)["Rows"])
    q = pd.to_numeric(rows["Time Interval"])
    rows["time"] = pd.to_datetime(rows["Report Date"]).dt.normalize() + pd.to_timedelta(q*15, unit="min")
    rows["kmh"] = pd.to_numeric(rows["Avg mph"],errors="coerce")*1.609344
    rows["volume"] = pd.to_numeric(rows["Total Volume"],errors="coerce")
    obs = rows[["time","kmh","volume"]].drop_duplicates()
    obs = obs[~obs.duplicated("time", keep=False)].sort_values("time").set_index("time")
    return obs


def run(cache, confirmation=False):
    output = CONFIRM if confirmation else HERE
    cohorts = FRESH if confirmation else COHORTS
    issues = pd.read_csv(output/"issued.csv.gz")
    trace, cover = [], []
    lock = json.loads((HERE/"development_lock.json").read_text())
    arms = [lock["historical_choice"],"pressure","reference"]
    if confirmation:
        arms.insert(0, lock["live_history_comparison"])
    for key in cohorts:
        arrays = panel(cache, key)
        sites, clock, speed, _, valid = arrays
        comparisons = visibility(arrays)
        ref, keep, _ = site_eligibility(sites, clock, speed, valid)
        chosen, row = None, None
        for arm in arms:
            found = issues.query("cohort == @key and arm == @arm and outcome == 'hit'").sort_values(["issue_slot","section"])
            if len(found):
                chosen, row = arm, found.iloc[0]
                break
        cover.append({"cohort":key,"mapped_sites":len(sites),"sections":sites.section.nunique(),"eligible_sites":int(keep.sum()),
                      "hidden_future_perturbations":comparisons})
        if row is None:
            continue
        segment = sites.index[(sites.section==row.section) & keep].to_numpy()
        points = sites.iloc[segment].reset_index(drop=True)
        runs = site_runs(speed[segment],valid[segment],ref[segment],np.ones(len(segment),bool),.6)
        runs["component"] = link_runs(runs,neighbors(points),valid[segment])
        onset, issue = int(row.onset_slot)+WARMUP, int(row.issue_slot)+WARMUP
        manifest = pd.read_csv(output/"sources"/f"{key}.csv").set_index("id")
        event = next(g for _,g in runs.groupby("component") if g.i.nunique()>=2 and g.start.min()==onset)
        first = event.sort_values(["start","i"]).drop_duplicates("i").head(2)
        for r in first.itertuples():
            s = points.iloc[r.i]
            data = read_raw(cache,key,s.id,manifest)
            fullnight = clock[:WARMUP][clock[:WARMUP].hour < 6]
            night = data.reindex(fullnight)
            good = night.kmh.between(0,160,inclusive="right") & (night.volume>0)
            raw_ref = np.quantile(night.loc[good,"kmh"], .85)
            np.testing.assert_allclose(raw_ref, ref[segment[r.i]], rtol=0,atol=1e-10)
            recorded = data.reindex(clock[r.start-2:r.start+2])
            kmh = recorded.kmh.to_numpy()
            np.testing.assert_allclose(kmh, speed[segment[r.i],r.start-2:r.start+2])
            assert (recorded.volume>0).all() and (kmh[:2]>.6*raw_ref).all() and (kmh[2:]<=.6*raw_ref).all()
            trace.append({"cohort":key,"arm":chosen,"section":row.section,"issue":str(clock[issue]),
                          "section_onset":str(clock[onset]),"lead_minutes":(onset-issue)*15,"site":s.site,"id":int(s.id),
                          "site_onset":str(clock[r.start]),"reference_kmh":raw_ref,"threshold_kmh":.6*raw_ref,
                          **dict(zip(["minus30_kmh","minus15_kmh","onset_kmh","plus15_kmh"],kmh)),
                          "raw_sha256":manifest.loc[s.id,"sha256"]})
    previous = pd.concat([pd.read_csv(PRIOR/"external_inventory.csv"),pd.read_csv(MONTHLY/"inventory.csv").query("region != 'Madrid'")])
    if confirmation:
        previous = pd.concat([previous,inventory("bristol")])
    separation = {}
    for area in (CENTRES if confirmation else ["bristol"]):
        sites = inventory(area)
        ang = np.pi/180
        lat1,lat2 = sites.lat.to_numpy()[:,None]*ang, previous.lat.to_numpy()*ang
        dlon = (sites.lon.to_numpy()[:,None]-previous.lon.to_numpy())*ang
        hav = np.sin((lat1-lat2)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
        separation[area] = float(2*6371.0088*np.arcsin(np.sqrt(hav)).min())
        assert not set(sites.id)&set(previous.id)
        previous = pd.concat([previous,sites])
    fields = ["cohort","arm","section","issue","section_onset","lead_minutes","site","id","site_onset","reference_kmh",
              "threshold_kmh","minus30_kmh","minus15_kmh","onset_kmh","plus15_kmh","raw_sha256"]
    pd.DataFrame(trace,columns=fields).to_csv(output/"source_examples.csv",index=False)
    pd.DataFrame(cover).to_csv(output/"coverage.csv",index=False)
    metadata={"minimum_distance_to_old_english_sites_km":separation,"shared_site_ids":0,
              "feature_visibility_checks":sum(c["hidden_future_perturbations"] for c in cover),
              "traced_detector_runs":len(trace),"February_control_values_reproduced":lock["february_controls"]}
    if not confirmation:
        metadata = {"minimum_bristol_distance_to_old_english_sites_km":separation["bristol"],
                    **{k:v for k,v in metadata.items() if k!="minimum_distance_to_old_english_sites_km"}}
    (output/"audit.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--confirmation", action="store_true")
    args=cli.parse_args()
    with threadpool_limits(limits=2):
        run(args.cache, args.confirmation)
