"""Replay held-out labels and alert counts directly from the city CSV, independently of the panel builder."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from features import graph_features
from prepare import HERE


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    args = cli.parse_args()
    inv = pd.read_csv(HERE/"inventory.csv")
    sites = inv[inv.split=="test"].sort_values("id")
    cache = args.cache
    archive = cache/"records-2024-08.zip"
    expected = json.loads((HERE/"sources.json").read_text())[archive.name]["sha256"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
    records = []
    cols = ["id","fecha","tipo_elem","carga","error","periodo_integracion"]
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as f:
        for chunk in pd.read_csv(f,sep=";",usecols=cols,chunksize=640_000):
            take = chunk[chunk.id.isin(sites.id) & (chunk.fecha >= "2024-08-22") &
                         (chunk.error=="N") & (chunk.tipo_elem=="URB")].copy()
            load = pd.to_numeric(take.carga, errors="coerce")
            size = pd.to_numeric(take.periodo_integracion, errors="coerce")
            records.append(take.loc[load.between(0,100) & size.gt(0), ["id","fecha","carga"]])
    original = pd.concat(records)
    original.fecha = pd.to_datetime(original.fecha)
    values = original.groupby(["id","fecha"]).carga.agg(["min","max"])
    assert values["min"].equals(values["max"])
    clock = pd.date_range("2024-08-22","2024-09-01",freq="15min",inclusive="left")
    frame = values["min"].unstack("id").reindex(index=clock,columns=sites.id)
    next1, next2, prior = frame.shift(-1), frame.shift(-2), frame.shift(1)
    eligible = (frame.notna() & next1.notna() & prior.notna()).iloc[1:-1]
    high = ((frame<70) & (prior<70) & (next1>=70)).iloc[1:-1] & eligible
    continuing = (next2>=70).iloc[1:-1] & high & next2.notna().iloc[1:-1]
    eligible2 = eligible & next2.notna().iloc[1:-1]
    gold = json.loads((HERE/"heldout_support.json").read_text())
    assert (eligible.to_numpy().sum(), high.to_numpy().sum(), continuing.to_numpy().sum(),
            eligible2.to_numpy().sum()) == (gold["eligible"], gold["site_onsets"],
            gold["sustained_site_onsets"], gold["sustained_eligible"])
    metrics = pd.read_csv(HERE/"heldout_metrics.csv").query("endpoint == 'onset'").set_index("arm")
    valid, pos = eligible.to_numpy().T, high.to_numpy().T
    target, slot = np.where(pos)
    trace = pd.DataFrame({"id":sites.id.to_numpy()[target],"street":sites.street.to_numpy()[target],
                          "issue_madrid":eligible.index[slot],"load_t_minus_15":prior.iloc[1:-1].to_numpy()[slot,target],
                          "load_t":frame.iloc[1:-1].to_numpy()[slot,target],"load_t_plus_15":next1.iloc[1:-1].to_numpy()[slot,target],
                          "load_t_plus_30":next2.iloc[1:-1].to_numpy()[slot,target]})
    for arm, row in metrics.iterrows():
        pred = np.load(HERE/"forecasts"/f"{arm}.npz")["test"]
        warn = (pred>=row.threshold) & valid
        assert ((warn & pos).sum(),(warn & ~pos).sum()) == (row.true_warnings,row.false_warnings)
        trace[arm+"_warn"] = warn[target,slot].astype(int)
    trace.sort_values(["issue_madrid","id"]).to_csv(HERE/"onset_trace.csv",index=False)
    # Vary every target history and all donors from the issue time onward.
    # The graph inputs at issue time must remain exactly the same.
    panel = np.load(cache/"panel.npz")
    assert np.array_equal(panel["ids"],inv.id)
    loads = panel["load"]
    altered = loads.copy()
    placement = pd.read_csv(HERE/"placements.csv")
    donor_ids = placement.loc[placement.design=="geo10","id"]
    donors = inv.loc[inv.set_index("id").index.get_indexer(donor_ids)]
    checks = [21*96+1,23*96+42,30*96+94]
    for t in checks:
        altered[:] = loads
        altered[inv.split!="donor"] = 99
        altered[:,t:] = 98
        left = graph_features(sites,donors,loads,np.array([t]))
        right = graph_features(sites,donors,altered,np.array([t]))
        np.testing.assert_array_equal(left,right)
    result = {"source_sha256":expected,"raw_eligible":int(valid.sum()),"raw_onsets":int(pos.sum()),
              "raw_sustained":int(continuing.to_numpy().sum()),"matched_operating_threshold_counts":len(metrics),
              "target_and_future_perturbation_issue_times":len(checks),"tested_sites_per_issue":len(sites)}
    (HERE/"raw_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
