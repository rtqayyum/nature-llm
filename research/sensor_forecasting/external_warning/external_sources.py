"""Acquire the fixed external sites without computing targets, fitting models or scoring forecasts."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import EXTERNAL,HERE,MONTHLY
from acquire import SOURCES,fetch_report,select_inventory,sha,store_receipts,xy_km
from panels import save_panel,uk_records


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--frozen-map",action="store_true")
    a=cli.parse_args()
    if not a.frozen_map:
        assert sha((a.cache/"uk-sites.json").read_bytes())==SOURCES["uk-sites.json"]
        sites,_=select_inventory(a.cache,{EXTERNAL:(51.5105,-.5950,("M4","M25","M40"))},include_madrid=False)
        prior=pd.read_csv(MONTHLY/"inventory.csv")
        prior=prior[prior.region!="Madrid"]
        assert not set(sites.id)&set(prior.id)
        ax,ay=xy_km(sites.lat.to_numpy(),sites.lon.to_numpy(),52)
        bx,by=xy_km(prior.lat.to_numpy(),prior.lon.to_numpy(),52)
        nearest=float(np.hypot(ax[:,None]-bx,ay[:,None]-by).min())
        sites.to_csv(HERE/"external_inventory.csv",index=False)
        info={"region":EXTERNAL,"sites":len(sites),"sections":sites.section.nunique(),
              "same_detector_ids":0,"minimum_distance_to_any_English_development_site_km":nearest}
        (HERE/"geographic_separation.json").write_text(json.dumps(info,indent=2)+"\n")
    else:
        sites=pd.read_csv(HERE/"external_inventory.csv")
    folder="external_webtris"
    (a.cache/folder).mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(5) as pool:
        req=list(sites.itertuples())
        receipts=[]
        for j,receipt in enumerate(pool.map(lambda r:fetch_report(r,a.cache,"25012026","28022026",folder),req),1):
            receipts.append(receipt)
            if j%25==0 or j==len(req):
                print(f"{j}/{len(req)} external source responses",flush=True)
    if any("error" in r for r in receipts):
        raise RuntimeError([r for r in receipts if "error" in r])
    manifest=HERE/"external_sources.csv"
    store_receipts(pd.DataFrame(receipts),manifest,a.cache,a.frozen_map)
    sites=sites.sort_values("id")
    clock=pd.date_range("2026-01-25","2026-03-01",freq="15min",inclusive="left")
    records=uk_records(a.cache,sites,clock,manifest,folder)
    save_panel(a.cache,EXTERNAL,sites,clock,records)


if __name__=="__main__":
    main()
