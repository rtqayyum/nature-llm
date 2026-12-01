"""Freeze map-only study cohorts and normalize official WebTRIS site records."""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FOLLOW = HERE.parent / "more_warnings"
sys.path.insert(0, str(FOLLOW))
from sources import MONTHLY, PRIOR, panel as old_panel
from acquire import SOURCES, fetch_report, select_inventory, sha, store_receipts
from panels import save_panel, uk_records

CENTRES = {"kent": (51.2704, .5227, ("M2","M20","M26")),
           "sheffield": (53.3811, -1.4701, ("M1","M18","M180"))}
DEV = [f"{s}_{m}" for s in ("bristol","slough") for m in ("may","june")]
TEST = [f"{s}_{m}" for s in CENTRES for m in ("april","may")]
TIMING = {"leicester":(52.6369,-1.1398,("M1","M69","M6")),
          "preston":(53.7632,-2.7031,("M6","M55","M61","M65"))}
TIMING_TEST = [f"{s}_{m}" for s in TIMING for m in ("march","april")]


def clock_for(key):
    area,month=key.split("_")
    months={"history":"2026-01-01" if area in TIMING else "2026-02-01", "march":"2026-03-01", "april":"2026-04-01", "may":"2026-05-01"}
    start = pd.Timestamp(months[month])
    return pd.date_range(start-pd.Timedelta(days=7), start+pd.offsets.MonthBegin(1), freq="15min", inclusive="left")


def arrays(cache, key):
    area = key.split("_")[0]
    if area not in CENTRES and area not in TIMING:
        return old_panel(cache,key)
    output=HERE/"timing" if area in TIMING else HERE
    sites = pd.read_csv(output/"sources"/f"{area}_inventory.csv").sort_values("id").reset_index(drop=True)
    clock = clock_for(key)
    with np.load(cache/f"road_panel_{key}.npz") as z:
        assert np.array_equal(z["ids"],sites.id)
        speed,flow = z["speed"],z["flow"]
        valid = z["quality"] & (speed>0) & (speed<=160) & (flow>0)
    assert speed.shape==(len(sites),len(clock))
    return sites,clock,speed,flow,valid


def commission_arrays(cache,area):
    sites,c,s,f,ok = arrays(cache,area+"_history")
    n=21*96
    return sites,c[-n:],s[:,-n:],f[:,-n:],ok[:,-n:]


def acquire(cache,timing=False):
    assert sha((cache/"uk-sites.json").read_bytes()) == SOURCES["uk-sites.json"]
    receipt = (HERE/"timing" if timing else HERE)/"sources"
    receipt.mkdir(exist_ok=True)
    earlier = pd.concat([pd.read_csv(PRIOR/"external_inventory.csv"),pd.read_csv(MONTHLY/"inventory.csv").query("region != 'Madrid'"),
                         pd.read_csv(FOLLOW/"bristol_inventory.csv"),*[pd.read_csv(p) for p in (FOLLOW/"confirmation").glob("*_inventory.csv")]])
    centres,cohorts=(TIMING,TIMING_TEST) if timing else (CENTRES,TEST)
    if timing:
        earlier=pd.concat([earlier,*[pd.read_csv(p) for p in (HERE/"sources").glob("*_inventory.csv")]])
    sites_by_area={}
    for area, centre in centres.items():
        sites,_ = select_inventory(cache,{area.title():centre},include_madrid=False)
        assert not set(sites.id)&set(earlier.id)
        earlier = pd.concat([earlier,sites])
        sites.to_csv(receipt/f"{area}_inventory.csv",index=False)
        sites_by_area[area] = sites.sort_values("id").reset_index(drop=True)
    for key in [area+"_history" for area in centres]+cohorts:
        area=key.split("_")[0]
        sites=sites_by_area[area]
        clock=clock_for(key)
        start,end = (v.strftime("%d%m%Y") for v in (clock[0],clock[-1]))
        folder="raw_"+key
        (cache/folder).mkdir(exist_ok=True)
        def fetch(row):
            return fetch_report(row,cache,start,end,folder)
        with ThreadPoolExecutor(8) as pool:
            rows=list(pool.map(fetch,sites.itertuples()))
        errors=[x for x in rows if "error" in x]
        if errors:
            raise RuntimeError(errors[:2])
        file=receipt/f"{key}.csv"
        store_receipts(pd.DataFrame(rows),file,cache,file.exists())
        records=uk_records(cache,sites,clock,file,folder)
        save_panel(cache,key,sites,clock,records)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--timing",action="store_true")
    args=cli.parse_args()
    acquire(args.cache,args.timing)
