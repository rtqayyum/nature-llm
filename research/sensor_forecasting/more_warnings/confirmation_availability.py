"""Inspect exact forecast-period source coverage and verify both published API hosts."""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from sources import CONFIRM, FRESH, dates, inventory, sha
from acquire import BASES


def audit(cache):
    rows, requests = [], []
    for cohort in FRESH:
        window = dates(cohort)
        first, final = window[7*96], window[-1]
        area = cohort.split("_")[0]
        ledger = pd.read_csv(CONFIRM/"sources"/f"{cohort}.csv").set_index("id")
        total = inside = inside_sites = 0
        last = ""
        for site in ledger.index:
            raw = gzip.decompress((cache/f"raw_{cohort}"/f"{site}.json.gz").read_bytes())
            assert sha(raw)==ledger.loc[site,"sha256"]
            rr = json.loads(raw)["Rows"] if raw else []
            assert len(rr)==ledger.loc[site,"returned_rows"]
            in_site = 0
            for r in rr:
                date = r["Report Date"][:10]
                slot = int(r["Time Interval"])
                assert 0 <= slot < 96
                last = max(last,f"{date} {slot//4:02d}:{(slot%4)*15:02d}")
                in_site += first.strftime("%Y-%m-%d") <= date <= final.strftime("%Y-%m-%d")
            inside_sites += int(in_site>0)
            total += len(rr)
            inside += in_site
        rows.append({"cohort":cohort,"requested_sites":len(ledger),"source_rows_including_reference_week":total,
                     "source_rows_in_forecast_month":inside,"sites_with_forecast_month_rows":inside_sites,
                     "last_returned_interval_start":last or None})
        site = int(inventory(area).id.min())
        suffix = f"reports/daily?sites={site}&start_date={first:%d%m%Y}&end_date={final:%d%m%Y}&page=1&page_size=4000"
        for base in BASES:
            requests.append((cohort, site, base+suffix))
    def check(item):
        cohort, site, url = item
        with urlopen(Request(url,headers={"User-Agent":"nature-llm public traffic research"}), timeout=45) as r:
            status, raw = r.status, r.read()
        n = len(json.loads(raw)["Rows"]) if raw else 0
        return {"cohort":cohort,"site":site,"url":url,"http_status":status,"returned_rows":n,"sha256":sha(raw)}
    with ThreadPoolExecutor(4) as pool:
        checks = list(pool.map(check,requests))
    pd.DataFrame(rows).to_csv(CONFIRM/"availability.csv", index=False)
    pd.DataFrame(checks).to_csv(CONFIRM/"host_checks.csv", index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    audit(cli.parse_args().cache)
