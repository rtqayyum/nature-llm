"""Check the individual public archive lookup for every sampled record."""
import argparse
import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from lxml import html

from archive import HERE, URL, sha


def check(folder, identity):
    path=folder/(identity+".html.gz")
    receipt=folder/(identity+".json")
    if not path.exists() or not receipt.exists():
        args=urlencode(dict(road="",region="",date="",id=identity)).encode()
        req=Request(URL,data=args,headers={"Referer":"https://www.traffic-update.co.uk/archive/"})
        with urlopen(req,timeout=30) as r:
            b=r.read()
            meta={"id":identity,"research_received_utc":datetime.now(timezone.utc).isoformat(),"status":r.status,"sha256":sha(b)}
        path.write_bytes(gzip.compress(b,mtime=0));receipt.write_text(json.dumps(meta))
    else:
        b=gzip.decompress(path.read_bytes());meta=json.loads(receipt.read_text());assert sha(b)==meta["sha256"]
    h=html.fromstring(b)
    rows=h.xpath('//*[contains(concat(" ",normalize-space(@class)," ")," natIncident ")]')
    labels=[];bodies=[];times=[];structured=0
    for row in rows:
        labels.extend(row.xpath('./p/em/text()'))
        bodies.append(sha(" ".join(" ".join(row.xpath("./p/text()")).split()).encode()))
        times.append("|".join(row.xpath('./p/em/b/text()')[:2]))
        structured+=len(row.xpath('.//*[@data-version or @data-received-at or @data-published-at]'))
    receipt_label=bool(re.search(r"received|retrieved|first seen|fetched|captured|poll time"," ".join(labels),re.I))
    return {**meta,"records":len(rows),"distinct_bodies":len(set(bodies)),"distinct_report_clocks":len(set(times)),
            "explicit_receipt_label":receipt_label,"structured_version_or_receipt_tags":structured,
            "body_digests":"|".join(sorted(set(bodies)))}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    folder=p.parse_args().folder;folder.mkdir(parents=True,exist_ok=True)
    sample=pd.read_csv(HERE/"sample.csv")
    with ThreadPoolExecutor(3) as pool:
        records=list(pool.map(lambda x:check(folder,x),sample.archive_id))
    d=pd.DataFrame(records)
    d.to_csv(HERE/"record_version_checks.csv",index=False)
    print(d[["records","distinct_bodies","explicit_receipt_label","structured_version_or_receipt_tags"]].value_counts().to_string())
