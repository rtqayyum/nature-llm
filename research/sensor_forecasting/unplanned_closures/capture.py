"""Record bounded, time-stamped public RSS snapshots or an authorised National Highways DATEX stream."""
import argparse
import gzip
import hashlib
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from lxml import etree

ROADS = ("m1","m4","m6")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def now():
    return datetime.now(timezone.utc).isoformat()


def extract(body, mode):
    root=etree.fromstring(body,etree.XMLParser(resolve_entities=False,no_network=True))
    if mode=="rss":
        if root.tag!="rss" or root.find("channel") is None:
            raise ValueError("expected RSS channel")
        versions={}
        for item in root.findall("./channel/item"):
            identity=item.findtext("guid")
            if not identity or identity in versions:
                raise ValueError("missing or duplicate item identity")
            versions[identity]=hashlib.sha256(etree.tostring(item,method="c14n")).hexdigest()
        return root.findtext("./channel/lastBuildDate"),versions
    namespace=etree.QName(root).namespace or ""
    if "datex2.eu/" not in namespace.lower():
        raise ValueError("expected a DATEX II namespace")
    ts=root.xpath('//*[local-name()="publicationTime"]/text()')
    records=root.xpath('//*[local-name()="situationRecord"]')
    if len(ts)!=1 or datetime.fromisoformat(ts[0].replace("Z","+00:00")).tzinfo is None:
        raise ValueError("DATEX publication clock missing")
    versions={}
    for rec in records:
        rid=rec.get("id")
        if not rid or rid in versions:
            raise ValueError("missing or duplicate DATEX situation record ID")
        versions[rid]=hashlib.sha256(etree.tostring(rec,method="c14n")).hexdigest()
    return ts[0],versions


def capture(cache, label, url, mode, key):
    stamp=now()
    row={"stream":label,"mode":mode,"url":url,"request_at_utc":stamp}
    raw=None
    try:
        headers={"User-Agent":"nature-llm academic traffic timing study","Accept":"application/xml, application/rss+xml, text/xml"}
        if key:
            headers["Ocp-Apim-Subscription-Key"]=key
        with build_opener(NoRedirect).open(Request(url,headers=headers),timeout=30) as resp:
            raw=resp.read(64*1024*1024+1)
            row.update(received_at_utc=now(),http_status=resp.status,server_date=resp.headers.get("Date"))
        if len(raw)>64*1024*1024:
            raise ValueError("body exceeded 64 MiB")
        digest=hashlib.sha256(raw).hexdigest()
        bodypath=cache/"objects"/(digest+".xml.gz")
        if not bodypath.exists():
            tmp=bodypath.with_name(uuid.uuid4().hex+".tmp")
            tmp.write_bytes(gzip.compress(raw,mtime=0))
            tmp.replace(bodypath)
        publication,items=extract(raw,mode)
        row.update(state="ok",sha256=digest,bytes=len(raw),publisher_clock=publication,item_versions=items)
    except (OSError,ValueError,etree.XMLSyntaxError) as err:
        row.update(state="error",finished_at_utc=now(),error=type(err).__name__,http_status=getattr(err,"code",row.get("http_status")))
    path=cache/"receipts"/(label+"_"+stamp.replace(":","-")+"_"+uuid.uuid4().hex[:8]+".json")
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(row,indent=2)+"\n")
    temp.replace(path)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--mode",choices=["rss","official"],default="rss")
    p.add_argument("--polls",type=int,default=1)
    p.add_argument("--seconds",type=int,default=60)
    a=p.parse_args()
    if a.polls<1 or a.seconds<1:
        p.error("polls and seconds must be positive")
    key=None
    streams={r:"https://motorways.me/"+r+".rss" for r in ROADS}
    if a.mode=="official":
        url=os.environ.get("NH_CLOSURES_URL","")
        parsed=urlsplit(url)
        if (parsed.scheme!="https" or not (parsed.hostname or "").endswith(".nationalhighways.co.uk")
             or parsed.username or parsed.password or parsed.fragment
             or any(k.lower() in {"key","subscription-key","access_token","token","api_key","apikey"}
                    for k,_ in parse_qsl(parsed.query))):
            p.error("provide the authorised HTTPS National Highways unplanned DATEX endpoint in NH_CLOSURES_URL")
        key=os.environ.get("NH_CLOSURES_KEY")
        streams={"national_highways":url}
    (a.directory/"objects").mkdir(parents=True,exist_ok=True)
    (a.directory/"receipts").mkdir(exist_ok=True)
    for n in range(a.polls):
        start=time.monotonic()
        with ThreadPoolExecutor(len(streams)) as pool:
            results=list(pool.map(lambda pair:capture(a.directory,*pair,a.mode,key),streams.items()))
        print([(r["stream"],r["state"],len(r.get("item_versions",{}))) for r in results],flush=True)
        if n+1<a.polls:
            time.sleep(max(0,a.seconds-(time.monotonic()-start)))


if __name__=="__main__":
    main()
