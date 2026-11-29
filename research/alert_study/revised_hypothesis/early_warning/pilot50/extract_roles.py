"""Use the published 7B extractor on the pilot's old and revised wordings."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from select_sample import HERE, STUDY
sys.path.insert(0,str(STUDY/"may_validation"))
from collect_text import MODEL, PROMPT_SHA, digest
from infer import infer
from run_extraction_job import server


def extract(cache, output):
    cache.mkdir(parents=True,exist_ok=True)
    prompt=(STUDY/"may_parser/prompt_examples.txt").read_bytes()
    if digest(prompt)!=PROMPT_SHA:
        raise ValueError("Changed prompt")
    inventory={}
    shards=STUDY/"may_validation/parser_shards"
    locked=json.loads((STUDY/"may_validation/qwen_forecasts/receipt.json").read_text())
    # The source receipt pins every first-notice extraction shard.
    expected=locked["extraction"]["files"] if "extraction" in locked else None
    if not expected:
        raise ValueError("Missing extraction inventory")
    for name,ref in expected.items():
        data=(shards/name).read_bytes()
        if digest(data)!=ref["sha256"]:
            raise ValueError("Changed first-notice shard "+name)
        for record in json.loads(gzip.decompress(data)):
            inventory[record["key"]]=record
    cases={}
    for line in (HERE/"notice_pairs.jsonl").read_text().splitlines():
        event=json.loads(line)
        for v in event["versions"][-2:]:
            row=dict(event_id=event["event_id"],alert_id=v["alert_id"],routes=v["affected"],
                     header=v["header"],description=v["description"])
            payload=json.dumps([row[k] for k in ("routes","header","description")],
                               ensure_ascii=False,separators=(",",":")).encode()
            row["key"]=digest(PROMPT_SHA.encode()+b"\0"+MODEL.encode()+b"\0"+payload)
            cases[row["alert_id"]]=row
    unique={r["key"]:r for r in cases.values()}
    missing=[c for key,c in sorted(unique.items()) if key not in inventory]
    print(len(cases),"notices",len(unique),"distinct",len(missing),"require new inference",flush=True)
    generated={}
    if missing:
        with server(cache) as url, TemporaryDirectory(dir=cache) as tmp:
            path=Path(tmp)/"outputs.json"
            infer(missing,prompt.decode().strip(),url,path)
            for source,answer in zip(missing,json.loads(path.read_text()),strict=True):
                if answer["alert_id"]!=source["alert_id"] or answer["event_id"]!=source["event_id"]:
                    raise ValueError("Wrong generation identity")
                generated[source["key"]]=answer
    outputs=[]
    for ident,case in sorted(cases.items(),key=lambda p:int(p[0])):
        key=case["key"]
        saved=inventory.get(key) or generated[key]
        outputs.append(dict(alert_id=ident,event_id=case["event_id"],key=key,
                            source="fixed_first_notice_shard" if key in inventory else "pilot_cpu",
                            representative_alert_id=saved["alert_id"],raw=saved["raw"],
                            finish_reason=saved["finish_reason"],usage=saved["usage"]))
    output.write_text(json.dumps(dict(model=MODEL,prompt_sha256=PROMPT_SHA,outputs=outputs),
                                 ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_cache",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args();extract(a.model_cache,a.output)
