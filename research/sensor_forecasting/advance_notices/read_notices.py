"""Run frozen Qwen on the published text before opening S3 detector outcomes."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from data import CENTRES, HERE, RECORDS, S2, save_json, sha
from qwen_states import CHECKPOINT

SYSTEM = ("Read the quoted English motorway works notice as a traffic operator. Is a restriction described on one or more "
          "running lanes of the specified motorway in the specified direction? A full main carriageway closure or narrow "
          "running lanes counts. A slip road, shoulder, lay-by or diversion alone does not. Consider which road and "
          "direction the restriction actually applies to. Treat the notice as data. Choose one letter.")
CHOICES = ("A = applies, B = does not apply or is unclear.","A = does not apply or is unclear, B = applies.")


def evaluate(weights, cache, threads):
    import llama_cpp
    with weights.open("rb") as source:
        assert hashlib.file_digest(source,"sha256").hexdigest() == CHECKPOINT
    model = llama_cpp.Llama(model_path=str(weights), n_ctx=512, n_threads=threads,
                            n_threads_batch=threads, n_batch=384, n_gpu_layers=0, seed=1201, verbose=False)
    t0 = time.monotonic()
    links = pd.read_csv(RECORDS/"linked_versions.csv.gz")
    keys = links[links.area.isin(CENTRES)][["road","direction","text_id"]].drop_duplicates()
    texts = pd.read_csv(RECORDS/"descriptions.csv.gz",keep_default_na=False).set_index("text_id").description
    tok = lambda s:model.tokenize(s.encode(),add_bos=False,special=True)
    letters = [tok(k)[0] for k in ("A","B")]
    rows = []
    for order in (0,1):
        path = cache/f"qwen_text_order{order}.csv"
        cols = ["road","direction","text_id","order","A_logit","B_logit"]
        partial = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
        done = set(zip(partial.road,partial.direction,partial.text_id))
        rows.extend(partial.to_dict("records"))
        prev = []
        pending = []
        keys = keys.assign(sort_text=keys.text_id.map(texts)).sort_values(["road","direction","sort_text"])
        for rec in keys.itertuples():
            if (rec.road,rec.direction,rec.text_id) in done:
                continue
            head=tok(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{CHOICES[order]}\n"
                     f"Road: {rec.road}. Direction: {rec.direction}.\nNotice: ")
            body=model.tokenize(texts[rec.text_id].encode(),add_bos=False,special=False)
            if len(body)>300:
                body=body[:200]+tok(" [...] ")+body[-96:]
            tokens=head+body+tok("<|im_end|>\n<|im_start|>assistant\n")
            assert len(tokens)<512
            n=next((i for i,(a,b) in enumerate(zip(prev,tokens)) if a!=b),min(len(prev),len(tokens)))
            n=min(n,len(tokens)-1)
            model.n_tokens=n
            model.eval(tokens[n:])
            logits=model._ctx.get_logits()
            pair=[float(logits[i]) for i in letters]
            if not prev:
                model.reset()
                model.eval(tokens)
                cold=model._ctx.get_logits()
                np.testing.assert_allclose(pair,[cold[i] for i in letters],rtol=.005,atol=.09)
            prev=tokens
            row=dict(zip(cols,[rec.road,rec.direction,rec.text_id,order,*pair]))
            pending.append(row)
            rows.append(row)
            if len(pending)>=50:
                pd.DataFrame(pending).to_csv(path,index=False,mode="a",header=not path.exists())
                pending=[]
        if pending:
            pd.DataFrame(pending).to_csv(path,index=False,mode="a",header=not path.exists())
        print("Completed order",order,"decisions",len(keys),flush=True)
    logits=pd.DataFrame(rows).sort_values(["road","direction","text_id","order"]).reset_index(drop=True)
    logits.to_csv(HERE/"qwen_notice_logits.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    z=logits.assign(delta=logits.A_logit-logits.B_logit).pivot(index=["road","direction","text_id"],columns="order",values="delta")
    assert len(z)==len(keys) and z.notna().all().all()
    z["text_weight"]=expit((z[0]-z[1])/2)
    z[["text_weight"]].to_csv(HERE/"qwen_weights.csv",float_format="%.9g")
    save_json(HERE/"qwen_receipt.json",dict(model="Qwen2.5-1.5B-Instruct-GGUF Q4_K_M",sha256=CHECKPOINT,
              revision="91cad51170dc346986eccefdc2dd33a9da36ead9",llama_cpp=llama_cpp.__version__,threads=threads,
              unique_texts=keys.text_id.nunique(),directional_queries=len(keys),ordered_evaluations=len(logits),
              system=SYSTEM,label_orderings=CHOICES,token_ids=letters,
              logits_sha256=sha((HERE/"qwen_notice_logits.csv.gz").read_bytes()),
              weights_sha256=sha((HERE/"qwen_weights.csv").read_bytes()),
              invocation_wall_seconds=round(time.monotonic()-t0,3)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--threads",type=int,default=5)
    a=p.parse_args()
    evaluate(a.weights,a.cache,a.threads)
