"""Evaluate Qwen-2.5 on every fixed traffic summary, without any target outcomes."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
CHECKPOINT="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
PRIOR=("below 2%","2 to under 8%","8 to under 18%","18% or more")
SPEED=("no recent reading","above 85% of free-flow speed","60 to 85% of free-flow speed","below 60% of free-flow speed")
TREND=("unavailable","falling","roughly stable","rising")
FLOW=("unavailable","light","typical","heavy")
SYSTEM=("You assess motorway slowdown risk. Choose the more likely class given only the supplied evidence. "
        "A new sustained slowdown means two consecutive 15-minute low speeds at two nearby detectors on the hidden "
        "road section, after clear traffic. Forecast onset 15 to 45 minutes from now. Remote sensors are on the same "
        "motorway in the same direction. The historical rate is for this section and time of week. Answer with one letter.")
OPTIONS=("A = new slowdown, B = no new slowdown.", "A = no new slowdown, B = new slowdown.")


def prompt(i,j,k,l,order):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{OPTIONS[order]}\n"
            f"Historical event probability: {PRIOR[i]}. Remote speed: {SPEED[j]}. Recent speed trend: {TREND[k]}. "
            f"Remote traffic volume: {FLOW[l]}.<|im_end|>\n<|im_start|>assistant\n")


def evaluate(weights,threads):
    import llama_cpp
    from llama_cpp import Llama
    with weights.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==CHECKPOINT
    model=Llama(model_path=str(weights),n_ctx=400,n_threads=threads,n_threads_batch=threads,n_batch=256,
                n_gpu_layers=0,seed=1201,verbose=False)
    a,b=[model.tokenize(ch.encode(),add_bos=False) for ch in "AB"]
    assert len(a)==len(b)==1 and a!=b
    states=[(i,0,0,0) for i in range(4)]+[(i,j,k,l) for i,j,k,l in itertools.product(range(4),range(1,4),range(4),range(4))]
    values={state:{} for state in states}
    prev=[]
    start=time.monotonic()
    for order in (0,1):
        for state in sorted(states):
            tokens=model.tokenize(prompt(*state,order).encode(),add_bos=False,special=True)
            n=next((i for i,(left,right) in enumerate(zip(prev,tokens)) if left!=right),min(len(prev),len(tokens)))
            n=min(n,len(tokens)-1)
            model.n_tokens=n
            model.eval(tokens[n:])
            logits=model._ctx.get_logits()
            pair=[float(logits[a[0]]),float(logits[b[0]])]
            values[state][f"A_logit_order{order}"],values[state][f"B_logit_order{order}"]=pair
            if state==(1,2,2,2):
                model.reset()
                model.eval(tokens)
                cold=model._ctx.get_logits()
                np.testing.assert_allclose(pair,[cold[a[0]],cold[b[0]]],rtol=.005,atol=.08)
            prev=tokens
        print("Completed answer ordering",order,flush=True)
    rows=[]
    for state,logits in sorted(values.items()):
        z=(logits["A_logit_order0"]-logits["B_logit_order0"]+logits["B_logit_order1"]-logits["A_logit_order1"])/2
        rows.append(dict(zip(["prior","speed","trend","flow"],state))|logits|{"log_odds":z})
    table=HERE/"qwen_state_scores.csv"
    pd.DataFrame(rows).to_csv(table,index=False)
    meta={"model":"Qwen/Qwen2.5-1.5B-Instruct-GGUF","revision":"91cad51170dc346986eccefdc2dd33a9da36ead9",
          "file":weights.name,"sha256":CHECKPOINT,"llama_cpp_python":llama_cpp.__version__,"threads":threads,
          "state_count":len(rows),"orderings":2,"letter_token_ids":[a[0],b[0]],"cpu_inference_wall_seconds":round(time.monotonic()-start,3),
          "states_sha256":hashlib.sha256(table.read_bytes()).hexdigest(),"example_prompt":prompt(1,2,2,2,0)}
    (HERE/"qwen_receipt.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("--threads",type=int,default=5)
    a=p.parse_args()
    evaluate(a.weights,a.threads)
