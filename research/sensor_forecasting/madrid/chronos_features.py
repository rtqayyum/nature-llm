"""Produce two-step frozen Chronos donor quantiles using only the preceding 32 readings."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

from design import geometry, greedy, issue_slots
from prepare import HERE


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    ref = json.loads((HERE / "chronos_identity.json").read_text())
    checkpoint = args.cache / "chronos-bolt-tiny"
    for name, expected in ref["sha256"].items():
        assert hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() == expected
    pipe = BaseChronosPipeline.from_pretrained(str(checkpoint), device_map="cpu", torch_dtype=torch.float32)
    pipe.model.eval()
    panel = np.load(args.cache / "panel.npz")
    sites = pd.read_csv(HERE / "inventory.csv")
    assert np.array_equal(panel["ids"], sites.id)
    load = panel["load"]
    targets, donors = sites[sites.split != "donor"], sites[sites.split == "donor"]
    dist, _ = geometry(targets, donors)
    base = greedy(np.exp(-dist/900), int(np.ceil(len(donors)*.1)))
    idx = donors.index.to_numpy()[base[np.argmin(dist[:,base], axis=1)]]
    forecasts = np.full((*load.shape, 3), np.nan, np.float32)
    n, started = 0, time.monotonic()
    for split in ("fit", "cal", "test"):
        slots = issue_slots(split)
        use = np.unique(idx[targets.split.to_numpy() == split])
        donors_needed = np.repeat(use, len(slots))
        times = np.tile(slots, len(use))
        for start in range(0, len(times), 512):
            d, t = donors_needed[start:start+512], times[start:start+512]
            ix = t[:,None] + np.arange(-32, 0)
            context = load[d[:,None], np.maximum(ix, 0)].copy()
            context[ix<0] = np.nan
            valid = np.isfinite(context).any(axis=1)
            if not valid.any():
                continue
            with torch.inference_mode():
                q = pipe.predict(torch.from_numpy(context[valid]), prediction_length=2)
            assert q.shape[1:] == (9, 2)
            forecasts[d[valid], t[valid]] = q.numpy()[:, [0,4,8], 1]
            n += int(valid.sum())
        print(f"{split} complete, {n} cumulative donor windows", flush=True)
    np.save(args.cache / "chronos.npy", forecasts)
    info = {"parameters": pipe.model.num_parameters(), "quantiles": [0.1, 0.5, 0.9],
            "context_quarters": 32, "donor_windows_with_history": n,
            "cpu_threads": args.threads, "local_cpu_seconds_for_forecast_loop": round(time.monotonic()-started, 3)}
    (HERE / "chronos_run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
