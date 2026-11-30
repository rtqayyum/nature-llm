"""Archive or restore the normalized quarter-hour observations and their source clocks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from acquire import HERE, sha
from panels import MONTHS, calendar, short

COLUMNS = ["ids","speed","flow","quality","present"]
QUALITY = ["region","id","source_rows","expected_quarters","absent","conflicts","quality_flag_excluded",
           "speed_blank","speed_negative","speed_over_160","zero_speed_positive_flow","zero_speed_without_positive_flow",
           "flow_blank","flow_negative","flow_zero"]


def pack(cache):
    dest=HERE/"observations"
    dest.mkdir(exist_ok=True)
    sites=pd.read_csv(HERE/"inventory.csv")
    manifest=[]
    for region in MONTHS:
        input=np.load(cache/f"road_panel_{short(region)}.npz")
        points=sites[sites.region==region].sort_values("id").reset_index(drop=True)
        assert np.array_equal(input["ids"],points.id)
        clock=calendar(region)
        for (road,way),group in points.groupby(["road","way"]):
            part=dest/f"{short(region)}_{road}_{way}.npz"
            np.savez_compressed(part,**{key:input[key][group.index] for key in COLUMNS})
            manifest.append({"region":region,"road":road,"way":way,"sites":len(group),"slots_per_site":len(clock),
                             "first_slot":str(clock[0]),"last_slot":str(clock[-1]),"file":part.name,
                             "sha256":sha(part.read_bytes())})
    (HERE/"observation_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


def restore(cache):
    cache.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((HERE/"observation_manifest.json").read_text())
    quality=pd.read_csv(HERE/"site_coverage.csv",usecols=QUALITY)
    inventory=pd.read_csv(HERE/"inventory.csv")
    for region in MONTHS:
        blocks=[]
        for entry in manifest:
            if entry["region"]==region:
                file=HERE/"observations"/entry["file"]
                if sha(file.read_bytes())!=entry["sha256"]:
                    raise ValueError(f"Changed observation file {file.name}")
                with np.load(file) as buf:
                    blocks.append({key:buf[key] for key in COLUMNS})
        merged={key:np.concatenate([b[key] for b in blocks]) for key in COLUMNS}
        order=np.argsort(merged["ids"])
        assert np.array_equal(merged["ids"][order],np.sort(inventory[inventory.region==region].id))
        np.savez_compressed(cache/f"road_panel_{short(region)}.npz",**{k:v[order] for k,v in merged.items()})
        quality[quality.region==region].sort_values("id")[QUALITY].to_csv(cache/f"quality_{short(region)}.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=["pack","restore"])
    cli.add_argument("cache",type=Path)
    args=cli.parse_args()
    (pack if args.mode=="pack" else restore)(args.cache)
