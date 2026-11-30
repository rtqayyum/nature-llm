"""Shared clocks, archive loading and geography for the external warning experiment."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
MONTHLY=HERE.parent/"motorway_month"
sys.path.insert(0,str(MONTHLY))

from acquire import sha
from panels import MONTHS, calendar, short

EXTERNAL="Slough area"
REGIONS=list(MONTHS)


def load_region(region,cache):
    external=region==EXTERNAL
    frame=pd.read_csv(HERE/"external_inventory.csv" if external else MONTHLY/"inventory.csv")
    sites=frame[frame.region==region].sort_values("id").reset_index(drop=True)
    clock=pd.date_range("2026-01-25","2026-03-01",freq="15min",inclusive="left") if external else calendar(region)
    with np.load(cache/f"road_panel_{short(region)}.npz") as a:
        assert np.array_equal(a["ids"],sites.id)
        speed,flow,quality=a["speed"],a["flow"],a["quality"]
    valid=quality & (speed>0) & (speed<=160) & (flow>0)
    return sites,clock,speed,valid


def sections_of(sites):
    return (sites.groupby(["section","road","way","band_km"],as_index=False)[["x","y"]].mean()
                 .sort_values("section").reset_index(drop=True))
