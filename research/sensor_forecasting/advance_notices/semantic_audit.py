"""Post-outcome blinded text diagnostic. The 32 readings were saved before prediction comparison."""
import hashlib

import numpy as np
import pandas as pd

from data import CENTRES, HERE, RECORDS

# Decisions in order of the fixed text-only hash. One internal AI-assisted reader.
READINGS = [
    (1,"Clockwise running lane, J29–30."), (0,"Only westbound work is named."), (1,"Northbound carriageway closure."),
    (1,"Anticlockwise running lane."), (1,"Clockwise lane restriction."), (0,"Work is anticlockwise."),
    (1,"Anticlockwise restriction. 'Lance closure' is read as a typo for lane closure."),
    (1,"Anticlockwise running lanes and slips are both listed."), (0,"The named section is eastbound."),
    (0,"The specified closure is clockwise."), (1,"Carriageway closed in both directions."),
    (1,"Anticlockwise running lane."), (1,"Clockwise carriageway closure."), (1,"Westbound lane closure."),
    (0,"Both types of closure apply anticlockwise."), (0,"The named lanes are clockwise."),
    (0,"The works are anticlockwise."), (0,"The signalled direction is anticlockwise."),
    (0,"Only a clockwise slip-road area is described."), (0,"The named link goes to the clockwise M25."),
    (0,"The work is westbound."), (0,"The work is anticlockwise."), (1,"Clockwise running lane."),
    (1,"Both directions are explicitly covered."), (0,"The text is about the M6, not the M62."),
    (1,"Southbound running lane."), (1,"Clockwise running lane."), (1,"Northbound running lane."),
    (0,"The work is anticlockwise."), (1,"Anticlockwise running lane."), (1,"The notice explicitly includes southbound."),
    (1,"Anticlockwise running lanes."),
]


def audit():
    link=pd.read_csv(RECORDS/"linked_versions.csv.gz")
    keys=["road","direction","text_id"]
    sample=link[link.area.isin(CENTRES)][keys].drop_duplicates().copy()
    sample["blind_key"]=sample.apply(lambda r:hashlib.sha256("|".join(["s3-text-audit-v1",r.road,r.direction,r.text_id]).encode()).hexdigest(),axis=1)
    sample=sample.sort_values("blind_key").head(32).merge(pd.read_csv(RECORDS/"descriptions.csv.gz"),on="text_id")
    sample["reading"]=[x[0] for x in READINGS]
    sample["basis"]=[x[1] for x in READINGS]
    assert len(sample)==len(READINGS)
    sample=sample.merge(link[keys+["rule"]].drop_duplicates(),on=keys,validate="one_to_one").merge(pd.read_csv(HERE/"qwen_weights.csv"),on=keys,validate="one_to_one")
    sample["qwen_applies"]=(sample.text_weight>=.5).astype(int)
    sample.to_csv(HERE/"semantic_readings.csv",index=False)
    rows=[]
    for name,col in [("Literal rules","rule"),("Qwen 1.5B","qwen_applies")]:
        y=sample.reading.to_numpy()
        pred=sample[col].to_numpy(dtype=int)
        counts=np.bincount(2*y+pred,minlength=4)
        rows.append(dict(method=name,true_negative=counts[0],false_positive=counts[1],false_negative=counts[2],
                         true_positive=counts[3],correct=counts[0]+counts[3],queries=len(sample)))
    result=pd.DataFrame(rows)
    result.to_csv(HERE/"semantic_accuracy.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    audit()
