"""Fit message-only models if independent development and calibration support is sufficient.

Input comes from cohort.py. Published development dates are time split. Scores generated
here are calibration evidence only. No data from new geographic test corridors are used.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

def run(root):
 table=root/'pooled_candidates.csv';dest=root/'learning_gate.json'
 if not table.exists():dest.write_text(json.dumps({'decision':'insufficient','reason':'no candidate rows'},indent=2));return
 df=pd.read_csv(table,keep_default_na=False);df=df[df.outcome.isin(['hit','false']) & df.road_code.eq('matches')].copy()
 df['week_day']=pd.to_datetime(df.issue,utc=True).dt.weekday.astype(str);hr=pd.to_datetime(df.issue,utc=True).dt.hour+pd.to_datetime(df.issue,utc=True).dt.minute/60
 df['clock_sin']=np.sin(2*np.pi*hr/24);df['clock_cos']=np.cos(2*np.pi*hr/24)
 earliest=df.groupby('group').day.min();df=df[df.day==df.group.map(earliest)]
 tr=df[(df.day>='2026-12-02')&(df.day<='2026-12-09')];ca=df[(df.day>='2026-12-10')&(df.day<='2026-12-16')]
 support={'train':int(tr.loc[tr.outcome=='hit','group'].nunique()),'calibration':int(ca.loc[ca.outcome=='hit','group'].nunique())}
 # Source audit collapses possible repeated reports conservatively for the gate.
 for key,p in [('train',tr),('calibration',ca)]:
  positive=set(p.loc[p.outcome=='hit','group'])
  parent={}
  for day in sorted(set(p.day)):
   a=root/day/'source_audit.csv'
   if not a.exists():
    support[key+'_audited']=None;break
   for rec in pd.read_csv(a,keep_default_na=False).to_dict('records'):
    if rec['possible_repeat_of']:parent[rec['group']]=rec['possible_repeat_of']
  else:
   def anchor(g):
    visited=set()
    while g in parent and g not in visited:visited.add(g);g=parent[g]
    return g
   support[key+'_audited']=len({anchor(g) for g in positive})
 gate={'development_positive_situations':support,'required_training':30,'required_calibration':10}
 if (support.get('train_audited') or 0)<30 or (support.get('calibration_audited') or 0)<10:
  gate['decision']='insufficient development support';dest.write_text(json.dumps(gate,indent=2));return
 cats=['kind','subtype','origin','tmc','road','side','week_day'];nums=['rank','distance_m','bearing_difference_deg','length_m','clock_sin','clock_cos']
 features=cats+nums;assert set(features).isdisjoint({'outcome','onset','section_speed','source_hash','group'})
 classifiers={'logistic':LogisticRegression(max_iter=500,class_weight='balanced',random_state=19),'boosting':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=8,min_samples_leaf=15,random_state=19),'neural':MLPClassifier(hidden_layer_sizes=(24,12),alpha=.01,max_iter=400,random_state=19)}
 for name,clf in classifiers.items():
  prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats),('num',StandardScaler(),nums)])
  model=make_pipeline(prep,clf);model.fit(tr[features],tr.outcome=='hit')
  ca=ca.copy();ca[name]=model.predict_proba(ca[features])[:,1]
 ca[['group','issue','section','rank','outcome',*classifiers]].to_csv(root/'calibration_scores.csv',index=False)
 gate['decision']='development models fitted; freeze a policy and a fresh-road test before inference claims';dest.write_text(json.dumps(gate,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('cohort',type=Path);run(p.parse_args().cohort)
