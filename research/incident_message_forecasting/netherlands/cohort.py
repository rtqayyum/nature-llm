"""Replay one or more daily evidence archives, deduplicating overlapping captures."""
import argparse,collections,csv,gzip,hashlib,json,tempfile,zipfile
from pathlib import Path
import score
from audit_sources import audit
from checks import verify
def merge(files,output):
 output.mkdir(exist_ok=True,parents=True);days=collections.defaultdict(list);catalog=[]
 for source in sorted(files):
  with zipfile.ZipFile(source) as z:
   manifest={line.split('  ',1)[1]:line.split('  ',1)[0] for line in z.read('SHA256SUMS.txt').decode().splitlines()}
   required=['receipts.jsonl','network.json.gz'];receipt=z.read(required[0]);network=z.read(required[1])
   for name,data in zip(required,[receipt,network]):
    if hashlib.sha256(data).hexdigest()!=manifest[name]:raise ValueError('Evidence manifest mismatch')
   rows=[json.loads(l) for l in receipt.splitlines() if l];date=min(r['received'] for r in rows if r.get('sha256') and r['feed']=='messages')[:10]
   if any(r.get('received','')[:10] not in ('',date) for r in rows):raise ValueError('Source spans UTC midnight; split before pooling')
   geometry=json.dumps(json.loads(gzip.decompress(network)),sort_keys=True,separators=(',',':')).encode()
   fingerprint=hashlib.sha256(geometry).hexdigest()
   days[date].append((source,rows,network,fingerprint,manifest))
 totals=[];decision_rows=[]
 for date,inputs in sorted(days.items()):
  dest=output/date;dest.mkdir(exist_ok=True)
  if len({i[3] for i in inputs})!=1:raise ValueError('Map changed inside overlapping captures on '+date)
  (dest/'network.json.gz').write_bytes(inputs[0][2]);receipts=[];seen=set();road_audits={}
  for source,rows,_,fp,m in inputs:
   with zipfile.ZipFile(source) as z:
    catalog.append([date,str(source),fp])
    if 'location_audit.csv' in m:
     raw=z.read('location_audit.csv')
     if hashlib.sha256(raw).hexdigest()!=m['location_audit.csv']:raise ValueError('Location audit checksum mismatch')
     for row in csv.DictReader(raw.decode().splitlines()):
      group=row['group']
      if group in road_audits and row['agreement']!=road_audits[group]['agreement']:raise ValueError('Conflicting road codes in overlapping captures')
      road_audits[group]=row
    for r in rows:
     if r['feed'] not in ('time','messages') or not r.get('sha256'):continue
     key=(r['feed'],r['sha256'],r['received'])
     if key in seen:continue
     seen.add(key);receipts.append(r)
     member='verified/'+r['feed']+'/'+r['sha256']+'.gz';p=dest/member
     if not p.exists():
      data=z.read(member)
      if hashlib.sha256(data).hexdigest()!=m[member]:raise ValueError('Extract digest mismatch')
      p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(data)
  (dest/'receipts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(receipts,key=lambda r:r['received'])))
  score.ROOT=dest;score.analyze();audit(dest);verify(dest);s=json.loads((dest/'summary.json').read_text());totals.append(dict(day=date,**s))
  groups={g for g,r in road_audits.items() if r['agreement']=='matches'}
  score.analyze(groups,dest/'road_checked')
  with (dest/'merged_road_codes.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['group','agreement']);w.writerows((g,r['agreement']) for g,r in sorted(road_audits.items()))
  for r in csv.DictReader((dest/'decisions.csv').open()):
   decision_rows.append(dict(day=date,road_code=road_audits.get(r['group'],{}).get('agreement','unverified'),**r))
 with (output/'days.csv').open('w',newline='') as f:
  cols=['day','new_eligible_situations','mature_distinct_situations','distinct_positive_situations','tmc_confirmed','observed_onsets','onsets_with_full_lookback','reachable_full','valid_section_minutes','possible_section_minutes']
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(totals)
 if decision_rows:
  with (output/'pooled_candidates.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=decision_rows[0].keys());w.writeheader();w.writerows(decision_rows)
 with (output/'inputs.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['day','archive','normalized_network_sha256']);w.writerows(catalog)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archives',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args();merge(args.archives,args.output)
