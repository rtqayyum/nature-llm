"""Check the motorway number in the official ALERT-C/VILD table against the geometry match."""
import csv,gzip,json,struct,zipfile,hashlib,urllib.request
from collections import defaultdict
from network import ROOT,records
from extract import tag
def lookup():
 path=ROOT/'vild614.zip'
 if not path.exists():
  url='https://opendata.ndw.nu/VILD6.14.A.zip'
  with urllib.request.urlopen(url,timeout=30) as r:body=r.read(80000000)
  path.write_bytes(body)
 if hashlib.sha256(path.read_bytes()).hexdigest()!='41e0bb9c71dc85f3e855df8976ade33a0d9619578990762240af242f78fb7f43':raise ValueError('VILD reference changed')
 with zipfile.ZipFile(path) as z:data=z.read('VILD6.14.A.dbf')
 n=struct.unpack_from('<I',data,4)[0];hs,size=struct.unpack_from('<HH',data,8)
 fields=[(data[i:i+11].split(b'\0')[0].decode(),data[i+16]) for i in range(32,hs-1,32)];lut={}
 for i in range(n):
  at=hs+i*size
  if data[at:at+1]==b'*':continue
  at+=1;row={}
  for key,length in fields:
   if key in ('LOC_NR','ROADNUMBER','FIRST_NAME','SECND_NAME'):row[key]=data[at:at+length].decode('latin1').strip()
   at+=length
  lut[row['LOC_NR']]=row
 return lut
def make():
 lut=lookup();by_hash=defaultdict(dict);out=[]
 for r in csv.DictReader((ROOT/'incident_versions.csv').open()):
  if r['reason']=='eligible':by_hash[r['source_hash']][(r['record'],r['version'])]=r
 for h,targets in by_hash.items():
  path=ROOT/'raw/messages'/(h+'.gz')
  for n in records(path,'situationRecord'):
   key=(n.get('id'),n.get('version'));target=targets.get(key)
   if not target:continue
   point=n.find('.//{*}alertCPoint');v=tag(point,'alertCLocationTableNumber') if point is not None else None
   code=tag(point,'specificLocation') if point is not None else None;row=lut.get(code,{}) if v=='6.14' and tag(point,'alertCLocationTableVersion')=='A' else {}
   road=row.get('ROADNUMBER','').upper().replace(' ','');geom=target['section'].split('-')[0]
   out.append(dict(group=target['group'],location_code=code,road_in_bulletin=road,road_from_geometry=geom,agreement='matches' if road==geom else 'different' if road else 'unverified',junction=row.get('FIRST_NAME',''),alert_direction=(tag(point,'alertCDirectionCoded') if point is not None else ''),source_hash=h))
 with (ROOT/'location_audit.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['group','location_code','road_in_bulletin','road_from_geometry','agreement','junction','alert_direction','source_hash']);w.writeheader();w.writerows(out)
def sensitivity():
 import score
 allowed={r['group'] for r in csv.DictReader((ROOT/'location_audit.csv').open()) if r['agreement']=='matches'}
 score.analyze(allowed,ROOT/'road_checked')
if __name__=='__main__':make();sensitivity()
