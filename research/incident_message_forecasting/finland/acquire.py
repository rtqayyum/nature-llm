from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import urllib.request as u,json,gzip,hashlib,time,re
from urllib.parse import urlencode
ROOT=Path(__file__).resolve().parent
API='https://tie.digitraffic.fi'
def get(path,url,accept='application/json'):
 path=ROOT/path
 if path.exists():return gzip.decompress(path.read_bytes())
 for attempt in range(2):
  try:
   req=u.Request(url,headers={'Accept':accept,'Accept-Encoding':'gzip','Digitraffic-User':'TrafficStudy/1.0'})
   with u.urlopen(req,timeout=18) as r: data=r.read(100_000_001)
   if len(data)>100_000_000:raise ValueError('too large')
   if data[:2]==b'\x1f\x8b':data=gzip.decompress(data)
   if accept=='application/json':json.loads(data)
   path.parent.mkdir(parents=True,exist_ok=True)
   temp=path.with_suffix('.tmp');temp.write_bytes(gzip.compress(data,compresslevel=2,mtime=0));temp.replace(path)
   return data
  except Exception as e:err=e
 raise RuntimeError(str(err))
def weekly(day):
 end=day+timedelta(days=7)
 url=API+'/api/traffic-message/v2/traffic-announcements?'+urlencode({'from':day.isoformat()+'T00:00:00Z','to':end.isoformat()+'T00:00:00Z'})
 try:
  data=json.loads(get('weeks/'+day.isoformat()+'.gz',url))
  props=[s['properties'] for s in data['features']]
  print(day,len(props),min((x['releaseTime'][:10] for x in props),default='-'),max((x['releaseTime'][:10] for x in props),default='-'),flush=True)
 except Exception as e:print(day,e,flush=True)
if __name__=='__main__':
 days=[date(2026,6,1)+timedelta(days=7*i) for i in range(16)]
 with ThreadPoolExecutor(5) as ex:list(ex.map(weekly,days))
