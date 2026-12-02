"""Collect public NDW feeds with byte hashes and local receipt times."""
from pathlib import Path
from datetime import datetime,timezone
import concurrent.futures,urllib.request,gzip,json,hashlib,time,argparse
BASE=Path(__file__).resolve().parent
FEEDS={'messages':'actueel_beeld.xml.gz','time':'traveltime.xml.gz','config':'reistijden_configuratie_meetlocaties.xml.gz','config_v2':'measurement_current.xml.gz'}
def stamp():return datetime.now(timezone.utc).isoformat()
def download(k):
 name=FEEDS[k];url='https://opendata.ndw.nu/'+name;row={'feed':k,'url':url,'started':stamp()}
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Motorway Feasibility Study'}),timeout=25) as r:data=r.read(50000000);row['modified']=r.headers.get('Last-Modified')
  row['received']=stamp();row['sha256']=h=hashlib.sha256(data).hexdigest();row['bytes']=len(data)
  path=BASE/'raw'/k/(h+'.gz');path.parent.mkdir(exist_ok=True,parents=True)
  if not path.exists():path.write_bytes(data)
 except Exception as e:row['error']=str(e)
 return row
def run(minutes,interval):
 start=time.monotonic()
 for i in range(max(1,int(minutes*60/interval)+1)):
  time.sleep(max(0,start+i*interval-time.monotonic()))
  with concurrent.futures.ThreadPoolExecutor(3) as ex: rows=list(ex.map(download,['messages','time']+(['config','config_v2'] if i==0 else [])))
  with (BASE/'receipts.jsonl').open('a') as f:
   for row in rows:f.write(json.dumps(row)+'\n')
  print(i,[(r['feed'],r.get('bytes',r.get('error'))) for r in rows],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--minutes',type=int,default=60);p.add_argument('--interval',type=int,default=60);a=p.parse_args();run(a.minutes,a.interval)
