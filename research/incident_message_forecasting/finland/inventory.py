from acquire import *
import math
centres={'Helsinki':(24.94,60.17,1),'Turku':(22.27,60.45,1),'Tampere':(23.76,61.50,3)}
def km(a,b):
 return math.hypot((a[0]-b[0])*111.2*math.cos(math.radians((a[1]+b[1])/2)),(a[1]-b[1])*111.2)
def main():
 entries=json.loads(get('stations_index.gz',API+'/api/tms/v1/stations'))['features']
 rows=[]
 jobs=[]
 for city,(lon,lat,road) in centres.items():
  for feat in entries:
   if km((lon,lat),feat['geometry']['coordinates'])<=35 and re.match(fr'^vt{road}_',feat['properties']['name'],re.I):
    jobs.append((city,feat['id']))
 def one(job):
  city,id=job
  try:
   feature=json.loads(get(f'metadata/{id}.gz',API+f'/api/tms/v1/stations/{id}'))
   a=feature['properties'];adr=a['roadAddress'];coords=feature['geometry']['coordinates'][:2]
   return dict(city=city,id=a['tmsNumber'],api_id=id,name=a['name'],coord=coords,road=adr['roadNumber'],part=adr['roadSection'],metres=adr['distanceFromRoadSectionStart'],carriageway=adr.get('carriageway'),names=a.get('names'),municipality=a.get('municipality'),heading=a.get('bearing'),active=a['startTime'],free1=a.get('freeFlowSpeed1'),free2=a.get('freeFlowSpeed2'))
  except Exception as e: print(id,str(e)[:80]);return None
 with ThreadPoolExecutor(6) as ex: rows=[r for r in ex.map(one,jobs) if r]
 rows.sort(key=lambda r:(r['city'],r['part'],r['metres']))
 (ROOT/'inventory.json').write_text(json.dumps(rows,indent=2))
 for x in rows:print(x['city'],x['id'],x['name'],x['part'],x['metres'],x['names'],x['carriageway'])
if __name__=='__main__':main()
