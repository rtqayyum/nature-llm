from acquire import *
from inventory import km
from urllib.parse import quote
PAIRS={'Helsinki':(167,175),'Tampere':(460,463),'Turku':(238,237)}
CHAINS={'Helsinki':[117,144,167,175,139,191,192], 'Tampere':[401,471,449,460,463,462,450], 'Turku':[244,243,242,227,240,239,238,237]}
if __name__=='__main__':
 inv={x['id']:x for x in json.load(open(ROOT/'inventory.json'))}
 def one(item):
  city,ids=item
  coords=';'.join(','.join(str(v) for v in inv[i]['coord']) for i in ids)
  url=f'https://router.project-osrm.org/route/v1/driving/{coords}?overview=full&geometries=geojson&steps=true&continue_straight=true'
  try:
   r=json.loads(get(f'geom/{city}.gz',url));print(city,r['code'],r['routes'][0]['distance'],[(a,b) for a,b in sorted(set((s['name'],s.get('ref','')) for l in r['routes'][0]['legs'] for s in l['steps']))][:25],flush=True)
  except Exception as e:print(city,e,flush=True)
 for a in CHAINS.items():one(a)
