from network import ROOT
from datetime import datetime,timezone
import csv,json,gzip,math,collections
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(file):return list(csv.DictReader(open(ROOT/file)))
def make():
 d=json.loads((ROOT/'summary.json').read_text());tr=read('traces.csv');e=read('onsets.csv');w=read('warnings.csv')
 net=json.load(gzip.open(ROOT/'network.json.gz'))['sections']
 with gzip.open(ROOT/'section_minutes.csv.gz','rt') as f:speeds={(r['section'],r['minute_utc']):float(r['speed_kmh']) for r in csv.DictReader(f)}
 f,axs=plt.subplots(2,2,figsize=(11.6,7.3),layout='constrained');colors=['#167480','#cb793c','#686093','#559265'];roads=sorted(d['roads'])
 a=axs.flat[0];a.bar(roads,[d['roads'][r] for r in roads],color=colors);a.set_ylabel('Directed sections');a.set_title('Verified geographic coverage')
 a=axs.flat[1];xs=[sum(net[k]['road']==r for k,_ in speeds) for r in roads];total=d['possible_section_minutes']/len(net);a.bar(roads,[100*x/(total*d['roads'][r]) for r,x in zip(roads,xs)],color=colors);a.set_ylim(0,101);a.set_ylabel('Usable section-minutes (%)');a.set_title('Independent outcome coverage')
 chosen=None
 manifest=ROOT/'location_audit.csv'
 if manifest.exists():
  proven={x['group'] for x in read('location_audit.csv') if x['agreement']=='matches'};tr=[x for x in tr if x['group'] in proven]
 for x in tr:
  if x['rank']=='0' and all(x['speed_'+str(k)] for k in [-1,15,30,45]):chosen=x;break
 if not chosen:chosen=next((x for x in tr if x['rank']=='0'),None)
 a=axs.flat[2]
 if chosen:
  start=datetime.fromisoformat(chosen['issue']);k=chosen['section'];pairs=sorted(((datetime.fromisoformat(dt)-start).total_seconds()/60,v) for (s,dt),v in speeds.items() if s==k and -12<=(datetime.fromisoformat(dt)-start).total_seconds()/60<=48)
  if pairs:a.plot(*zip(*pairs),color=colors[0],lw=1.6,marker='.',ms=3)
  a.axvspan(15,45,color='#cee5dc',alpha=.65);a.axvline(0,color='#394451',ls=':');a.axhline(50,color=colors[1],ls='--');a.set_title('First complete direct trace' if all(chosen['speed_'+str(k)] for k in [-1,15,30,45]) else 'First available direct trace');a.set_xlabel('Minutes from bulletin receipt');a.set_ylabel('Section speed (km/h)')
 else:a.text(.5,.5,'No eligible trace',ha='center',transform=a.transAxes)
 a=axs.flat[3];groups=list(d['burden']);left=[0]*len(groups)
 for outcome,col in zip(['hit','false','unverified','pending'],['#167480','#b24946','#89939d','#c9d5d9']):
  vals=[d['burden'][p][outcome] for p in groups];a.barh(range(len(groups)),vals,left=left,color=col,label=outcome);left=[x+y for x,y in zip(left,vals)]
 a.set_yticks(range(len(groups)),['Official','Official + upstream']);a.set_title('Warning outcomes at extraction');a.legend(fontsize=8);a.set_xlabel('Warnings');f.savefig(ROOT/'Dutch_pilot.png',dpi=160);plt.close(f)
if __name__=='__main__':make()
