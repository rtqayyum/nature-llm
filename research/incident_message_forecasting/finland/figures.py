"""Generate graphics exclusively from archived receipts and calculated tables."""
import json,gzip
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from acquire import ROOT
from evaluate import seconds
from features import Route
from collect_speed import PAIRS
C=['#176b76','#d18b42','#63548b','#b14640','#517b57']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left','figure.facecolor':'white','pdf.fonttype':42})
def make():
 output=ROOT/'figures';output.mkdir(exist_ok=True)
 figdata=[];sections=pd.read_csv(ROOT/'sections.csv');m=pd.read_csv(ROOT/'mapped.csv.gz');q=pd.read_csv(ROOT/'quality.csv');ev=pd.read_csv(ROOT/'events.csv');g=pd.read_csv(ROOT/'independence.csv');p=pd.read_csv(ROOT/'performance.csv');p=p[(p.city=='ALL')&(p.domain=='pooled')&(p.split=='test')];ref=pd.read_csv(ROOT/'reference.csv');tm=pd.read_csv(ROOT/'timing.csv')
 def begin(title,x='',y=''):
  f,a=plt.subplots(figsize=(8,4.5),layout='constrained');a.set_title(title,pad=12);a.set_xlabel(x);a.set_ylabel(y)
  return f,a
 def end(f,title,caption):
  ix=len(figdata)+1;name=f'{ix:02d}_{title}';f.savefig(output/(name+'.png'),dpi=150);figdata.append((name,caption));pdf.savefig(f);plt.close(f)
 with PdfPages(output/'Figures.pdf') as pdf:
  axes=json.load(open(ROOT/'axes.json'));inv={x['id']:x for x in json.load(open(ROOT/'inventory.json'))}
  f,axs=plt.subplots(1,3,figsize=(9.2,3.7),layout='constrained')
  for ax,(city,coords) in zip(axs,sorted(axes.items())):
   rt=Route(coords);arr=np.asarray(coords);ax.plot(arr[:,0],arr[:,1],color='#a5b5bc',lw=2);ax.set_title(city)
   for i,r in enumerate(sections[(sections.city==city)&(sections.direction==1)].itertuples()):
    pos=(rt.chain>=r.start)&(rt.chain<=r.end);ax.plot(arr[pos,0],arr[pos,1],lw=4,color=C[i]);ss=[inv[z]['coord'] for z in [r.station_a,r.station_b]];ax.scatter(*np.asarray(ss).T,s=28,facecolor='white',edgecolor=C[i],zorder=4,label=r.site.split()[-1])
   ax.set_aspect(1/np.cos(np.deg2rad(arr[:,1].mean())));ax.legend(fontsize=8);ax.set_xlabel('Longitude');ax.tick_params(labelsize=8)
  axs[0].set_ylabel('Latitude');end(f,'geography','Two physical sections per metropolitan area. Circles mark paired detectors. Basemap geometry © OpenStreetMap contributors.')
  weekly=[]
  for file in sorted((ROOT/'weeks').glob('*.gz')):
   vs=json.load(gzip.open(file))['features'];weekly.append((file.stem,len(vs)))
  f,a=begin('National incident archive by query week','Archive query week','Situation records returned');a.bar(range(1,len(weekly)+1),[n for _,n in weekly],color=C[0]);end(f,'national_archive','Counts are weekly query returns before cross-week deduplication.')
  f,a=begin('Usable detector intervals by study week','Study week','Paired bins with ≥5 vehicles each (%)')
  q['city']=q.section.str.split().str[0]
  for i,(city,b) in enumerate(q.groupby('city')):
   agg=b.groupby('week')[['bins','both_valid']].sum();a.plot(agg.index,100*agg.both_valid/agg.bins,'o-',ms=3,color=C[i],label=city)
  a.legend();a.set_ylim(0,103);end(f,'detector_coverage','One interval is five minutes for one directional section. Vehicle coverage varies by time and location.')
  f,a=begin('Reference speeds by station and carriageway','Detector and city','Night-time reference speed (km/h)')
  for d,mark in [(1,'o'),(2,'x')]:
   b=ref[ref.direction==d];a.scatter(np.arange(len(b)),b.reference_kmh,label=f'Direction {d}',marker=mark)
  a.set_xticks(range(len(b)),[f'{r.section.split()[1]}\n{r.station}' for r in b.itertuples()],fontsize=8);a.legend();end(f,'speed_reference','Pre-study 85th percentile of valid five-minute night-time medians, estimated separately by station and direction.')
  f,a=begin('Alerts with a mapped opportunity','Study week','Distinct incident IDs')
  m['week']=((m.start.map(seconds)/86400-7)//7).astype(int)+1
  for i,(city,b) in enumerate(m.groupby('city')):
   s=b.groupby('week').group.nunique().reindex(range(1,17),fill_value=0);a.plot(s.index,s,'o-',ms=4,color=C[i],label=city)
  a.legend();end(f,'incident_volume','A revised situation can occur in more than one week. Both carriageways share the original situation ID.')
  f,a=begin('Distances from upstream sections to bulletins','Nearest route distance to published footprint (km)','Version × section-direction pairs');a.hist(m[m.official==0].gap,bins=np.arange(0,16,1),color=C[0]);end(f,'upstream_distances','Distances follow the routed road axis. Direct overlaps are omitted.')
  f,a=begin('Usable lifetime of mapped bulletin versions','Minutes from public availability','Unique mapped versions');b=m.drop_duplicates(['group','version']);life=(pd.to_datetime(b.end,utc=True,format='mixed')-pd.to_datetime(b.start,utc=True,format='mixed')).dt.total_seconds()/60;a.hist(life,bins=np.arange(0,131,10),color=C[1]);end(f,'version_lifetimes','A revision, stated end or two-hour cap ends eligibility, whichever happens first.')
  f,a=begin('Corroborated slowdown onsets','Study week','Distinct directional onsets');ev['week']=((ev.t/86400-7)//7).astype(int)+1
  for i,city in enumerate(sorted(m.city.unique())):
   b=ev[ev.city==city].groupby('week').size().reindex(range(1,17),fill_value=0);a.plot(b.index,b,'o-',ms=3,label=city,color=C[i])
  a.axvline(12.5,color='#666',ls=':');a.legend();end(f,'weekly_onsets','Dotted line starts temporal testing. Each label requires two independent detectors.')
  f,a=begin('When local speed drops start in development','Local hour in Finland','Single-detector section onsets')
  de=pd.read_csv(ROOT/'development_diagnostic_events.csv.gz');de=de[de.rule=='any single detector'];a.hist((de.t%86400)/3600,bins=range(25),color=C[0]);end(f,'onset_clock','Exploratory diagnostic on the first twelve weeks. A sustained drop at either station qualifies. Test outcomes are excluded.')
  f,a=begin('Independent incidents that supply training signal','Metropolitan area','Distinct situations')
  order=['train','calibration','test'];cities=sorted(m.city.unique());ix=np.arange(len(cities))
  for i,sp in enumerate(order):
   b=g[g.split==sp].set_index('city').reindex(cities);a.bar(ix+(i-1)*.26,b.situations,width=.24,label=sp,color=C[i],alpha=.65);a.scatter(ix+(i-1)*.26,b.positive_situations,marker='D',color='black',s=20,zorder=4)
  a.set_xticks(ix,cities);a.legend();end(f,'independent_incidents','Bars are all candidate situations. Diamonds are situations associated with any eligible future onset.')
  f,a=begin('How corroboration changes the event count','Distinct development onsets','')
  diag=pd.read_csv(ROOT/'development_endpoint_audit.csv').groupby('rule')[['observed','reachable']].sum().reindex(['any single detector','paired within 30 min','paired within 15 min','paired within 5 min']);diag.plot.barh(ax=a,color=C[:2]);a.set_xlabel('Distinct onsets in the first twelve weeks');a.set_ylabel('');a.legend(['Observed','Reachable by a timely bulletin'])
  end(f,'event_corroboration','Only the five-minute paired rule was the primary outcome. Relaxed rules were examined after primary scoring on development weeks only.')
  f,a=begin('Warnings issued on the four test weeks','Number of warnings','')
  bp=p.copy();bp['label']=bp.model+bp.operating_point.map({'calibration workload':' • workload','burden limited':' • burden','fixed':'','as issued':''}).fillna('')
  bp=bp.set_index('label');bp[['hits','false','unknown']].plot.barh(stacked=True,ax=a,color=[C[0],C[3],'#aeb8be']);a.legend(fontsize=8);a.set_ylabel('');a.set_xlabel('Distinct hits / false warnings / unverified warnings');a.tick_params(axis='y',labelsize=8)
  end(f,'test_warning_burden','Workload thresholds approximate the official volume in calibration. Burden thresholds require positive hits, ≤4 false per hit and ≤10% unverified in calibration.')
  f,a=begin('Published footprint and possible upstream actions','Mapped bulletin–section pairs','Metropolitan area')
  counts=m.groupby(['city','official']).size().unstack(fill_value=0).rename(columns={0:'upstream',1:'direct footprint'});counts.plot.barh(ax=a,color=C[:2]);a.set_xlabel('Bulletin version × section-direction pairs');a.set_ylabel('');a.legend()
  end(f,'spatial_actions','Counts concern mapped public versions. One version may supply several candidate sections.')
  f,a=begin('Verification at possible warning times','Verified and unverified candidate actions','')
  cand=pd.read_csv(ROOT/'candidates.csv.gz');c=cand.groupby(['city','outcome']).size().unstack(fill_value=0).rename(columns={'H':'future onset','F':'no qualifying onset','U':'unverified'});c.plot.barh(stacked=True,ax=a,color=C[:len(c.columns)]);a.set_xlabel('Five-minute actions');a.set_ylabel('');a.legend(fontsize=8)
  end(f,'verification','Repeated prediction opportunities within a single bulletin are correlated and do not count as independent training examples.')
  f,a=begin('Detector alignment to the routed carriageway','Difference from route bearing (degrees)','')
  ck=pd.read_csv(ROOT/'station_checks.csv').sort_values('difference_deg');a.barh(ck.station.astype(str),ck.difference_deg,color=C[0]);a.set_xlim(0,45);a.set_ylabel('Detector ID')
  end(f,'station_bearings','All direction-1 bearings were compared against the local forward tangent; 45 degrees is the pre-scoring implementation check.')
  f,a=begin('What the fitted models did on the exploratory endpoint','Warnings on the four earlier validation weeks','')
  comp=pd.read_csv(ROOT/'development_model_comparison.csv').set_index('model');comp[['false','unknown']].plot.barh(stacked=True,ax=a,color=[C[3],'#aeb8be']);a.set_xlabel('Warnings');a.set_ylabel('');a.legend(['Verified false','Unverified']);end(f,'development_models','All methods caught zero of 22 local development onsets. All five statistical models were fitted on the preceding eight weeks.')
 pd.DataFrame(figdata,columns=['figure','caption']).to_csv(output/'captions.csv',index=False)
if __name__=='__main__':make()
