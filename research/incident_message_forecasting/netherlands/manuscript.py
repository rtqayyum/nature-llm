"""Render the Dutch development report and ten measured pilot panels."""
from pathlib import Path
import csv,gzip,json,collections,datetime,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.platypus import Paragraph,Table,TableStyle,Spacer,PageBreak,Image,SimpleDocTemplate
from network import ROOT
def read(p):return list(csv.DictReader(open(p)))
def create():
 s=json.loads((ROOT/'summary.json').read_text());g=json.loads((ROOT/'road_checked/summary.json').read_text());net=json.load(gzip.open(ROOT/'network.json.gz'))['sections'];loc=read(ROOT/'location_audit.csv');road_s={r['group']:r for r in loc if r['agreement']=='matches'}
 tr=read(ROOT/'road_checked/traces.csv');road_names=['A1','A2','A4','A12'];a=read(ROOT/'incident_versions.csv')
 with gzip.open(ROOT/'section_minutes.csv.gz','rt') as f:mins=list(csv.DictReader(f))
 cols=['#146f78','#c67a38','#686390','#61906d'];fig,axes=plt.subplots(3,2,figsize=(10.8,10.2),layout='constrained')
 i=axes.flat[0];ar=collections.Counter(x['reason'] for x in a);keys=sorted(ar,key=ar.get);i.barh(keys,[ar[k] for k in keys],color=cols[0]);i.set_title('Incident versions by decision');i.set_xlabel('Distinct record versions')
 i=axes.flat[1];ls=collections.Counter(r['agreement'] for r in loc);keys=['matches','different','unverified'];i.bar(keys,[ls[k] for k in keys],color=[cols[0],cols[1],'#a2abb0']);i.set_title('Independent bulletin road check');i.set_ylabel('New mapped situations')
 i=axes.flat[2];arr={r:[] for r in road_names}
 for row in mins:arr[net[row['section']]['road']].append(float(row['speed_kmh']))
 v=[arr[r] for r in road_names];i.boxplot(v,tick_labels=road_names,showfliers=False);i.axhline(50,ls='--',lw=1,color=cols[1]);i.set_title('Observed speeds by motorway');i.set_ylabel('Section speed (km/h)')
 i=axes.flat[3];clock=collections.Counter(r['minute_utc'] for r in mins);x=sorted(clock)
 i.plot(range(len(x)),[clock[k] for k in x],color=cols[0]);i.axhline(len(net),ls=':',color='#65727b');i.set_ylim(0,len(net)*1.06);i.set_title('Sections with a verified minute');i.set_xlabel('Observed minute index');i.set_ylabel('Directed sections')
 i=axes.flat[4];on=read(ROOT/'onsets.csv');all_e=collections.Counter(r['road'] for r in on);full=collections.Counter(r['road'] for r in on if r['full_lookback']=='True');early=collections.Counter(r['road'] for r in on if r['full_lookback']=='True' and r['reachable']=='True');ix=np.arange(len(road_names))
 for offset,lbl,ct,c in [(-.24,'Observed',all_e,cols[2]),(0,'Full history',full,cols[1]),(.24,'Reachable',early,cols[0])]:i.bar(ix+offset,[ct[k] for k in road_names],width=.23,label=lbl,color=c)
 i.set_xticks(ix,road_names);i.set_title('New slowdowns and bulletin reach');i.set_ylabel('Distinct onsets');i.legend(fontsize=8)
 i=axes.flat[5];m=g['matched_workload'];b=np.zeros(2)
 for o,c in zip(['hit','false','unverified','pending'],[cols[0],'#ab4b47','#919ba2','#d5dce0']):
  vals=np.array([m[k][o] for k in ['official','upstream']]);i.barh([0,1],vals,left=b,color=c,label=o);b+=vals
 i.set_yticks([0,1],['Direct','Upstream']);i.set_title('One warning per eligible bulletin');i.set_xlabel('Warnings, verified roads');i.legend(fontsize=8)
 fig.savefig(ROOT/'Dutch_diagnostics.png',dpi=150);plt.close(fig)
 C=HexColor('#1b555d');styles=getSampleStyleSheet()
 normal=ParagraphStyle('BodyA',parent=styles['BodyText'],fontName='Helvetica',fontSize=10,leading=15,spaceAfter=8)
 h=ParagraphStyle('HeadA',parent=styles['Heading2'],textColor=C,spaceAfter=8,spaceBefore=8)
 title=ParagraphStyle('TitleA',parent=styles['Title'],textColor=HexColor('#173842'),alignment=0,fontSize=23,leading=26,spaceAfter=10)
 story=[]
 def p(txt):story.append(Paragraph(txt,normal))
 def head(txt):story.append(Paragraph(txt,h))
 def table(labels,data):
  tab=Table([labels]+data,hAlign='LEFT');tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),C),('TEXTCOLOR',(0,0),(-1,0),'white'),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),('ROWBACKGROUNDS',(0,1),(-1,-1),[HexColor('#eef3f3'),HexColor('#ffffff')]),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.extend([tab,Spacer(1,8)])
 if s['first_message_receipt'][:10] == '2026-12-16':
  story.append(Paragraph("Can incident messages support early motorway warnings?",title))
  p("Dutch motorway development study | Final review, 17 December 2026")
  head("Decision")
  p("Keep submission on hold and reserve new roads and dates. All three models cleared the data requirement for fitting. At equal workload, every policy exceeded both limits. Gradient boosting caught one more slowdown than the named section on calibration, at a cost of 116 false warnings for four hits. The only qualifying score cutoff had one closed warning, which the named control also got right.")
  head("What the feeds could support")
  p("Nine afternoons on A1, A2, A4 and A12 yielded 1,391 distinct eligible situations. Only two carried a traffic-control-centre confirmation, too few to assess that subgroup. Independent loop speeds supplied 219,528 valid section-minutes and 152 new slowdowns. Sixteen lacked a complete 45-minute bulletin history. Of the remaining 136, 56 (41.2%) had an eligible bulletin 15–45 minutes earlier on the named or either of two upstream sections. This measures warning opportunity at first receipt.")
  p("All nine archived summaries reproduced. Each hosted date entered once. We excluded the overlapping local pilot, unverified HPC windows, 10 December without a hosted session, the cancelled 11 December capture and time between windows. Pending warnings lacked follow-up to minute 47. Closed warnings with incomplete verification count against the unverified limit.")
  head("Original comparisons across nine dates")
  table(["Policy","Issued","Hits","False","Unverified","Pending","Lead (min)"], [
   ["Named","930","21","475","113","321","27.6"],
   ["Named plus upstream","1,432","33","738","183","478","28.9"],
   ["Named, paired","745","14","377","88","266","27.4"],
   ["Upstream, paired","745","19","360","100","266","32.6"],
  ])
  p("Adding the upstream location produced 12 more hits and 263 more false warnings across 502 extra warnings. The primary policies shared 19 directed onsets. Lead times matched for 18, with one 10-minute gain for the extension. Lead is the median time from receipt to onset among hits.")
  p("Each original paired arm closed 479 warnings. Named and upstream had 26.9 and 18.9 false warnings per hit and 18.4% and 20.9% unverified, respectively. Upstream hit yield increased by 1.04 percentage points (exploratory 95% date jackknife interval −1.09 to +3.18). Only two onsets were common. Upstream warned 10.0 minutes earlier on A4 on 8 December and 7.0 minutes later on A12 on 9 December.")
  story.append(PageBreak())
  story.append(Paragraph("Model comparison on calibration dates",title))
  head("Audited support and candidate scores")
  p("The 2–9 December fitting period yielded 38 road-verified positive situation IDs, reduced to 34 after linking possible repeats. The 10–16 December calibration period yielded 18 IDs and 17 after the same audit. Both passed the required 30 and 10. The 16 December session added eight audited positives, 158 eligible situations, zero confirmations and six reachable slowdowns among 16 with full histories out of 19 observed.")
  p("We fitted preprocessing and models on 972 verified candidate rows from the fitting period. The 2 December archive lacked road codes. Across 14–16 December we scored all 1,146 candidates from 441 road-verified situations, including 427 pending and 119 unverified. Only the 600 verified rows (19 positive) entered ranking metrics. Several rows can describe the same situation or onset.")
  table(["Model","ROC AUC","Average precision","Upstream choices"], [
   ["Logistic regression","0.795","0.179","0/210"],
   ["Gradient boosting","0.796","0.159","91/210"],
   ["Neural network","0.817","0.118","64/210"],
  ])
  p("The neural network reached its specified 400-iteration limit without convergence. We retained that run. Ranking includes the second upstream candidate. The routing comparison below uses only the named and first upstream sections.")
  head("Exploratory routing at equal workload")
  p("We specified routing and cutoffs on 15 December after viewing eight windows. In receipt order we reserved both locations for 60 minutes, choosing the higher score with ties going to the named section. Masking outcomes reproduced the selected actions. Each policy issued 210 warnings on the same issues, with 136 closed and 74 pending. The limits were four verified false warnings per hit and 10% unverified among closed warnings.")
  table(["Policy","Hits","False","Unverified","False/hit","Unverified %","Lead (min)"], [
   ["Named","3","114","19","38","14.0","28.9"],
   ["Upstream","2","112","22","56","16.2","41.1"],
   ["Logistic regression","3","114","19","38","14.0","28.9"],
   ["Gradient boosting","4","116","16","29","11.8","33.1"],
   ["Neural network","2","114","20","57","14.7","26.0"],
  ])
  p("Relative to named, boosting gained 0.74 percentage points in hits per closed warning (exploratory 95% date jackknife interval −5.30 to +6.77). The neural difference was −0.74 points (−3.90 to +2.43). Three dates give fragile intervals. Logistic regression always chose named. Leads matched exactly on the three, two and two onsets shared with named by logistic regression, boosting and the neural network, respectively.")
  story.append(PageBreak())
  story.append(Paragraph("Cutoffs and independent validation",title))
  head("One completed warning determined the cutoff")
  p("We swept distinct maximum scores on the shared calibration schedule, retaining ties. Eligible cutoffs required a hit and both burden limits. We maximized hits, then minimized false and unverified warnings, then preferred the higher cutoff. Gradient boosting and the neural network had no qualifying cutoff.")
  p("The logistic score threshold of 0.9402977720837333 retained three of 210 issues. The two highest scores were pending. The sole closed warning on A4 on 16 December preceded the 14:22 UTC onset by 15.94 minutes. Logistic and named each recorded one hit, zero false and zero unverified. Upstream recorded one false and no hits on the same closed issue. Each control had the same two pending cases. A single calibration-selected outcome cannot establish either a stable burden rate or incremental benefit.")
  head("How much independent exposure would be needed?")
  p("For a boundary sensitivity, we required full bulletin history and at least 32 minutes after onset so a warning issued 15 minutes before onset could mature. The original named and upstream arms caught 11 and 14 of 93 slowdowns. One was shared and 23 were discordant. The upstream difference was +3.23 percentage points (exploratory 95% interval −8.09 to +14.54). Intervals delete one date at a time and use a t multiplier with one fewer degree of freedom than dates.")
  p("For a 95% interval with a five-percentage-point half-width, the paired variance estimate 23/93 minus (3/93) squared gives 379 independent onsets. The 93 events came from 12 partially observed corridor-weeks. At that intensity the planning estimate is 49 comparable corridor-weeks under independence, or 74 and 98 with variance multipliers of 1.5 and 2. These scenarios use the original controls. Recalculate discordance, event yield, clustering and burden precision for any selected model before setting the test size.")
  head("Conditions for a future test")
  p("No model or cutoff is ready to lock. First demonstrate a reproducible operating point across development dates with enough closed warnings to estimate both limits. Before accessing untouched roads and later dates, freeze the fitted pipeline, features, model weights, cutoff, tie handling, comparator, warning budget, cooldown and missing-data rules.")
  p("Prespecify paired event capture at matched workload, minimum exposure, an effect target and a stopping rule. Use paired corridor-week blocks with dependence across repeated roads and shared weeks accounted for. Lock a 95% interval procedure, upper confidence bounds for both burden limits and shared-onset lead comparisons. Evaluate once on reserved data. The remaining pages document the final session and earlier dated results.")
  story.append(PageBreak())
 if s['first_message_receipt'][:10] == '2026-12-15':
  story.append(Paragraph('Can incident reports warn of motorway slowdowns?', title))
  p('Dutch development study  |  Eight observed afternoons through 15 December 2026')
  p('The 2–9 December fitting period supplied 34 independent positive situations against the minimum of 30. The two usable calibration dates, 14 and 15 December, supplied ten positive situation IDs. One possible repeat reduced the independent count to nine. Fitting requires one more independent calibration positive by 16 December. Submission remains on hold.')
  head('Coverage and advance notice')
  p('The eight hosted windows on A1, A2, A4 and A12 contained 1,233 distinct eligible situations. Two carried a traffic-control-centre confirmation, too few for a confirmed subgroup analysis. Across 193,542 valid section-minutes, speed measurements identified 133 new slowdowns. After excluding 13 with incomplete bulletin histories, 50 of 120 (41.7%) had a potentially usable report 15–45 minutes before onset. This measures opportunity to warn across the named and two upstream sections.')
  p('On 15 December, 162 new eligible situations included both confirmed reports. Of 17 observed slowdowns, 14 had complete histories and seven were reachable. Requiring the bulletin road code to agree with the map retained 155 situations and five reachable slowdowns. The new window contributed five independent calibration positives after checking for repeated reports.')
  head('Warning performance across eight windows')
  table(['Policy', 'Issued', 'Hits', 'False', 'Unverified', 'Pending'], [['Named section', 818, 18, 418, 103, 279], ['Named plus upstream', 1261, 29, 646, 169, 417], ['Named, paired', 649, 12, 331, 79, 227], ['Upstream, paired', 649, 18, 310, 94, 227]])
  p('Adding a second warning yielded 11 more hits and 228 more verified false warnings across 443 extra warnings. In the separate equal-workload comparison, each policy issued 649 warnings. Of these, 422 closed and 227 were still pending when collection ended. The named section produced 27.6 verified false warnings per hit and 79/422 (18.7%) unverified. Upstream produced 17.2 false per hit and 94/422 (22.3%) unverified. Both exceeded the limits of four false per hit and 10% unverified.')
  p('The overlapping local pilot, unverified HPC windows, 10 December without a hosted run, the failed 11 December capture and time between windows contribute no observations. All eight archived daily summaries reproduced from receipts and speed extracts.')
  story.append(PageBreak())
  story.append(Paragraph('Uncertainty and independent validation', title))
  head('How often and how early did the policies warn?')
  p('Verified hits per closed warning were 12/422 (2.84%) and 18/422 (4.27%). The upstream difference was +1.42 percentage points. An exploratory 95% interval from deleting one capture date at a time spans −0.92 to +3.76 points. This describes eight dates on four recurring roads. The interval includes zero and each arm has substantial missing verification.')
  p('Median first-receipt-to-onset delays were 27.4 minutes for the 12 named-section hits and 32.1 minutes for the 18 upstream hits. Only two directed section-onsets were common to both policies. Upstream warned 10.0 minutes earlier on A4 on 8 December and 7.0 minutes later on A12 on 9 December. The different sets of hits preclude inferring a consistent timing gain from the two medians.')
  head('Effect of the end of each capture window')
  p('For a separate sensitivity analysis, require full bulletin history and at least 32 minutes of follow-up after onset so even a warning 15 minutes before onset could mature. Among 81 such slowdowns the named policy caught nine and upstream caught 13. One was common and 20 were caught by exactly one policy. The difference was +4.94 percentage points (exploratory date jackknife 95% interval −7.68 to +17.56).')
  head('Planning the size of a future test')
  p('For planning only, suppose a future paired comparison targets a 95% interval with a half-width of five percentage points. Using the observed paired variance of 20/81 minus (4/81) squared gives approximately 376 independent onsets. The 81 eligible onsets came from 12 partially sampled motorway-weeks. At that sampling intensity, the estimate is 56 comparable motorway-weeks under independence, or 84 and 112 assuming variance multipliers of 1.5 and 2. Recalculate using the selected policy and observed clustering before opening new geography.')
  head('Decision before opening new roads')
  p('After the independent-positive requirements are met, fit logistic regression, gradient boosting and a neural network on fitting dates only. Score all eligible road-verified calibration candidates, including cases with incomplete outcomes. Compare warning counts, hits and burden on identical issues. The additional routing and threshold analyses were designed after observing these development windows. Performance at a calibration-selected threshold remains exploratory.')
  p('Before independent testing, lock the model, preprocessing, threshold, comparator, workload, cooldown, uncertainty method and exposure target. Evaluate once on untouched corridors and later dates. Report paired event-level differences and both burden limits. Keep new roads reserved while feasibility is unresolved.')
  p('The following pages give the 15 December session and earlier dated development summaries.')
  story.append(PageBreak())
 story.append(Paragraph('Can a public incident bulletin warn of a motorway slowdown?',title));p(f"Netherlands prospective development pilot | {s['first_message_receipt'][:10]} | UTC")
 pct=100*s['valid_section_minutes']/s['possible_section_minutes']
 p(f"Four motorways supplied {len(net)} directional, 4–6 km sections and {s['links']:,} loop-derived travel-time links. We recorded {s['distinct_message_publications']} distinct bulletin publications. Of {s['possible_section_minutes']:,} possible section-minutes, {s['valid_section_minutes']:,} had usable speeds ({pct:.1f}%). Speed observations were reserved for checking forecasts.")
 p(f"Geometry assigned {s['new_eligible_situations']} new situations. Official VILD road codes agreed for {len(road_s)}. The remaining records were excluded from the road-verified sensitivity. The number explicitly marked as known to the traffic control centre among road-verified situations was {g['tmc_confirmed']}. The feed's government publisher and the source of each observation are separate attributes.")
 head('What the warning policies delivered')
 comp=[]
 for name,k in [('Official footprint','official footprint'),('Official plus upstream','official plus first upstream')]:
  r=g['burden'][k];comp.append([name,r['hit'],r['false'],r['unverified'],r['pending']])
 table(['Road-verified policy','Hits','False','Unverified','Pending'],comp)
 p(f"The independent speed series contained {s['observed_onsets']} new slowdowns. Of these, {s['onsets_with_full_lookback']} had complete 45-minute bulletin histories and {g['reachable_full']} were geographically and temporally reachable from a road-verified first receipt. The time window ends at {s['last_outcome_minute'][11:16]} UTC. Pending warnings have yet to reach the end of their verification horizon within this archive.")
 if g['onsets_with_full_lookback']==0:p('The denominator for reach with a complete bulletin history is zero. A percentage improvement in recall cannot be estimated.')
 p(f"The road-verified data supplied {g['distinct_positive_situations']} distinct situation IDs with a mature positive candidate. The research design requires at least 30 independent positive situations in fitting and 10 in later calibration before comparative modelling. The pilot alone supplies no evidence for a claim of superiority or a target-journal submission.")
 head('Scope of the comparison');p('The direct policy warns only the matched section. The extension adds its first contiguous upstream section when available. A separate common-workload comparison assigns one warning in each arm to the same eligible bulletins and applies an hour-long cooldown. A false warning concerns a future speed drop and does not disprove the incident.')
 story.append(PageBreak());head('An inspectable incident and its outcomes')
 chosen=next((x for x in tr if x['rank']=='0' and all(x['speed_'+str(k)] for k in [-1,15,30,45])),next((x for x in tr if x['rank']=='0'),None))
 if chosen:
  x=chosen;info=road_s[x['group']];p(f"First complete road-verified direct trace if available. Situation {x['group']} version {x['version']} was received at {x['issue'][11:19]} UTC. The bulletin's reference names {info['road_in_bulletin']} at {info['junction']}. The travel-time section is {x['section']} ({float(x['length_m'])/1000:.2f} km).")
  rows=[]
  for r in [y for y in tr if y['group']==x['group']]:
   rows.append([['Direct','First upstream','Second upstream'][int(r['rank'])]]+[f"{float(r['speed_'+str(k)]):.1f}" if r['speed_'+str(k)] else 'Unavailable' for k in [-5,0,15,30,45]])
  table(['Section','−5 min','At issue','+15 min','+30 min','+45 min'],rows);p('Values are km/h. Pre-issue readings use the preceding minute boundary. Post-issue readings are rounded forward to the next minute. Adjudication uses the entire time series; these landmarks illustrate the trace.')
 head('Eligibility and outcome');p('An incident must be newly observed and directionally aligned. We exclude startup messages, stale creations and large feed gaps. The primary spatial screen uses 60 m and 40 degrees. After discovering an interchange ambiguity at Moordrecht, we added a separately labelled audit using the road number from official VILD 6.14.A. Use the verified subset when discussing named motorways.')
 p('The section speed equals observed link distance divided by summed travel time, requiring at least 90% length coverage. A new slowdown starts with a transition to three consecutive minutes at or below 50 km/h, following a speed of at least 70 in the prior ten minutes. Each required reading must be present. Repeat onsets within 60 minutes are merged. Warnings earn a hit if the onset is 15–45 minutes after first receipt. Missing verification stays unverified.')
 head('Exposure and comparison limits');p('This is a single daytime development window. Cases can share a motorway and a congestion episode. Missing observations, adjacent junctions, record updates and coverage of upstream sections all constrain the interpretation. The Dutch study keeps its exposure record separate from Finland. Training uses the 2–9 December development sessions and calibration uses 10–16 December, subject to the independent-positive gates. A confirmatory study would require newly reserved roads and dates.')
 p('Data sources: Nationaal Dataportaal Wegverkeer, Actueel beeld, motorway travel times, measurement-site tables and VILD 6.14.A. https://opendata.ndw.nu/ . Code, protocol and exposure: github.com/rtqayyum/nature-llm/tree/main/research/incident_message_forecasting/netherlands .')
 story.append(PageBreak());head('Geography, coverage and warning outcomes');story.append(Image(str(ROOT/'Dutch_pilot.png'),width=510,height=321));p('The geography and coverage figures use all retained sections. The warning-outcome panel shows the geometry-only primary policies. The incident trajectory is selected in order of receipt and prioritises a complete, road-verified trace.')
 story.append(PageBreak());head('Source, outcome and workload diagnostics');story.append(Image(str(ROOT/'Dutch_diagnostics.png'),width=505,height=477));p('A filled bulletin history is required for the reach denominator. Panels with few or zero events display the observed counts. The common-workload panel requires agreement with the bulletin road code.')
 # Include the overlapping hosted window as a separately denominated development result.
 hosted_summary = Path(__file__).parent / 'evidence/46893871410/summary.json'
 if hosted_summary.exists():
  ext = json.loads(hosted_summary.read_text())
  story.append(PageBreak());head('First extended Dutch capture | 2 December 2026')
  p(f"The hosted replay found {ext['observed_onsets']} slowdowns. Of {ext['onsets_with_full_lookback']} with a complete bulletin history, {ext['reachable_full']} could be reached by a first-received message at 15–45 minutes. Counts on this page cover only the hosted window. The local checkpoint overlaps it.")
  host_rows = []
  for label,counts in [('Named section',ext['burden']['official footprint']),('Named plus upstream',ext['burden']['official plus first upstream']),('Named, paired',ext['matched_workload']['official']),('Upstream, paired',ext['matched_workload']['upstream'])]:
   host_rows.append([label]+[counts[key] for key in ('hit','false','unverified','pending')])
  table(['Geometry-based policy','Hits','False','Unverified','Pending'],host_rows)
  p("The paired upstream hit preceded the onset by 38 min 54 s. Fifteen verified false warnings per hit exceeded the protocol limit of four. This archive lacks the location codes required to establish official road agreement.")
  p("The local road-verified Maarsbergen trace has 40 of 42 required minutes in the hosted archive. The 13:36 and 14:16 UTC readings are missing. The +45-minute speed and interval outcome remain unverified.")
 if s['first_message_receipt'][:10] >= '2026-12-03':
  story.append(PageBreak());head('Development evidence through 3 December 2026')
  p('Two non-overlapping hosted windows contained 274 distinct eligible situations and zero control-centre confirmations. Of 27 observed section slowdowns, 26 had complete bulletin history and 10 were reachable at the specified lead. The overlapping local pilot contributes no additional observations.')
  table(['Geometry-based policy','Hits','False','Unverified','Pending'],[['Named section',4,83,35,57],['Named plus upstream',5,102,59,70],['Named, paired',0,36,21,30],['Upstream, paired',2,28,27,30]])
  p('In 87 paired bulletins, upstream warnings gave two hits with leads of 38.9 and 34.5 minutes, and 14 verified false warnings per hit. Among the 57 closed upstream windows, 27 lacked verification. Both burden limits were exceeded. Two dates on the same four roads give insufficient independent corridor-weeks for a precision or superiority claim.')
  p('The road and repeat-report audit supported four independent fitting positives against a floor of 30. The calibration window starts 10 December and requires ten further positives. Additional test geography remains reserved.')
 if s['first_message_receipt'][:10] >= '2026-12-04':
  story.append(PageBreak());head('Three hosted afternoons through 4 December 2026')
  p('Among 449 distinct eligible situations, zero carried a control-centre confirmation. The three windows supplied 66,093 usable section-minutes. Of 42 observed slowdowns, 37 had a complete bulletin history and 16 were reachable at the required lead.')
  table(['Geometry-based policy','Hits','False','Unverified','Pending'],[['Named section',6,147,46,95],['Named plus upstream',10,202,82,133],['Named, paired',2,93,31,65],['Upstream, paired',5,79,42,65]])
  p('At 191 warnings per arm, upstream warnings yielded 15.8 verified false warnings per hit and 42/126 (33.3%) unverified among closed warnings. Hit leads ranged from 21.6 to 40.6 minutes upstream and from 18.6 to 36.6 minutes on the named section. Both arms exceeded both burden limits.')
  p('The map on 4 December contained 194 sections on the same four roads, compared with 161 on 3 December. These date-specific maps and three afternoons cannot establish precision across corridor-weeks. Eight independent road-verified fitting positives fall below the floor of 30. Later calibration requires another ten. Additional corridors and dates remain reserved for confirmation.')
 if s['first_message_receipt'][:10] >= '2026-12-07':
  story.append(PageBreak());head('Four hosted afternoons through 7 December 2026')
  p('Four hosted afternoon windows on A1, A2, A4 and A12 yielded 614 distinct eligible situations. Zero carried a traffic-control-centre confirmation. Independent speed observations across 91,674 valid section-minutes identified 56 slowdowns. Of the 50 with complete bulletin histories, 22 were reachable 15–45 minutes after first receipt (44%).')
  table(['Policy','Hits','False','Unverified','Pending'],[['Named section', 8, 206, 54, 135], ['Named plus first upstream', 13, 304, 94, 193], ['Named section, paired', 4, 145, 37, 102], ['First upstream, paired', 6, 132, 48, 102]])
  p('At 288 warnings per arm, the named section produced 36.25 verified false warnings per hit and 37/186 (19.9%) unverified among closed warnings. The upstream section produced 22 false per hit and 48/186 (25.8%) unverified. Both exceed the limits of four false per hit and 10% unverified.')
  p('For paired hits, the median first-receipt-to-onset delay was 29.3 minutes on the named section (range 18.6–36.6, four hits) and 36.7 minutes upstream (21.6–42.3, six hits).')
  p('After road-code verification and repeat-report checks, 14 independent fitting positives meet the timing criterion. Fitting requires 30 by 9 December and a separate ten calibration positives during 10–16 December. Calibration has yet to begin. Four afternoons on the same roads provide insufficient independent corridor-weeks to estimate precision. Defer model fitting and geographic expansion. Preserve fresh roads and future dates for confirmation.')
 if s['first_message_receipt'][:10] >= '2026-12-08':
  story.append(PageBreak());head('Five hosted afternoons through 8 December 2026')
  p('The five windows yielded 765 eligible situations, zero traffic-control-centre confirmations and 116,808 valid section-minutes. Of 73 observed slowdowns, 67 had full bulletin histories and 31 were reachable at 15–45 minutes. Overlapping captures and unobserved periods contribute no additional exposure.')
  table(['Geometry-based policy','Hits','False','Unverified','Pending'],[['Named section',13,257,70,164],['Named plus upstream',19,387,119,239],['Named, paired',8,192,51,128],['Upstream, paired',9,177,65,128]])
  p('At 379 warnings per arm, named and upstream warnings produced 24.0 and 19.7 verified false warnings per hit. Among 251 closed warnings per arm, 20.3% and 25.9% were unverified. Both arms exceeded both burden limits. Median first-receipt-to-onset delays were 27.6 and 32.6 minutes among paired hits.')
  p('The audit retained 26 independent fitting positives. Four more must come from 9 December. Ten separate positives are required during calibration on 10–16 December. Five afternoons do not establish corridor-week precision. Preserve fresh roads and future dates for confirmation.')
 if s['first_message_receipt'][:10] >= '2026-12-09':
  story.append(PageBreak());head('Six hosted afternoons through 9 December 2026')
  p('The six hosted afternoons yielded 924 distinct eligible situations, zero flagged as confirmed by the traffic control centre, and 142,186 valid section-minutes. Independent speed observations identified 96 slowdowns. Of the 86 with complete bulletin histories, 38 (44.2%) were reachable 15–45 minutes after first receipt.')
  table(['Policy','Hits','False','Unverified','Pending'],[['Named section', 15, 306, 77, 207], ['Named plus upstream', 25, 462, 133, 302], ['Named section, paired', 10, 235, 58, 165], ['First upstream, paired', 14, 216, 73, 165]])
  p('At 468 warnings per arm, 303 closed in each. The named section produced 23.5 verified false warnings per hit and 19.1% unverified among closed warnings. Upstream produced 15.4 per hit and 24.1% unverified. Both exceed four false per hit and 10% unverified. Median first-receipt-to-onset delay among paired hits was 27.4 minutes on the named section (15.6–36.6) and 30.6 minutes upstream (15.5–42.3).')
  p('The final fitting audit retained 34 independent positive situations after road verification and repeat-report checks, clearing the minimum of 30. Ten separate calibration positives are required on 10–16 December. The six completed windows all fall in fitting. Calibration support is pending. Six afternoons on the same roads provide insufficient independent corridor-weeks for a transferable precision estimate. Defer fitting and geographic expansion. Reserve fresh roads and dates for confirmation.')
 if s['first_message_receipt'][:10] >= '2026-12-14':
  story.append(PageBreak());head('Seven Dutch development windows through 14 December 2026')
  p('14 December supplied 147 eligible situations and 20 observed slowdowns. All 20 had complete bulletin histories and five were timely reachable. The road-code and repeat-report audit retained four independent positive situations for calibration. On this date alone each matched policy issued 89 warnings, with one hit, 45 verified false, 11 unverified and 32 pending.')
  p('Across seven non-overlapping hosted afternoons, 1,071 distinct eligible situations included zero flagged as confirmed by the traffic control centre. Independent speed observations over 167,700 usable section-minutes identified 116 slowdowns. Of 106 with complete bulletin histories, 43 (40.6%) were reachable 15–45 minutes after first receipt.')
  table(['Policy','Hits','False','Unverified','Pending'],[['Named section', 17, 359, 91, 244], ['Named plus upstream', 26, 547, 151, 364], ['Named, paired', 11, 280, 69, 197], ['Upstream, paired', 15, 261, 84, 197]])
  p('Each paired policy issued 557 warnings, of which 360 closed. Named-section warnings produced 25.5 verified false per hit and 19.2% unverified among closed warnings. Upstream warnings produced 17.4 false per hit and 23.3% unverified. Both exceed four false per hit and 10% unverified. Median receipt-to-onset delays for paired hits were 27.6 minutes on the named section (range 15.6–36.6) and 31.5 upstream (15.5–42.3).')
  p('The dated fitting period yielded 34 independent positives against a minimum of 30. The separate calibration period has four of the required ten. Defer fitting. Seven afternoons on four development roads provide too few independent corridor-weeks for transferable precision. Further geographic exposure is unjustified. Reserve fresh roads and dates for confirmation.')
 def foot(c,d):
  c.setFont('Helvetica',8);c.setFillColor(HexColor('#526c70'));c.drawString(40,24,'DUTCH MOTORWAY INCIDENT-MESSAGE STUDY  /  DEVELOPMENT');c.drawRightString(552,24,str(d.page))
 SimpleDocTemplate(str(ROOT/'Dutch_Motorway_Pilot.pdf'),pagesize=A4,leftMargin=40,rightMargin=40,topMargin=38,bottomMargin=40).build(story,onFirstPage=foot,onLaterPages=foot)
if __name__=='__main__':create()
