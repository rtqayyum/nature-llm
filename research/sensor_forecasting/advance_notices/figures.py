"""Draw fourteen figures from measured study outputs and archive their plotting tables."""
import argparse
import json
import textwrap
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from data import CENTRES, HERE, MONTHS
from forecast import CORE

TEAL="#087b72"
NAVY="#243c58"
ORANGE="#af5b21"
MUTED="#5f7377"
GREEN="#559d85"
GRID="#dce5e5"
INK="#1c3036"
COLORS={"s1":NAVY,"s2_num":"#7298ba","s2_llm":"#775b91","fields":"#ad7447","rules":"#687a3e","s3":TEAL,"s2_s3":"#277697"}
NAMES={"s1":"S1 local schedule","s2_num":"S2 numerical","s2_llm":"S2 numerical + Qwen","fields":"S3 fields only",
       "rules":"S3 fields + rules","s3":"S3 fields + Qwen","s2_s3":"S2 + S3 notices"}
AREAS={"cheshire":"Cheshire · M6","essex":"Essex · M25","mersey":"Merseyside · M62","surrey":"Surrey · M25","pooled":"All four corridors"}
ORDER=["surrey","essex","cheshire","mersey"]
SHORT={"surrey":"Surrey","essex":"Essex","cheshire":"Cheshire","mersey":"Merseyside",
       "kent":"Kent","sheffield":"Sheffield","leicester":"Leicester","preston":"Preston"}


def pct(a,b):
    return f"{100*a/b:.1f}%" if b else "unavailable"


def plot_all(out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.labelcolor":INK,"text.color":INK,"xtick.color":MUTED,
                         "ytick.color":MUTED,"font.size":10.5,"axes.edgecolor":GRID,"axes.titlecolor":INK,
                         "pdf.fonttype":42,"svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False})
    result=pd.read_csv(HERE/"results.csv")
    p=result.query("area=='pooled' and policy=='q250'").set_index("arm")
    s1,s3=p.loc["s1"],p.loc["s3"]
    sup=pd.read_csv(HERE/"support.csv")
    cov=pd.read_csv(HERE/"coverage.csv.gz")
    old=pd.read_csv(HERE/"prior_coverage.csv.gz")
    pair=pd.read_csv(HERE/"paired.csv")
    overlap=pd.read_csv(HERE/"overlap.csv")
    issued=pd.read_csv(HERE/"issued.csv.gz")
    rank=pd.read_csv(HERE/"ranking.csv").set_index("arm")
    figure_list=[]

    def base(label,title):
        f=plt.figure(figsize=(9.5,6.5),facecolor="white")
        f.text(.08,.947,label.upper(),fontsize=10,color=TEAL,weight="bold")
        f.text(.08,.874,title,fontsize=20,color=INK,weight="bold")
        ax=f.add_axes([.21,.295,.70,.49])
        return f,ax

    def finish(f,k,name,title,caption,table):
        stem=f"{k:02d}_{name}"
        f.text(.08,.165,"\n".join(textwrap.wrap(caption,108)),ha="left",va="top",fontsize=10,color=INK,linespacing=1.45)
        f.text(.08,.049,"Tariq Qayyum  /  nature-llm     ·     S3 advance roadworks notices",fontsize=8,color=MUTED)
        f.text(.94,.049,f"FIGURE {k:02d}",fontsize=8,color=MUTED,ha="right")
        f.savefig(out/(stem+".pdf"),facecolor="white",metadata={"Title":title,"Creator":"nature-llm"})
        f.savefig(out/(stem+".png"),facecolor="white",dpi=165)
        plt.close(f)
        table.to_csv(out/(stem+".csv"),index=False)
        figure_list.append(dict(number=k,stem=stem,title=title,caption=caption))

    def horizontal(ax):
        ax.grid(axis="x",color=GRID,lw=.7)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="both",length=0,pad=5)

    title="Where were the observed slowdowns?"
    f,ax=base("01  /  Geographic and temporal support",title)
    table=sup.assign(month=sup.cohort.str.split("_").str[1])
    g=table.pivot(index="area",columns="month",values="events").loc[ORDER,list(MONTHS)]
    ax.set_position([.20,.34,.71,.44])
    im=ax.imshow(g,aspect="auto",cmap="GnBu",vmin=0,vmax=max(1,g.max().max()))
    for i in range(len(g)):
        for j in range(g.shape[1]):
            n=g.iloc[i,j]
            ax.text(j,i,str(n),ha="center",va="center",weight="bold",color="white" if n>.64*g.max().max() else INK)
    ax.set_yticks(range(len(g)),[AREAS[a] for a in g.index]);ax.set_xticks(range(6),[m.title() for m in MONTHS])
    ax.tick_params(length=0);ax.spines[:].set_visible(False)
    caption=f"Each cell counts a new, sustained slowdown corroborated by two detectors. The 24 corridor-months supplied {int(s1.events):,} observable events from 116 mapped detectors. The same denominator is used for every method."
    finish(f,1,"event_support",title,caption,table)

    title="How early was a linked work notice visible?"
    f,ax=base("02  /  Publication lead",title)
    d=cov[cov.covered].sort_values("source_age_hours").copy()
    d["cumulative_percent"]=100*np.arange(1,len(d)+1)/max(1,len(d))
    if len(d):
        ax.step(d.source_age_hours,d.cumulative_percent,where="post",color=TEAL,lw=2.8)
        ax.set_xscale("log");med=d.source_age_hours.median()
        ax.axvline(med,ls="--",color=ORANGE);ax.text(.97,.14,f"Median  {med:.1f} h",transform=ax.transAxes,ha="right",color=ORANGE)
    ax.set_ylim(0,103);ax.set_xlabel("Hours from first archived availability of the version to onset · log scale")
    ax.set_ylabel("Linked events (%)");horizontal(ax)
    caption=f"{len(d):,} events had a native planned-work record for that section and onset at a verifiable forecast opportunity. Source age starts when that exact version was demonstrably available. It differs from the 15–45 minute lead of a model warning."
    finish(f,2,"notice_age",title,caption,d[["cohort","section","onset_time","record_id","source_age_hours","cumulative_percent"]])

    title="Did active plans distinguish event windows?"
    f,ax=base("03  /  Added information",title)
    g=sup.groupby("area")[["native_positive","positive","native_event_free","event_free"]].sum().loc[ORDER]
    x=np.arange(len(g));w=.34
    g["event_percent"]=100*g.native_positive/g.positive.replace(0,np.nan)
    g["event_free_percent"]=100*g.native_event_free/g.event_free.replace(0,np.nan)
    ax.bar(x-w/2,g.event_percent,w,label="Onset within 15–45 min",color=TEAL)
    ax.bar(x+w/2,g.event_free_percent,w,label="Event-free window",color="#91a4ad")
    ax.set_xticks(x,[SHORT[k] for k in g.index]);ax.set_ylabel("Observable windows with an active plan (%)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.13),ncol=2,frameon=False,fontsize=9)
    ax.set_ylim(0,min(107,max(10,np.nanmax(g[["event_percent","event_free_percent"]].values)*1.24)))
    ax.grid(axis="y",color=GRID);ax.set_axisbelow(True)
    caption=f"Across the four corridors, structured plans covered {pct(g.native_positive.sum(),g.positive.sum())} of observable positive forecast windows and {pct(g.native_event_free.sum(),g.event_free.sum())} of event-free windows. A single event can contribute up to three positive quarters."
    finish(f,3,"exposure_specificity",title,caption,g.reset_index())

    title="How many events did each method warn of?"
    f,ax=base("04  /  Primary comparison",title)
    g=p.loc[list(CORE)].copy();y=np.arange(len(g))
    ax.set_position([.29,.30,.58,.47]);ax.barh(y,g.hits,color=[COLORS[a] for a in g.index],height=.58)
    for i,v in enumerate(g.itertuples()):ax.text(v.hits+max(g.hits)*.013,i,f"{int(v.hits)}  ({v.recall:.1%})",va="center",fontsize=9)
    ax.set_yticks(y,[NAMES[a] for a in g.index]);ax.invert_yaxis();ax.set_xlim(0,max(g.hits)*1.3)
    ax.set_xlabel("Distinct slowdowns warned");horizontal(ax)
    caption=f"Every method spent exactly {int(s1.total_issued):,} warnings. Each credited onset followed its warning by 15–45 minutes. S3 caught {int(s3.hits):,} of {int(s1.events):,}, compared with {int(s1.hits):,} for S1."
    finish(f,4,"primary_comparison",title,caption,g.reset_index())

    title="Did the effect transfer across corridors?"
    f,ax=base("05  /  Paired uncertainty",title)
    g=pair.query("arm=='s3' and control=='s1'").set_index("area").loc[[*ORDER,"pooled"]]
    ax.axvline(0,color="#8a9799",lw=1)
    for i,a in enumerate(g.index):
        v=g.loc[a];c=TEAL if a=="pooled" else NAVY
        ax.plot([v.lower_pp,v.upper_pp],[i,i],color=c,lw=2)
        ax.scatter(v.gain_pp,i,color=c,s=70 if a=="pooled" else 40,zorder=3)
    ax.set_yticks(range(len(g)),[AREAS[a] for a in g.index]);ax.invert_yaxis();horizontal(ax)
    ax.set_xlabel("S3 minus S1 recall · percentage points")
    z=g.loc["pooled"]
    caption=f"The pooled recall difference was {z.gain_pp:+.2f} percentage points, with a paired 95% interval of {z.lower_pp:+.2f} to {z.upper_pp:+.2f}. Resampling preserves section pairing across months and local two-day time blocks."
    finish(f,5,"regional_uncertainty",title,caption,g.reset_index())

    title="What happened to the issued warnings?"
    f,ax=base("06  /  Operator workload",title)
    g=p.loc[list(CORE)];y=np.arange(len(g));left=np.zeros(len(g))
    ax.set_position([.29,.30,.64,.46])
    for k,name,c in [("hits","Hit",TEAL),("false_alerts","Verified false","#a7b7bb"),("unverified","Unverified",ORANGE)]:
        ax.barh(y,g[k],left=left,height=.55,color=c,label=name)
        left+=g[k].values
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.17),ncol=3,frameon=False,fontsize=9)
    ax.set_yticks(y,[NAMES[a] for a in g.index]);ax.invert_yaxis();horizontal(ax)
    ax.set_xlabel("Issued warnings");ax.set_xlim(0,int(s1.total_issued)*1.01)
    caption=f"S1 produced {int(s1.false_alerts):,} verified false and {int(s1.unverified):,} unverified alerts. S3 produced {int(s3.false_alerts):,} and {int(s3.unverified):,}, respectively. Unverified means the detector pair could not establish the outcome."
    finish(f,6,"false_and_unverified",title,caption,g.reset_index())

    title="Which events changed hands?"
    f,ax=base("07  /  Paired events",title)
    g=overlap.query("arm=='s3' and control=='s1'").set_index("area").loc[ORDER]
    y=np.arange(len(g));ax.barh(y,-g.lost,color=ORANGE,label="S1 only");ax.barh(y,g.gained,color=TEAL,label="S3 only")
    span=max(2,g.lost.max(),g.gained.max())*1.30
    for i,z in enumerate(g.itertuples()):
        ax.text(-z.lost-span*.025,i,str(z.lost),ha="right",va="center");ax.text(z.gained+span*.025,i,str(z.gained),va="center")
    ax.axvline(0,color=NAVY,lw=.8);ax.set_yticks(y,[SHORT[a] for a in g.index]);ax.invert_yaxis()
    ax.set_xlim(-span,span);ax.set_xlabel("Exclusive hits relative to the other method");horizontal(ax)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.16),ncol=2,frameon=False)
    caption=f"S3 gained {g.gained.sum():,} events S1 missed and lost {g.lost.sum():,} events S1 caught. They shared {g.shared.sum():,} successful event warnings. Counting paired changes distinguishes genuine extra coverage from exchanging events."
    finish(f,7,"gained_lost",title,caption,g.reset_index())

    title="How did warning capacity change recall?"
    f,ax=base("08  /  Workload sensitivity",title)
    g=result.query("area=='pooled' and arm in @CORE").copy()
    g["quota"]=g.policy.map({"q125":.125,"q250":.25,"q500":.50})
    for a,m,line in [("s1","o","-"),("s2_num","s","--"),("fields","D",":"),("s3","^","-")]:
        dd=g[g.arm==a].sort_values("quota");ax.plot(dd.quota,100*dd.recall,marker=m,ls=line,lw=2,color=COLORS[a],label=NAMES[a])
    ax.set_xticks([.125,.25,.5],["8","4","2"]);ax.set_xlabel("Section-days per allowed warning");ax.set_ylabel("Slowdowns warned (%)")
    ax.legend(loc="upper left",fontsize=9,frameon=False,ncol=2);horizontal(ax);ax.set_ylim(bottom=0)
    g3=g[g.arm=="s3"].sort_values("quota")
    caption="S3 caught " + ", ".join(f"{int(a.hits)} with {int(a.total_issued):,} warnings" for a in g3.itertuples()) + ". All methods received matching capacity at each point. The middle point was specified as primary."
    finish(f,8,"quota_response",title,caption,g)

    title="How much warning time did operators gain?"
    f,ax=base("09  /  Time before slowdown",title)
    g=issued.query("policy=='q250' and outcome=='hit'").copy()
    g["lead_minutes"]=(g.onset_slot-g.issue_slot)*15
    a=g.groupby(["arm","lead_minutes"]).size().rename("hits").reset_index()
    x=np.arange(3)
    for i,k in enumerate(("s1","s2_num","s3")):
        z=a[a.arm==k].set_index("lead_minutes").reindex([15,30,45]).hits.fillna(0)
        ax.bar(x+(i-1)*.24,z,.23,color=COLORS[k],label=NAMES[k])
    ax.set_xticks(x,["15 min","30 min","45 min"]);ax.set_xlabel("Recorded issue-to-onset lead");ax.set_ylabel("Distinct hits")
    ax.legend(fontsize=9,frameon=False);ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(axis="y",color=GRID);ax.set_axisbelow(True)
    caption=f"Median recorded lead among successful warnings was {s1.median_lead_minutes:g} minutes for S1 and {s3.median_lead_minutes:g} for S3. Archive timestamps describe forecast opportunity. Actual driver receipt times were not measured."
    finish(f,9,"warning_lead",title,caption,a)

    title="What changed when the notice policy changed?"
    f,ax=base("10  /  Ablation and timing checks",title)
    variants={"s3":"Primary (4×)","weak":"Weaker (2×)","strong":"Stronger (8×)","fixed_times":"Keep S1 issue times",
              "late":"Access delayed 7 days","earlier_hour":"Summer window −1 h","later_hour":"Summer window +1 h"}
    g=p.loc[list(variants)].copy();g["net_hits"]=g.hits-s1.hits
    y=np.arange(len(g));ax.axvline(0,color=NAVY,lw=1);ax.barh(y,g.net_hits,color=[TEAL]+["#7b929b"]*(len(g)-1),height=.55)
    span=max(2,abs(g.net_hits).max());lo=min(-.12*span,g.net_hits.min()-.25*span);hi=max(.12*span,g.net_hits.max()+.25*span)
    for i,v in enumerate(g.net_hits):ax.text(v+(.035*span if v>=0 else -.035*span),i,f"{v:+.0f}",ha="left" if v>=0 else "right",va="center",fontsize=9)
    ax.set_xlim(lo,hi);ax.set_position([.31,.30,.59,.48]);ax.set_yticks(y,list(variants.values()));ax.invert_yaxis();horizontal(ax)
    ax.set_xlabel("Additional hits compared with S1");ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    caption=f"At the same workload, holding issue times fixed gave {int(g.loc['fixed_times','hits'])} hits and delaying access by seven days gave {int(g.loc['late','hits'])}. Strength and time-zone variants were specified before target outcomes were scored."
    finish(f,10,"notice_ablation",title,caption,g.reset_index())

    title="How well did scores rank rare event windows?"
    f,ax=base("11  /  Precision and recall",title)
    curves=pd.read_csv(HERE/"precision_recall.csv")
    for k,ls in [("s1","-"),("s2_num","--"),("s2_llm","-."),("fields",":"),("s3","-")]:
        dd=curves[(curves.arm==k)&(curves.recall>0)];ax.plot(100*dd.recall,100*dd.interpolated_precision,
            color=COLORS[k],ls=ls,lw=2,label=f"{NAMES[k]}  (AP {rank.loc[k,'average_precision']:.3f})")
    prev=rank.prevalence.iloc[0];ax.axhline(100*prev,color=MUTED,ls="-.",lw=1.2,label="Event-window prevalence")
    ax.set_xlabel("Recall of observable positive quarters (%)");ax.set_ylabel("Interpolated precision (%)");ax.set_ylim(bottom=0);horizontal(ax)
    ax.legend(frameon=False,fontsize=8,loc="upper right")
    caption=f"Of {int(rank.observable_quarters.iloc[0]):,} eligible quarters, {prev:.2%} had an onset in the next 15–45 minutes. AP is average precision from all score thresholds. Curves are interpolated for display and exclude the undefined zero-recall endpoint."
    finish(f,11,"rare_event_ranking",title,caption,curves.merge(rank.reset_index()[["arm","average_precision","prevalence"]],on="arm"))

    title="What did two roadside detectors actually see?"
    f,ax=base("12  /  Source-to-outcome trace",title)
    examples=pd.read_csv(HERE/"trace_examples.csv");ex=examples.iloc[0]
    readings=pd.read_csv(HERE/"trace_speeds.csv");g=readings[readings.area==ex.area].copy()
    g["reference_percent"]=100*g.kmh/g.reference_kmh
    for (site,frame),c in zip(g.groupby("site"),(TEAL,NAVY)):
        ax.plot(frame.minutes,frame.reference_percent,marker="o",ms=4,lw=2,label=site,color=c)
    ax.axhline(60,ls="--",lw=1.2,color=ORANGE,label="Slowdown threshold");ax.axvline(0,color=INK,lw=1)
    if ex.issue_slot>=0:ax.axvline((ex.issue_slot-ex.onset_slot)*15,ls=":",lw=1.8,color="#9d4c75",label="S3 warning")
    ax.set_xlabel("Minutes relative to verified section onset");ax.set_ylabel("Speed / overnight reference (%)")
    ax.legend(ncol=2,fontsize=8,frameon=False);ax.grid(axis="y",color=GRID);ax.set_axisbelow(True)
    location_note=(" The published text names the clockwise M25. These detectors are on the anticlockwise carriageway."
                   if ex.work_ref=="00497442-001" and str(ex.section).startswith("M25 B") else "")
    caption=f"{SHORT[ex.area]}, {ex.section}, {ex.timestamp}. The {ex.snapshot} release documents work {ex.work_ref}.{location_note} Points show recorded quarter-hour speeds in the first qualifying example."
    finish(f,12,"verified_detector_trace",title,caption,g)

    title="How many S1 misses had an advance notice?"
    f,ax=base("13  /  Reach of the new information",title)
    joined=pd.concat([old.assign(sample="Earlier S2 roads"),cov.assign(sample="Fresh S3 roads")])
    g=joined[joined.s1_hit==0].groupby(["sample","area"]).covered.agg(["sum","count"]).reset_index()
    g=g.rename(columns={"sum":"covered","count":"missed"});g["percent"]=100*g.covered/g.missed
    g=g.set_index("area").loc[["kent","sheffield","leicester","preston",*ORDER]].reset_index()
    y=np.arange(len(g));ax.barh(y,g.percent,color=[MUTED if a=="Earlier S2 roads" else TEAL for a in g["sample"]],height=.59)
    for i,row in enumerate(g.itertuples()):ax.text(row.percent+1,i,f"{row.covered}/{row.missed}",va="center",fontsize=9)
    ax.set_xlim(0,min(120,max(22,g.percent.max()+18)));ax.set_yticks(y,[SHORT[a] for a in g.area]);ax.invert_yaxis();horizontal(ax)
    ax.set_xlabel("S1 misses with a qualifying planned-work notice (%)")
    p0=g.groupby("sample")[["covered","missed"]].sum()
    caption="In grey, previously evaluated S2 roads had {}/{} S1 misses linked to advance work. In green, the independent S3 roads had {}/{}. A matching planned notice establishes potential coverage. It does not establish that the work caused the slowdown.".format(*p0.loc["Earlier S2 roads"],*p0.loc["Fresh S3 roads"])
    finish(f,13,"coverage_of_missed_events",title,caption,g)

    title="Did the text reader identify the affected direction?"
    f,unused=base("14  /  Post-outcome diagnostic",title)
    unused.remove()
    g=pd.read_csv(HERE/"semantic_accuracy.csv")
    for j,row in enumerate(g.itertuples()):
        ax=f.add_axes([.16+.42*j,.37,.29,.38])
        matrix=np.array([[row.true_negative,row.false_positive],[row.false_negative,row.true_positive]])
        ax.imshow(matrix,cmap="GnBu",vmin=0,vmax=max(1,g[["true_negative","true_positive","false_positive","false_negative"]].max().max()))
        for yy in range(2):
            for xx in range(2):
                v=matrix[yy,xx]
                ax.text(xx,yy,str(v),color="white" if v>=12 else INK,ha="center",va="center",weight="bold",fontsize=17)
        ax.set_title(f"{row.method}   ·   {row.correct}/{row.queries} correct",fontsize=11,pad=9)
        ax.set_xticks([0,1],["No","Yes"]);ax.set_yticks([0,1],["No","Yes"]);ax.tick_params(length=0)
        ax.set_xlabel("Reader predicted relevance")
        if j==0:ax.set_ylabel("Reference reading")
        ax.spines[:].set_visible(False)
    caption="One internal AI-assisted reading, blinded to the model outputs, assessed 32 hash-selected road-and-direction queries after outcome scoring. At a 0.5 cutoff Qwen marked all 32 relevant. The fixed rules correctly classified 31. This small diagnostic concerns notice interpretation."
    finish(f,14,"text_direction_audit",title,caption,g)

    (out/"captions.json").write_text(json.dumps(figure_list,indent=2)+"\n")
    pd.DataFrame(figure_list).to_csv(HERE/"figure_index.csv",index=False)
    with zipfile.ZipFile(HERE/"s3_figures.zip","w",zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for f in sorted(out.iterdir()):
            if f.suffix in (".csv",".pdf",".png",".json"):
                archive.write(f,f.name)
    return figure_list


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure_dir",type=Path)
    plot_all(p.parse_args().figure_dir)
