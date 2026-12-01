"""Ten measured feasibility figures, with source and outcome denominators on each page."""
import textwrap
from datetime import datetime,timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from archive import HERE

BLUE,TEAL,ORANGE,GREY,LIGHT="#163d58","#047e78","#b95b38","#657888","#d3dfe4"
COLS=[TEAL,ORANGE,BLUE,LIGHT,GREY]
STATE=["new_onset","already_slow","neither","unverified"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":LIGHT,"pdf.fonttype":42})


def render():
    check=HERE/"coverage"
    idx=pd.read_csv(HERE/"archive_index.csv.gz").sort_values(["archive_id","query_day","road"]).drop_duplicates("archive_id")
    elig=idx[idx.qualifies]
    sample=pd.read_csv(HERE/"sample.csv")
    alt=pd.read_csv(check/"sample.csv")
    cov=pd.read_csv(check/"april_receipts.csv")
    groups=[pd.read_csv(p/"timing_summary.csv") for p in (HERE,check)]
    windows=pd.read_csv(check/"matched_windows.csv.gz")
    probes=pd.read_csv(HERE/"source_overlap_probes.csv")
    receipts=pd.read_csv(HERE/"search_receipts.csv")
    index=[]
    stamp=datetime(2026,12,1,tzinfo=timezone.utc)
    pdf=PdfPages(HERE/"S5_closure_timing.pdf",metadata={"Title":"Do unplanned lane-closure reports arrive early enough?",
                 "Author":"Tariq Qayyum","CreationDate":stamp,"ModDate":stamp})
    def page(title,sub,labels,sources):
        fig=plt.figure(figsize=(12,7.3),facecolor="white")
        fig.text(.07,.925,"MOTORWAY FORECASTING  /  S5 FEASIBILITY STUDY",color=TEAL,weight="bold",size=10)
        fig.text(.07,.842,title,color=BLUE,size=21,weight="bold")
        fig.text(.07,.777,sub,color=GREY,size=11)
        axes=[fig.add_axes([.105,.27,.355,.37]),fig.add_axes([.59,.27,.355,.37])]
        for ax,lab,src in zip(axes,labels,sources,strict=True):
            n=len(index)+1; index.append((n,lab,src));ax.set_title(f"{n}. {lab}",loc="left",fontsize=11.2,color=BLUE,weight="bold",pad=16)
            ax.tick_params(labelcolor=BLUE);ax.set_axisbelow(True);ax.yaxis.grid(alpha=.16)
        return fig,axes
    def finish(fig,note):
        fig.text(.07,.133,textwrap.fill(note,143),color=BLUE,size=10,va="top")
        fig.text(.07,.045,"Tariq Qayyum  ·  1 December 2026  ·  National Highways WebTRIS and publicly archived notices",color=GREY,size=9)
        pdf.savefig(fig);plt.close(fig)
    f,(a,b)=page("Can we recover the first warning?", "M1, M4 and M6 archive searches from 25 May through 3 June 2026.",
                 ["Archive records and sample","Eligible IDs by first query date"],["archive_index.csv.gz; search_receipts.csv; sample.csv","archive_index.csv.gz"])
    counts=[receipts.rows.sum(),len(idx),len(elig),len(sample)]
    a.bar(range(4),counts,color=[GREY,BLUE,TEAL,ORANGE]);a.set_yscale("log");a.set_ylim(1,max(counts)*2.4)
    a.set_xticks(range(4),["Search rows","Unique IDs","Eligible","Sample"]);a.set_ylabel("Count (log scale)")
    for i,n in enumerate(counts):a.text(i,n*1.14,str(int(n)),ha="center",color=BLUE)
    xs=sorted(receipts.query_day.unique())
    for road,col in zip(["M1","M4","M6"],[BLUE,TEAL,ORANGE]):
        ys=elig[elig.road==road].groupby("query_day").size().reindex(xs,fill_value=0);b.plot(range(len(xs)),ys,"o-",label=road,color=col)
    b.set_xticks(range(0,len(xs),2),[pd.Timestamp(x).strftime("%d %b") for x in xs[::2]]);b.set_ylabel("Eligible IDs");b.legend(frameon=False,ncol=3,fontsize=9)
    finish(f,"The 24 IDs were fixed before reading their sensor outcomes. Each individual public lookup returned one body and no explicit historical receipt for that version.")

    f,(a,b)=page("Which detector pairs can verify the outcome?", "The secondary rule uses only reporting quality from 13–19 April, before any report or matched control.",
                 ["Distance from the notice pin","Availability during the April screening week"],["sample.csv; coverage/sample.csv","coverage/april_receipts.csv"])
    for i,(x,y) in enumerate(zip(sample.max_pin_distance_km,alt.max_pin_distance_km,strict=True)):
        j=(i%9-4)*.017
        a.plot([j,1+j],[x,y],color=LIGHT,lw=1)
        if pd.notna(x):a.scatter(j,x,s=15,color=BLUE)
        if pd.notna(y):a.scatter(1+j,y,s=15,color=TEAL)
    a.set_xlim(-.35,1.35);a.set_xticks([0,1],["Map-only pair","April-qualified pair"]);a.set_ylabel("Farthest detector from pin (km)");a.axhline(3,ls=":",color=GREY)
    b.hist(100*cov.valid_quarters/672,bins=np.linspace(0,100,11),color=TEAL,edgecolor="white")
    b.axvline(80,color=ORANGE,ls="--",lw=2);b.set_xlim(0,104);b.set_xlabel("Usable quarter-hours (%)");b.set_ylabel("Candidate detectors")
    finish(f,"Pins are approximate. Each pair must lie on the reported motorway and direction, within three kilometres of the pin. Calendar matching always uses the same two detectors.")

    f,(a,b)=page("How often did a new slowdown follow?", "The displayed report clock is a retrospective proxy. No row in this sample verifies a forecast issued in real time.",
                 ["Coverage for all 24 sampled notices","Outcomes on complete matched sets"],["timing_summary.csv; coverage/timing_summary.csv","coverage/timing_summary.csv"])
    labs=["New onset","Already slow","Neither","Unverified","Unmapped"]
    def stack(ax,vals,names):
        xs=np.arange(len(names));left=np.zeros(len(names))
        for k,(lab,col) in enumerate(zip(labs,COLS)):
            n=np.asarray(vals)[:,k];ax.bar(xs,n,bottom=left,color=col,width=.53,label=lab)
            for i,v in enumerate(n):
                if v>0:ax.text(i,left[i]+v/2,str(int(v)),ha="center",va="center",size=9,color=BLUE if k==3 else "white")
            left+=n
        ax.set_xticks(xs,names);ax.set_ylabel("Windows");ax.set_ylim(0,max(1,left.max())*1.17)
    rows=[]
    for g in groups:
        s=g.query("shift_minutes==0 and support=='all_mapped' and arm=='report'").iloc[0]
        rows.append([*[s[k] for k in STATE],len(sample)-s.windows])
    stack(a,rows,["Map only","April screen"])
    cg=groups[1].query("shift_minutes==0 and support=='all_four_verified'").set_index("arm")
    stack(b,[[*[cg.loc[t,k] for k in STATE],0] for t in ["report","matched_clock"]],["Report clock","3 earlier weeks"])
    handles,labels=a.get_legend_handles_labels();f.legend(handles,labels,loc="lower center",bbox_to_anchor=(.50,.162),ncol=5,frameon=False,fontsize=9)
    finish(f,"A new onset needs two clear and then two slow quarters at each detector, with corroboration within one quarter. Missing data and already-slow pairs have separate categories.")

    f,(a,b)=page("How sensitive is the timing comparison?", "The registered analysis aligns the displayed civil clocks. The ±60-minute checks are descriptive.",
                 ["New onsets under clock shifts","A trace at a frozen report location"],["coverage/timing_summary.csv","coverage/matched_windows.csv.gz; coverage/sample.csv"])
    s=groups[1].query("support=='all_four_verified'")
    for name,col in [("report",TEAL),("matched_clock",BLUE)]:
        t=s[s.arm==name].sort_values("shift_minutes");a.plot(t.shift_minutes,100*t.new_onset/t.windows.replace(0,np.nan),"o-",label="Report" if name=="report" else "Earlier weeks",color=col)
    a.set_xticks([-60,0,60],["−60 min","Primary","＋60 min".replace("＋","+")]);a.set_ylabel("New onset among verified windows (%)");a.legend(frameon=False)
    valid=windows[(windows.week_lag==0)&(windows.clock_shift_minutes==0)&(windows.state!="unverified")].set_index("archive_id")
    case=next((r for r in alt.archive_id if r in valid.index),None)
    if case:
        r=valid.loc[case];quarters=np.arange(-1,6)
        for name,col in [("a",TEAL),("b",BLUE)]:
            v=[100*r[f"speed_{name}_{j:+d}"]/r["reference_"+name] for j in quarters]
            b.plot(quarters*15,v,"o-",label="Detector "+str(int(r["site_"+name])),color=col)
        b.axhline(60,ls="--",color=ORANGE,lw=1.4,label="Slow threshold");b.axvline(0,ls=":",color=GREY)
        b.set_xlabel("Minutes from proxy decision");b.set_ylabel("Speed / detector reference (%)");b.legend(frameon=False,fontsize=8)
    finish(f,"The trace is the first hash-ordered report with complete measurements under the April screen. It was selected regardless of whether the pair slowed down.")

    f,(a,b)=page("Can a prospective test be scored today?", "Notice timing and traffic observations must cover the same roads and dates.",
                 ["A source-specific M1 timeline","Speed reports returned by six sites"],["timeline_example.csv","source_overlap_probes.csv"])
    timeline=pd.read_csv(HERE/"timeline_example.csv")
    mins=[int(time[:2])*60+int(time[3:5]) for time in timeline.local_clock]
    tt=np.asarray(mins)-mins[0];a.hlines(range(3),0,tt,color=LIGHT,lw=5);a.scatter(tt,range(3),s=66,color=[GREY,TEAL,ORANGE],zorder=3)
    for i,t in enumerate(timeline.local_clock):a.annotate(t,(tt[i],i),xytext=(5,6),textcoords="offset points",color=BLUE)
    a.set_yticks(range(3),["Delay sign","2 lanes closed","Restriction lifted"]);a.invert_yaxis();a.set_ylim(2.5,-.5);a.set_xlim(-4,tt.max()+30);a.set_xlabel("Minutes from first timeline entry")
    y=probes.groupby("anchor_day").returned_rows.sum();x=np.arange(len(y));b.bar(x,y.to_numpy(),color=[TEAL if n else GREY for n in y])
    for i,n in enumerate(y):b.annotate(str(int(n)),(i,n),xytext=(0,5),textcoords="offset points",ha="center",color=BLUE,fontsize=9)
    b.set_xticks(x,[pd.Timestamp(q).strftime("%d %b") for q in y.index],rotation=34,ha="right");b.set_ylim(0,max(1,y.max())*1.21);b.set_ylabel("Quarter-hour rows returned")
    finish(f,"The public M1 timeline distinguishes a delay sign from the later lane closure. The availability checks use two historically reporting sites per pilot motorway and do not measure forecasting accuracy.")
    pdf.close()
    pd.DataFrame(index,columns=["figure","question","data"]).to_csv(HERE/"figure_index.csv",index=False)


if __name__=="__main__":
    render()
