"""Plot first complete stop patterns and bounding intervals of the first same-trip edits."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent


def plot(destination):
    with (HERE / "first_patterns.csv").open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter((r["instruction"], r["first_signature"]) for r in rows)
    with (HERE / "timing.csv").open() as f:
        events = sorted((r for r in csv.DictReader(f) if r["first_edit_prior_utc"]),
                        key=lambda r: r["revision_utc"])
    fig, axes = plt.subplots(1, 2, figsize=(8.15, 2.85), gridspec_kw={"width_ratios":[1.16,1]})
    fig.subplots_adjust(left=.17, right=.985, top=.75, bottom=.29, wspace=.56)
    teal, rust, gray = "#177168", "#a24d20", "#686e76"
    ax, clock = axes
    ax.set_title("A   First matching train pattern", loc="left", fontsize=10, pad=15, fontweight="bold")
    for y, group, label in ((1, "new", "New instruction"), (0, "restoration", "Restoration")):
        start = 0
        for when, color in (("before",teal),("after",rust),("absent",gray)):
            n = counts[group,when]
            if n:
                ax.barh(y,n,left=start,height=.47,color=color)
                ax.text(start+n/2,y,str(n),ha="center",va="center",color="white",fontsize=9,fontweight="bold")
            start += n
    ax.set_yticks([0,1], ["Restoration", "New instruction"])
    ax.set_xlim(0,27); ax.set_ylim(-.62,1.62)
    ax.set_xticks([0,5,10,15,20,25]); ax.set_xlabel("Revisions",fontsize=9)
    handles = [Line2D([],[],marker="s",linestyle="none",color=c,markersize=6,label=l)
               for c,l in [(teal,"Before"),(rust,"After"),(gray,"Unseen")]]
    ax.legend(handles=handles,ncol=3,frameon=False,fontsize=7.7,handlelength=.9,
              columnspacing=.7,loc="lower center",bbox_to_anchor=(.5,-.59))
    clock.set_title("B   First edit to the same train", loc="left", fontsize=10, pad=15, fontweight="bold")
    clock.axvspan(0,1,color="#e4e8e9",zorder=0)
    labels = []
    for idx,r in enumerate(events):
        t=datetime.fromisoformat(r["revision_utc"])
        lower,upper=[(datetime.fromisoformat(r[k])-t).total_seconds()/60
                     for k in ("first_edit_prior_utc","first_edit_revised_utc")]
        y=len(events)-idx-1
        clock.plot([lower,upper],[y,y],color=teal if upper<0 else rust,linewidth=3,
                   marker="|",markersize=8,solid_capstyle="butt")
        labels.append(t.astimezone(ZoneInfo("America/New_York")).strftime("%b %d")+" · "+r["routes"].replace(" ", "/"))
    clock.set_yticks(list(reversed(range(len(events)))),labels); clock.set_xlim(-10,10);clock.set_ylim(-.6,2.6)
    clock.set_xticks([-10,-5,0,5,10]);clock.set_xlabel("Minutes from revision minute start",fontsize=9)
    for item in axes:
        item.spines[["top","left","right"]].set_visible(False)
        item.spines["bottom"].set_color("#9ba0a4")
        item.tick_params(axis="both",labelsize=8,length=0,pad=4)
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=220,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    plot(p.parse_args().output)
