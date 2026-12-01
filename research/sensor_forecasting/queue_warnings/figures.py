"""Render the external results and development comparison directly from measured tables."""
from datetime import datetime, timezone
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from study_data import EVALUATION, EXTERNAL, HERE

NAVY, TEAL, RED, GOLD, GREY = "#133752", "#087e78", "#af4b39", "#b88221", "#64798a"
PALETTE = [NAVY, TEAL, RED, GOLD, GREY]
BASIC, STRONG, MODEL = "season14_daily", "season56_weekly", "guard_analogue"
LABELS = {BASIC: "14 days · daily", "season14_weekly": "14 days · weekly", "season56_daily": "56 days · daily",
          STRONG: "56 days · weekly", "s2_analogue": "S2 analogue", "s2_qwen": "S2 analogue + Qwen",
          "fixed_analogue": "Analogue at reserved time", MODEL: "Guarded analogue",
          "guard_qwen": "Guarded analogue + Qwen", "guard_logistic": "Guarded logistic", "guard_boosted": "Guarded boosted trees"}
ROWS = [BASIC, "season14_weekly", "season56_daily", STRONG, "fixed_analogue", MODEL, "guard_qwen", "guard_logistic", "guard_boosted"]
KEY = [BASIC, STRONG, MODEL, "guard_boosted"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": NAVY, "axes.edgecolor": "#b8c6cc", "pdf.fonttype": 42})


def render():
    output = HERE / "results_external"
    total = pd.read_csv(output / "totals.csv")
    primary = total.query("quota == 'q250'").set_index("arm")
    region = pd.read_csv(output / "regional.csv").query("quota == 'q250'")
    monthly = pd.read_csv(output / "monthly.csv").query("quota == 'q250'")
    paired = pd.read_csv(output / "paired.csv").set_index(["candidate", "control"])
    issues = pd.read_csv(output / "issued.csv.gz", parse_dates=["local_time"])
    ceiling = pd.read_csv(output / "expanded_ceiling_posthoc.csv")
    dev = pd.read_csv(HERE / "results_development" / "totals.csv").query("quota == 'q250'").set_index("arm")
    cases = int(primary.events.iloc[0])
    workload = int(primary.total_issued.iloc[0])
    regions = list(EXTERNAL)
    stamp = datetime(2026, 12, 1, tzinfo=timezone.utc)
    pdf = PdfPages(HERE / "S4_motorway_warning_study.pdf", metadata={"Title": "Motorway warnings under a fixed budget",
                   "Author": "Tariq Qayyum", "CreationDate": stamp, "ModDate": stamp})
    index = []

    def page(title, subtitle, source, left=.23):
        f = plt.figure(figsize=(10.6, 7.15), facecolor="white")
        number = len(index) + 1
        f.text(.062, .935, "MOTORWAY WARNING STUDY     /     S4 EXTERNAL REPLICATION", color=TEAL, size=10, weight="bold")
        f.text(.062, .857, title, size=22, color=NAVY, weight="bold")
        f.text(.062, .795, subtitle, size=11.2, color=GREY)
        f.text(.062, .059, "National Highways WebTRIS   ·   March–June 2025   ·   Four English corridors", size=9, color=GREY)
        f.text(.94, .059, f"{number:02d}", size=10, color=GREY, ha="right")
        index.append(dict(figure=number, question=title, data=source))
        return f, f.add_axes([left, .205, .925 - left, .507])

    def finish(f, note):
        f.text(.062, .112, textwrap.fill(note, 122), va="top", color=NAVY, size=9.7)
        pdf.savefig(f)
        plt.close(f)

    def bars(ax, vals, labels, colors, fmt):
        pos = np.arange(len(vals))
        ax.barh(pos, vals, color=colors, height=.58)
        ax.set_yticks(pos, labels)
        ax.invert_yaxis()
        right = max(max(vals), 1)
        ax.set_xlim(0, right * 1.2)
        for i, v in enumerate(vals):
            ax.text(v + .018 * right, i, fmt(v), va="center", size=10, color=NAVY)
        ax.xaxis.grid(True, alpha=.18)
        ax.set_axisbelow(True)

    f = plt.figure(figsize=(10.6, 7.15), facecolor="white")
    f.text(.07,.89,"TRAFFIC OPERATIONS     /     RESEARCH REPORT", color=TEAL, weight="bold", size=12)
    f.text(.07,.77,"How many motorway slowdowns\ncan the same warning budget catch?", size=26, color=NAVY, weight="bold", va="top", linespacing=1.24)
    f.text(.07,.57,"A registered historical replication across four new English motorway corridors", color=GREY, size=13)
    f.text(.07,.475, f"{cases:,} observable onsets     ·     {workload:,} warnings per method     ·     15–45 min lead window", color=TEAL, size=14, weight="bold")
    line1 = "".join([f"The 14-day daily schedule caught {primary.loc[BASIC,'hits']:.0f} slowdowns. ",
                     f"The 56-day weekly schedule caught {primary.loc[STRONG,'hits']:.0f}."])
    line2 = f"The guarded traffic analogue caught {primary.loc[MODEL,'hits']:.0f}, and the identically guarded boosted trees caught {primary.loc['guard_boosted','hits']:.0f}."
    f.text(.07,.39, textwrap.fill(line1 + " " + line2, 86), color=NAVY, size=13, va="top", linespacing=1.5)
    f.text(.07,.21, "External period: March–June 2025. Development period: March–June 2026.\nPredictions and warning actions were locked before the external outcomes were scored.", color=GREY, size=11, linespacing=1.5)
    f.text(.07,.08, "Tariq Qayyum · nature-llm research project · 1 December 2026", color=NAVY, size=10)
    pdf.savefig(f)
    plt.close(f)

    f, ax = page("Which methods caught more slowdowns?", f"Distinct observable onsets caught at {workload} issued warnings per method.", "totals.csv", .32)
    vals = primary.loc[ROWS, "hits"].to_numpy()
    bars(ax, vals, [LABELS[a] for a in ROWS], [TEAL if a == STRONG else RED if a == MODEL else NAVY for a in ROWS], lambda v: str(int(v)))
    ax.set_xlabel("Onsets warned 15–45 minutes in advance")
    finish(f, f"Each arm was evaluated against the same {cases} onsets. Baselines used only local history and calendar time at issue.")

    f, ax = page("How certain are the paired differences?", "Absolute change in event recall, with 95% paired corridor-by-week bootstrap intervals.", "paired.csv", .39)
    pairs = [(STRONG, BASIC), ("season56_daily", BASIC), (STRONG, "season56_daily"), (MODEL, STRONG),
             (MODEL, "guard_logistic"), (MODEL, "guard_boosted"), ("guard_qwen", MODEL)]
    names = ["Long weekly vs short daily", "Long vs short · daily", "Weekly vs daily · long",
             "Analogue vs seasonal · weekly", "Analogue vs logistic · guarded", "Analogue vs trees · guarded", "Qwen vs numeric · guarded"]
    ax.axvline(0, color=GREY, lw=1)
    for i, pr in enumerate(pairs):
        v = paired.loc[pr]
        ax.plot([v.lo_pp, v.hi_pp], [i, i], color=NAVY, lw=2)
        ax.scatter(v.delta_pp, i, s=48, color=TEAL if i < 3 else RED, zorder=3)
    ax.set_yticks(range(len(names)), names); ax.invert_yaxis(); ax.set_xlabel("Recall difference (percentage points)")
    finish(f, "Intervals hold the four corridors fixed. Whole weeks and short end-of-month blocks were resampled separately within each corridor.")

    f, ax = page("Does the result travel across corridors?", "Regional event recall at the primary allowance.", "regional.csv", .12)
    xs = np.arange(len(regions))
    for k, a in enumerate(KEY):
        v = region[region.arm == a].set_index("area").loc[regions]
        ax.bar(xs + (k - 1.5) * .19, 100 * v.recall, width=.175, color=PALETTE[k], label=LABELS[a])
    ax.set_xticks(xs, [a.title() for a in regions]); ax.set_ylabel("Observable onsets warned (%)")
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(.5,1.16))
    finish(f, "Regional denominators vary. Each corridor contains six directional five-kilometre sections.")

    f, ax = page("Where did the weekly plan gain or lose?", "Each cell is the number of additional onsets warned by the 56-day weekly plan over the 14-day daily plan.", "monthly.csv", .20)
    m = monthly.pivot(index=["area","month"],columns="arm",values="hits")
    diff = (m[STRONG] - m[BASIC]).unstack().loc[regions, list(EVALUATION)].to_numpy()
    mx = max(1, np.abs(diff).max())
    ax.imshow(diff, cmap="BrBG", vmin=-mx, vmax=mx, aspect="auto")
    for (i,j), x in np.ndenumerate(diff):
        ax.text(j,i,f"{int(x):+d}", ha="center", va="center", weight="bold", color="white" if abs(x) > .67 * mx else NAVY)
    ax.set_xticks(range(4), [m.title() for m in EVALUATION]); ax.set_yticks(range(4), [a.title() for a in regions])
    finish(f, "Positive cells represent additional distinct slowdowns warned at equal workload. Zero indicates equal counts.")

    f, ax = page("Which change mattered in each sample?", "The same 2 × 2 comparison on development and external roads.", "totals.csv; ../results_development/totals.csv", .13)
    for arm, style, colour in [("daily", "-", NAVY), ("weekly", "--", TEAL)]:
        for k, (data, x0) in enumerate([(dev, 0), (primary, 3)]):
            vals = [100 * data.loc[f"season{d}_{arm}", "recall"] for d in (14, 56)]
            ax.plot([x0, x0+1], vals, linestyle=style, linewidth=2.6, marker="o", color=colour, label=arm.title() + " allowance" if k == 0 else None)
    ax.set_xticks([0,1,3,4], ["14 days","56 days","14 days","56 days"])
    ax.set_xlim(-.4,4.4); ax.set_ylabel("Observable onsets warned (%)")
    ax.text(.12,.69,"Development 2026",transform=ax.transAxes,size=10,color=GREY); ax.text(.69,.22,"External 2025",transform=ax.transAxes,size=10,color=GREY)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(.5,.53), fontsize=9)
    finish(f, "Both histories ended immediately before the first forecast month. The development roads had already been studied in S3.")

    f, ax = page("What changes with the warning budget?", "All four policies received the same warning count within a budget.", "totals.csv", .13)
    for k, a in enumerate(KEY):
        g = total[total.arm == a].set_index("quota").loc[["q125","q250","q500"]]
        ax.plot(g.total_issued, 100 * g.recall, color=PALETTE[k], marker=["o","s","^","D"][k], lw=2, label=LABELS[a])
    ax.set_xlabel("Warnings issued across four corridors"); ax.set_ylabel("Observable onsets warned (%)")
    ax.legend(frameon=False, ncol=2, fontsize=9); ax.grid(axis="y", alpha=.2)
    finish(f, "The middle allowance was registered as primary. The half and double allowances describe operating sensitivity.")

    f, ax = page("Did the methods catch the same events?", "Gains are newly warned onsets. Losses are onsets warned only by the comparator.", "paired.csv", .35)
    picks = [pairs[i] for i in (0,2,3,4,5,6)]
    yy = np.arange(len(picks))
    gains = [paired.loc[q, "gained"] for q in picks]; loses = [paired.loc[q, "lost"] for q in picks]
    ax.barh(yy, gains, color=TEAL, height=.52, label="Gained")
    ax.barh(yy, -np.asarray(loses), color=RED, height=.52, label="Lost")
    for i,(g,l) in enumerate(zip(gains,loses)):
        ax.annotate(str(int(g)),(g,i),xytext=(4,0),textcoords="offset points",va="center",size=9)
        ax.annotate(str(int(l)),(-l,i),xytext=(-4,0),textcoords="offset points",va="center",ha="right",size=9)
    scale=max(gains+loses+[1]); ax.set_xlim(-scale*1.24,scale*1.24)
    ax.set_yticks(yy,[names[i] for i in (0,2,3,4,5,6)]); ax.invert_yaxis()
    ax.axvline(0,color=GREY,lw=1); ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,1.16))
    ax.set_xlabel("Distinct events")
    finish(f, "Event identities include corridor, month, section, onset order and onset quarter; simultaneous onsets remain distinct.")

    f, ax = page("What burden did operators take on?", f"All {workload} issued alerts were retained for each arm.", "totals.csv", .30)
    methods = [BASIC, STRONG, MODEL, "guard_qwen", "guard_logistic", "guard_boosted"]
    left = np.zeros(len(methods))
    for name, label, col in [("hits","Hit",TEAL),("false_alerts","Verified false",GREY),("unverified","Unverified",GOLD)]:
        v = primary.loc[methods,name].to_numpy(); ax.barh(range(len(methods)),v,left=left,color=col,height=.55,label=label); left+=v
    ax.set_yticks(range(len(methods)),[LABELS[a] for a in methods]); ax.invert_yaxis(); ax.set_xlabel("Issued warnings")
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.17),fontsize=9)
    finish(f, "A missing verification window is retained in the workload; only verified hits and false alerts enter verified precision.")

    f, ax = page("How much warning time did operators get?", "Counts of correctly warned onsets by advance time, at the registered allowance.", "totals.csv", .30)
    left=np.zeros(len(methods))
    for t,col in zip((15,30,45),(NAVY,TEAL,GOLD)):
        v=primary.loc[methods,"lead"+str(t)].to_numpy();ax.barh(range(len(methods)),v,left=left,color=col,height=.55,label=f"{t} minutes");left+=v
    ax.set_yticks(range(len(methods)),[LABELS[a] for a in methods]);ax.invert_yaxis();ax.set_xlabel("Correct warnings")
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.17),fontsize=9)
    finish(f, "A correct warning predicts the onset one, two or three 15-minute quarters ahead.")

    f, ax = page("How did weekly scheduling spend the alerts?", "Issued warnings by local weekday across the four corridors.", "issued.csv.gz", .13)
    x=np.arange(7)
    for k,a in enumerate([BASIC,STRONG,MODEL]):
        counts=issues.loc[issues.arm==a,"local_time"].dt.dayofweek.value_counts().reindex(x,fill_value=0)
        ax.bar(x+(k-1)*.245,counts,width=.225,color=PALETTE[k],label=LABELS[a])
    ax.set_xticks(x,["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]);ax.set_ylabel("Issued warnings")
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.17),fontsize=9)
    finish(f, "Calendar information for each block was available in advance. Weekly allocations were capped at three alerts per corridor-day.")

    f, ax = page("How often did a live model move a warning?", "Minutes from the calendar reservation to the actual alert; totals at each offset.", "issued.csv.gz", .14)
    ix=np.arange(-45,46,15)
    for k,a in enumerate([MODEL,"guard_qwen","guard_logistic","guard_boosted"]):
        g=issues[issues.arm==a]; counts=((g.issue_slot-g.reserved_slot)*15).value_counts().reindex(ix,fill_value=0)
        ax.plot(ix,counts, marker=["o","s","^","D"][k], color=PALETTE[k], label=LABELS[a],lw=1.8)
    ax.set_xticks(ix);ax.set_xlabel("Alert offset from reservation (minutes)");ax.set_ylabel("Issued warnings")
    ax.set_yscale("symlog",linthresh=1);ax.set_yticks([0,1,5,20,100,500],[0,1,5,20,100,500])
    ax.legend(frameon=False,ncol=2,fontsize=9)
    finish(f, "Negative offsets are earlier. The vertical scale is logarithmic above one alert so moved warnings remain visible.")

    f, ax = page("How much does the timing constraint matter?", "Observed hits and ceilings computed with advance knowledge of outcomes.", "expanded_ceiling_posthoc.csv", .34)
    vals = ceiling[["seasonal_hits","guard_hits","perfect_section_fixed_times","perfect_section_and_bounded_time","perfect_section_and_full_weekly_clock"]].sum().to_numpy()
    bars(ax, vals, ["Seasonal plan","Guarded analogue","Perfect section at fixed time","Perfect section and ±45 min","Perfect section and full week"], [NAVY,TEAL,GREY,GOLD,RED], lambda v:str(int(v)))
    ax.set_xlabel("Distinct onsets caught")
    finish(f, "The three hindsight ceilings use future outcomes. The full-week ceiling was added after scoring and preserves weekly workload, daily capacity and cooldown.")
    f, ax = page("Could forecasts spend alerts anywhere in the week?", "Exploratory causal replay after the external results were known. Each model issued the same 728 alerts.", "full_clock_totals.csv", .31)
    flexible = pd.read_csv(output / "full_clock_totals.csv").set_index("arm")
    order = ["calendar", "logistic", "boosted", "analogue", "qwen"]
    names = ["Seasonal calendar", "Logistic regression", "Boosted trees", "Numerical analogue", "Analogue + Qwen"]
    vals = flexible.loc[order, "hits"].to_numpy()
    bars(ax, vals, names, [NAVY, GREY, GREY, TEAL, RED], lambda v:str(int(v)))
    ax.set_xlabel("Observable onsets warned, of 160")
    finish(f, "The analogue gained three events and lost two against the same full-week calendar policy. The Qwen correction caught the same eight events as the numeric analogue.")
    pdf.close()
    pd.DataFrame(index).to_csv(HERE / "figure_index.csv",index=False)


if __name__ == "__main__":
    render()
