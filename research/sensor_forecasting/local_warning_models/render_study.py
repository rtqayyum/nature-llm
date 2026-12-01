"""Make the working paper and a comparison figure from the verified result tables."""
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.platypus import Image, KeepInFrame, Paragraph, Spacer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"more_warnings"))
from render_paper import H,INK,MARGIN,MUTED,RULE,TEAL,W,WIDTH,links,register,style,table


def plot():
    first=pd.read_csv(HERE/"regional_results.csv").query("area=='pooled' and policy=='fixed'").set_index("arm")
    later=pd.read_csv(HERE/"timing"/"regional_results.csv").query("area=='pooled'").set_index("arm")
    chosen=["qwen","logistic","boosted","analog_72_high","analog_72_high_qwen_half","schedule"]
    names=["Qwen alone","Logistic regression","Boosted trees","Numerical analogues","Analogues + Qwen","Local schedule"]
    fig,(a,b)=plt.subplots(1,2,figsize=(9.1,3),gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.18,right=.95,bottom=.23,top=.79,wspace=.66)
    y=np.arange(len(chosen))
    values=[100*first.loc[k,"recall"] for k in chosen]
    cs=["#7d959b","#7d959b","#7d959b","#208178","#155c66","#c1772f"]
    a.barh(y,values,color=cs,height=.52)
    for j,val in enumerate(values):
        label=Decimal(str(val)).quantize(Decimal("0.1"),rounding=ROUND_HALF_UP)
        a.text(val+.6,j,str(label),va="center",fontsize=8,color="#253c40")
    a.set_yticks(y,names)
    a.set_xlim(0,max(values)*1.23)
    a.set_ylim(len(y)-.55,-.55)
    n=int(first.events.iloc[0])
    a.set_title(f"Same times · {n} events",loc="left",fontsize=10.5,weight="bold")
    y=np.arange(3)
    arms=["schedule","analogue","qwen_analogue"]
    st=[100*later.loc["static_"+k,"recall"] for k in arms]
    dy=[100*later.loc["dynamic_"+k,"recall"] for k in arms]
    for j in y:
        b.plot([st[j],dy[j]],[j,j],lw=2,c="#becbc9")
    b.scatter(st,y,marker="s",s=29,facecolors="white",edgecolors="#975d25",label="Fixed time",zorder=2)
    b.scatter(dy,y,marker="o",s=23,c="#177871",label="Adaptive time",zorder=3)
    b.set_yticks(y,["Schedule","Analogues","With Qwen"])
    b.set_ylim(2.5,-.5)
    b.set_xlim(0,max(5,max(st+dy)*1.20))
    n=int(later.events.iloc[0])
    b.set_title(f"Flexible times · {n} events",loc="left",fontsize=10.5,weight="bold")
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.23),frameon=False,ncol=2,fontsize=8,handletextpad=.2,columnspacing=.7)
    for ax in [a,b]:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9badae")
        ax.tick_params(length=0,pad=4,labelsize=8.3,labelcolor="#334a4f")
        ax.set_xlabel("Slowdowns warned (%)",fontsize=8.5,color="#35494f")
        ax.grid(axis="x",color="#dbe4e3",lw=.6)
        ax.set_axisbelow(True)
    fig.savefig(HERE/"comparison.png",dpi=225,facecolor="white",bbox_inches="tight",pad_inches=.10)
    plt.close(fig)


def render():
    register()
    os.environ["SOURCE_DATE_EPOCH"]="1796083200"
    styles={"title":style("tt","ResearchSerif-Bold",24,28.5),"heading":style("hh","ResearchSans-Bold",14,18,TEAL),
            "body":style("bb","ResearchSerif",10.2,14.6),"small":style("ss","ResearchSans",8.3,11.4,MUTED)}
    pages=(HERE/"manuscript.md").read_text().split("<!-- page -->")
    pdf=canvas.Canvas(str(HERE/"motorway_llm_comparison.pdf"),pagesize=(W,H),invariant=1)
    pdf.setTitle("When and where to warn of motorway slowdowns")
    pdf.setAuthor("Tariq Qayyum's nature-llm forecasting study")
    pdf.setCreator("nature-llm forecasting study")
    for i,pg in enumerate(pages,1):
        pdf.setFillColor(TEAL);pdf.setFont("ResearchSans-Bold",8.6)
        pdf.drawString(MARGIN,H-33,"TRANSPORT FORECASTING")
        pdf.setFillColor(MUTED);pdf.setFont("ResearchSans",8.4)
        pdf.drawRightString(W-MARGIN,H-33,"Motorway alerts   /   1 December 2026")
        pdf.setStrokeColor(RULE);pdf.line(MARGIN,H-43,W-MARGIN,H-43)
        flow=[]
        for block in pg.strip().split("\n\n"):
            if block.startswith("# "):
                o,pad=Paragraph(links(block[2:]),styles["title"]),7
            elif block.startswith("## "):
                if flow: flow.append(Spacer(1,3))
                o,pad=Paragraph(links(block[3:]),styles["heading"]),5
            elif block.startswith("|"):
                o,pad=table(block),7
            elif block.startswith("!["):
                o=Image(str(HERE/"comparison.png"))
                ratio=o.imageHeight/o.imageWidth
                o.drawWidth,o.drawHeight=WIDTH,WIDTH*ratio
                pad=4
            elif block.startswith(("Figure 1.","Tariq Qayyum","Data and methods.")):
                o,pad=Paragraph(links(block),styles["small"]),6
            else:
                o,pad=Paragraph(links(block),styles["body"]),7
            flow.extend([o,Spacer(1,pad)])
        f=KeepInFrame(WIDTH,H-111,flow,mode="shrink",hAlign="LEFT")
        _,h=f.wrapOn(pdf,WIDTH,H-111)
        f.drawOn(pdf,MARGIN,H-57-h)
        pdf.setStrokeColor(RULE);pdf.line(MARGIN,40,W-MARGIN,40)
        pdf.setFillColor(MUTED);pdf.setFont("ResearchSans",8)
        pdf.drawString(MARGIN,26,"nature-llm   /   Working manuscript")
        pdf.drawRightString(W-MARGIN,26,f"{i} / {len(pages)}")
        pdf.showPage()
    pdf.save()


if __name__=="__main__":
    plot()
    render()
