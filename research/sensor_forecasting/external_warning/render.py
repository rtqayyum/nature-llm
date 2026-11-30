"""Build the working manuscript and its vector figure from the archived metrics and editable text."""
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.pdfgen import canvas
from reportlab.platypus import Image, KeepInFrame, Paragraph, Spacer, Table, TableStyle

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"madrid"))
from render_manuscript import H,INK,MARGIN,MUTED,RULE,TEAL,W,WIDTH,links,register,style

ARMS=["reference","extra","placement","larger","logistic","calendar"]
NAMES=["Reference","Extra sensors","Other placement","Larger model","Logistic regression","Time of week"]


def figure():
    ext=pd.read_csv(HERE/"external_metrics.csv").set_index("arm").loc[ARMS]
    dev=pd.read_csv(HERE/"development_operating_points.csv").set_index("arm").loc[ARMS]
    fig,(left,right)=plt.subplots(1,2,figsize=(8.25,2.55),gridspec_kw={"width_ratios":[1.12,1]})
    fig.subplots_adjust(left=.17,right=.97,top=.84,bottom=.22,wspace=.14)
    y=np.arange(len(ARMS))
    for ax in (left,right):
        ax.set_ylim(len(ARMS)-.48,-.52)
        ax.grid(axis="x",color="#d6e0e0",linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#8da19e")
        ax.tick_params(length=0,labelsize=8.4,labelcolor="#253d40",pad=4)
    a=100*dev.recall.to_numpy();b=100*ext.recall.to_numpy()
    for i in y:
        left.plot([a[i],b[i]],[i,i],lw=1.45,color="#a7b8ba")
    left.scatter(a,y,s=29,facecolors="white",edgecolors="#485a60",zorder=3,linewidth=1.1,
                 label="Development")
    left.scatter(b,y,s=25,facecolors="#177475",edgecolors="#177475",zorder=4,label="Slough")
    left.set_yticks(y,NAMES)
    left.set_xlim(-.13,5.1);left.set_xticks(range(6))
    left.set_title("Episodes warned (%)",loc="left",fontsize=10.4,fontweight="semibold",pad=8)
    left.legend(loc="lower left",bbox_to_anchor=(-.02,-.38),frameon=False,fontsize=8.5,ncol=2,
                handletextpad=.3,columnspacing=1.1)
    right.set_yticks(y,[""]*len(y))
    right.set_xlim(-.6,27);right.set_xticks([0,5,10,15,20,25])
    for i,v in enumerate(100*ext.false_alerts_per_day):
        right.plot([0,v],[i,i],color="#97c4bb",lw=4,solid_capstyle="round")
        right.plot(v,i,"o",color="#177475",markersize=4.4,zorder=3)
    right.axvline(25,linestyle=(0,(3,2)),c="#8b513e",lw=1.1)
    right.set_title("False alerts per 100 section-days",loc="left",fontsize=10.2,fontweight="semibold",pad=8)
    right.text(.99,-.23,"Dashed line = allowance",transform=right.transAxes,ha="right",va="top",fontsize=8.4,color="#624535")
    fig.savefig(HERE/"warning_tradeoff.png",dpi=220,facecolor="white")
    fig.savefig(HERE/"warning_tradeoff.pdf",facecolor="white",metadata={"Title":"Observed recall and false-alert burden"})
    plt.close(fig)


def table(block):
    values=[[v.strip() for v in line.strip().strip("|").split("|")] for line in block.splitlines()]
    values.pop(1)
    n=len(values[0])
    widths=[135,106,88,WIDTH-329] if n==4 else [162,61,65,59,WIDTH-347]
    head=style("thead","ResearchSans-Bold",8.15,10.6,colors.white)
    body=style("tcell","ResearchSans",8.15,10.6,INK)
    num=style("tnum","ResearchSans",8.15,10.6,INK);num.alignment=TA_RIGHT
    data=[[Paragraph(links(v),head) for v in values[0]]]
    for row in values[1:]:
        data.append([Paragraph(links(v),body if j==0 or (n==4 and j==3) else num) for j,v in enumerate(row)])
    t=Table(data,colWidths=widths,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),TEAL),("ROWBACKGROUNDS",(0,1),(-1,-1),
                            [colors.white,colors.HexColor("#F1F6F5")]),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                            ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
                            ("TOPPADDING",(0,0),(-1,-1),4.5),("BOTTOMPADDING",(0,0),(-1,-1),4.5),
                            ("LINEBELOW",(0,-1),(-1,-1),.65,RULE)]))
    return t


def manuscript():
    register()
    title=style("title","ResearchSerif-Bold",25,30)
    section=style("section","ResearchSans-Bold",14.5,18.4,TEAL)
    text=style("body","ResearchSerif",10.15,14.5)
    small=style("small","ResearchSans",8.4,11.6,MUTED)
    subtitle=style("subtitle","ResearchSans",12,16.1,MUTED)
    pages=(HERE/"manuscript.md").read_text().split("<!-- page -->")
    sink=canvas.Canvas(str(HERE/"motorway_warning_study.pdf"),pagesize=(W,H),invariant=1)
    sink.setTitle("Can a motorway warning strategy transfer to a new region?")
    sink.setAuthor("nature-llm forecasting study")
    sink.setCreator("nature-llm forecasting study")
    sink.setSubject("Independent regional test of advance motorway slowdown warnings")
    for i,pg in enumerate(pages,1):
        sink.setFillColor(TEAL);sink.setFont("ResearchSans-Bold",8.6)
        sink.drawString(MARGIN,H-33,"MOTORWAY SLOWDOWN WARNINGS")
        sink.setFillColor(MUTED);sink.setFont("ResearchSans",8.6)
        sink.drawRightString(W-MARGIN,H-33,"Three development regions   /   One external test")
        sink.setStrokeColor(RULE);sink.line(MARGIN,H-43,W-MARGIN,H-43)
        flow=[]
        for block in pg.strip().split("\n\n"):
            if block.startswith("# "):
                obj=Paragraph(links(block[2:]),title);pad=6
            elif block.startswith("## "):
                if flow:flow.append(Spacer(1,3))
                obj=Paragraph(links(block[3:]),section);pad=5
            elif block.startswith("An external test of"):
                obj=Paragraph(links(block),subtitle);pad=3
            elif block.startswith("Tariq Qayyum"):
                obj=Paragraph(links(block),small);pad=10
            elif block.startswith("|"):
                obj=table(block);pad=7
            elif block.startswith("!["):
                obj=Image(str(HERE/"warning_tradeoff.png"),width=WIDTH,height=WIDTH*2.55/8.25);pad=4
            elif block.startswith("Figure 1.") or re.match(r"\[\d+\] ",block):
                obj=Paragraph(links(block),small);pad=2.5
            else:
                obj=Paragraph(links(block),text);pad=7
            flow.extend([obj,Spacer(1,pad)])
        frame=KeepInFrame(WIDTH,H-109,flow,mode="shrink",hAlign="LEFT")
        _,height=frame.wrapOn(sink,WIDTH,H-109)
        frame.drawOn(sink,MARGIN,H-57-height)
        sink.setStrokeColor(RULE);sink.line(MARGIN,39,W-MARGIN,39)
        sink.setFillColor(MUTED);sink.setFont("ResearchSans",8)
        sink.drawString(MARGIN,25,"nature-llm forecasting study   •   1 December 2026")
        sink.drawRightString(W-MARGIN,25,f"{i} / {len(pages)}")
        sink.showPage()
    sink.save()


if __name__=="__main__":
    os.environ.setdefault("SOURCE_DATE_EPOCH",str(int(datetime(2026,12,1,tzinfo=timezone.utc).timestamp())))
    figure()
    manuscript()
