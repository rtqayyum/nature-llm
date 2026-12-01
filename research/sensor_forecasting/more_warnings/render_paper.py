"""Render the editable follow-up paper, including a figure from archived results."""
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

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

COHORTS = ["bristol_may","bristol_june","slough_may","slough_june"]


def figure():
    m = pd.read_csv(HERE/"monthly_metrics.csv").set_index(["arm","development_allowance","cohort"])
    fig, axes = plt.subplots(1,2,figsize=(8.4,2.9))
    fig.subplots_adjust(left=.17,right=.975,bottom=.26,top=.81,wspace=.27)
    palette = [("reference",.25,"Original reference","#737f85","s"),("schedule",.10,"Tighter schedule","#be6a22","^"),
               ("combined_two",.25,"History + live traffic","#126f72","o")]
    y = np.arange(4)
    for ax,metric,label in zip(axes,["recall","false_per_observable_day"],["Slowdowns warned (%)","False alerts per 100 section-days"]):
        for j,(arm,budget,name,color,marker) in enumerate(palette):
            values = [100*m.loc[(arm,budget,r),metric] for r in COHORTS]
            ax.scatter(values,y+(j-1)*.13,label=name,s=36,marker=marker,c=color,edgecolors="white",linewidths=.5,zorder=3)
        ax.set_title(label,loc="left",fontsize=11,fontweight="semibold",pad=8,color="#22373a")
        ax.set_yticks(y,[v.replace("_"," · ").title() for v in COHORTS] if ax==axes[0] else [""]*4)
        ax.set_ylim(3.5,-.5)
        ax.set_xlim(left=-1)
        ax.axhline(1.5,c="#acbcbf",ls=":",lw=.8,zorder=0)
        ax.grid(axis="x",color="#d8e1e2",lw=.65)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#aab8b9")
        ax.tick_params(length=0,pad=4,labelsize=9.25,labelcolor="#30484b")
    axes[1].axvline(25,c="#85523f",ls="--",lw=1)
    axes[1].set_xlim(right=max(28,axes[1].get_xlim()[1]))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False,fontsize=9.5,handletextpad=.25,columnspacing=1.8)
    fig.savefig(HERE/"warning_results.png",dpi=200,facecolor="white")
    plt.close(fig)


def table(block):
    raw = [[v.strip() for v in ln.strip("|").split("|")] for ln in block.splitlines()]
    raw.pop(1)
    n = len(raw[0])
    widths = {4:[.36,.23,.20,.21],5:[.28,.19,.17,.18,.18],6:[.25,.15,.15,.15,.15,.15]}[n]
    head = style("col","ResearchSans-Bold",8.1,10.5,colors.white)
    cell = style("cell","ResearchSans",8.3,10.8)
    num = style("num","ResearchSans",8.3,10.8)
    num.alignment=TA_RIGHT
    material = [[Paragraph(links(v),head if i==0 else cell if j==0 else num) for j,v in enumerate(row)] for i,row in enumerate(raw)]
    t = Table(material,colWidths=[WIDTH*f for f in widths],hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),TEAL),("ROWBACKGROUNDS",(0,1),(-1,-1),
                           [colors.white,colors.HexColor("#F0F5F5")]),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                           ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
                           ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
                           ("LINEBELOW",(0,-1),(-1,-1),.6,RULE)]))
    return t


def render():
    register()
    os.environ.setdefault("SOURCE_DATE_EPOCH",str(int(datetime(2026,12,1,tzinfo=timezone.utc).timestamp())))
    styles = {"title":style("title","ResearchSerif-Bold",24,29),"heading":style("h","ResearchSans-Bold",14,18,TEAL),
              "body":style("body","ResearchSerif",10.3,14.8),"small":style("small","ResearchSans",8.3,11.5,MUTED)}
    pages = (HERE/"manuscript.md").read_text().split("<!-- page -->")
    pdf = canvas.Canvas(str(HERE/"motorway_warning_followup.pdf"),pagesize=(W,H),invariant=1)
    pdf.setTitle("How much advance warning can motorway traffic provide?")
    pdf.setAuthor("Tariq Qayyum's nature-llm forecasting study")
    pdf.setCreator("nature-llm forecasting study")
    pdf.setSubject("Externally tested early warning for sustained motorway slowdowns")
    for page, txt in enumerate(pages,1):
        pdf.setFillColor(TEAL)
        pdf.setFont("ResearchSans-Bold",8.5)
        pdf.drawString(MARGIN,H-34,"TRANSPORT FORECASTING")
        pdf.setFillColor(MUTED)
        pdf.setFont("ResearchSans",8.5)
        pdf.drawRightString(W-MARGIN,H-34,"Motorway warning study   /   1 December 2026")
        pdf.setStrokeColor(RULE)
        pdf.line(MARGIN,H-44,W-MARGIN,H-44)
        flow=[]
        for block in txt.strip().split("\n\n"):
            if block.startswith("# "):
                item,pad=Paragraph(links(block[2:]),styles["title"]),9
            elif block.startswith("## "):
                if flow: flow.append(Spacer(1,4))
                item,pad=Paragraph(links(block[3:]),styles["heading"]),5
            elif block.startswith("|"):
                item,pad=table(block),7
            elif block.startswith("!["):
                item,pad=Image(str(HERE/"warning_results.png"),width=WIDTH,height=WIDTH*2.9/8.4),3
            elif block.startswith(("Figure 1.","Tariq Qayyum","Data and code.")):
                item,pad=Paragraph(links(block),styles["small"]),6
            else:
                item,pad=Paragraph(links(block),styles["body"]),7
            flow.extend([item,Spacer(1,pad)])
        frame=KeepInFrame(WIDTH,H-111,flow,mode="shrink",hAlign="LEFT")
        _,height=frame.wrapOn(pdf,WIDTH,H-111)
        frame.drawOn(pdf,MARGIN,H-57-height)
        pdf.setStrokeColor(RULE)
        pdf.line(MARGIN,40,W-MARGIN,40)
        pdf.setFillColor(MUTED)
        pdf.setFont("ResearchSans",8)
        pdf.drawString(MARGIN,26,"nature-llm   /   Working manuscript")
        pdf.drawRightString(W-MARGIN,26,f"{page} / {len(pages)}")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    figure()
    render()
