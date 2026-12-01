"""Typeset the manuscript and include all fourteen vector result figures."""
import argparse
import html
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import KeepInFrame, Paragraph, Spacer, Table, TableStyle

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"madrid"))
from render_manuscript import register

W,H=684,468
LEFT=48
WIDTH=W-2*LEFT
TEAL=colors.HexColor("#106b68")
INK=colors.HexColor("#20343a")
MUTED=colors.HexColor("#50656b")
LINE=colors.HexColor("#c9d8d8")


def markup(txt):
    parts=[]
    last=0
    for m in re.finditer(r"\[([^]]+)\]\((https?://[^ )]+)\)",txt):
        parts.append(html.escape(txt[last:m.start()]))
        parts.append('<link href="'+html.escape(m[2],quote=True)+'" color="#126f70"><u>'+html.escape(m[1])+'</u></link>')
        last=m.end()
    parts.append(html.escape(txt[last:]))
    return "".join(parts)


def text_pages(out):
    register()
    intro=out/"manuscript_pages.pdf"
    pdf=canvas.Canvas(str(intro),pagesize=(W,H),invariant=True)
    normal=ParagraphStyle("normal",fontName="ResearchSerif",fontSize=11.3,leading=15.8,textColor=INK)
    heading=ParagraphStyle("heading",fontName="ResearchSans-Bold",fontSize=17,leading=21,textColor=TEAL)
    title=ParagraphStyle("title",fontName="ResearchSerif-Bold",fontSize=26,leading=31,textColor=INK)
    small=ParagraphStyle("small",fontName="ResearchSans",fontSize=9,leading=13,textColor=MUTED)
    pages=(HERE/"manuscript.md").read_text().split("<!-- page -->")
    for number,pg in enumerate(pages,1):
        pdf.setFont("ResearchSans-Bold",9)
        pdf.setFillColor(TEAL);pdf.drawString(LEFT,H-26,"TRANSPORT FORECASTING")
        pdf.setFont("ResearchSans",9);pdf.setFillColor(MUTED);pdf.drawRightString(W-LEFT,H-26,"S3  /  Advance roadworks notices")
        pdf.setStrokeColor(LINE);pdf.line(LEFT,H-34,W-LEFT,H-34)
        flow=[]
        for block in pg.strip().split("\n\n"):
            if block.startswith("|"):
                rows=[[c.strip() for c in line.strip("|").split("|")] for line in block.splitlines()]
                rows=rows[:1]+rows[2:]
                tbl=Table(rows,colWidths=[WIDTH*.394,WIDTH*.166,WIDTH*.12,WIDTH*.16,WIDTH*.16])
                tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),TEAL),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                         ("FONTNAME",(0,0),(-1,0),"ResearchSans-Bold"),("FONTNAME",(0,1),(-1,-1),"ResearchSans"),
                         ("FONTSIZE",(0,0),(-1,-1),10),("ALIGN",(1,0),(-1,-1),"RIGHT"),
                         ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#eef4f3")]),
                         ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
                         ("LINEBELOW",(0,-1),(-1,-1),.45,LINE)]))
                flow.append(tbl);continue
            if block.startswith("# "):
                content,font=block[2:],title
            elif block.startswith("## "):
                content,font=block[3:],heading
            else:
                content=block
                font=small if block.startswith(("Tariq Qayyum","[Study design")) else normal
            flow.extend([Paragraph(markup(content),font),Spacer(1,6.5)])
        frame=KeepInFrame(WIDTH,H-91,flow,mode="shrink",hAlign="LEFT")
        _,height=frame.wrapOn(pdf,WIDTH,H-91)
        frame.drawOn(pdf,LEFT,H-47-height)
        pdf.setStrokeColor(LINE);pdf.line(LEFT,26,W-LEFT,26)
        pdf.setFillColor(MUTED);pdf.setFont("ResearchSans",8)
        pdf.drawString(LEFT,15,"nature-llm   /   Working manuscript   /   1 December 2026")
        pdf.drawRightString(W-LEFT,15,f"STUDY TEXT  {number}/{len(pages)}")
        pdf.showPage()
    pdf.save()
    return intro


def render(figures,out):
    intro=text_pages(out)
    writer=PdfWriter()
    writer.append(str(intro),outline_item="Study findings and design")
    index=json.loads((figures/"captions.json").read_text())
    for figure in index:
        file=figures/(figure["stem"]+".pdf")
        assert len(PdfReader(str(file)).pages)==1
        writer.append(str(file),outline_item=f"Figure {figure['number']}. {figure['title']}")
    writer.add_metadata({"/Title":"Can advance roadworks notices improve motorway warnings?",
                         "/Author":"Tariq Qayyum’s nature-llm forecasting study","/Subject":"S3 matched-workload experiments"})
    with (HERE/"S3_motorway_results.pdf").open("wb") as stream:
        writer.write(stream)
    assert len(PdfReader(HERE/"S3_motorway_results.pdf").pages)==4+len(index)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("figure_dir",type=Path)
    ap.add_argument("working_dir",type=Path)
    a=ap.parse_args();a.working_dir.mkdir(exist_ok=True,parents=True)
    render(a.figure_dir,a.working_dir)
