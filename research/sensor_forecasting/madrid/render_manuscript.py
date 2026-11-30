"""Render the editable Madrid pilot manuscript with ReportLab."""
import html
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import KeepInFrame, Paragraph, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
W, H = A4
MARGIN = 49
WIDTH = W - 2*MARGIN
INK = colors.HexColor("#192C30")
MUTED = colors.HexColor("#4C6066")
TEAL = colors.HexColor("#146466")
RULE = colors.HexColor("#C5D5D4")
FONTS = Path("/usr/share/fonts/truetype/dejavu")


def register():
    for family, base in [("ResearchSerif","DejaVuSerif"),("ResearchSans","DejaVuSans")]:
        for suffix in ("","-Bold"):
            pdfmetrics.registerFont(TTFont(family+suffix,str(FONTS/(base+suffix+".ttf"))))
        pdfmetrics.registerFontFamily(family,normal=family,bold=family+"-Bold")


def style(name, font, size, leading, color=INK):
    return ParagraphStyle(name,fontName=font,fontSize=size,leading=leading,textColor=color,alignment=TA_LEFT,
                          allowWidows=0,allowOrphans=0)


def links(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)",r'<link color="#146466" href="\2"><u>\1</u></link>',text)


def result_table(block):
    rows = [[v.strip() for v in line.strip().strip("|").split("|")] for line in block.splitlines()]
    rows.pop(1)
    head = style("head","ResearchSans-Bold",8,10,colors.white)
    data = [[Paragraph(links(value),head) for value in rows[0]],*rows[1:]]
    widths = [WIDTH-337,55,78,61,71,72]
    table = Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),TEAL),("FONTNAME",(0,1),(-1,-1),"ResearchSans"),
        ("FONTSIZE",(0,1),(-1,-1),8.45),("TEXTCOLOR",(0,1),(-1,-1),INK),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F2F6F5")]),
        ("ALIGN",(1,1),(-1,-1),"RIGHT"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LINEBELOW",(0,-1),(-1,-1),.65,RULE)]))
    return table


def render():
    register()
    title = style("title","ResearchSerif-Bold",26,31)
    section = style("section","ResearchSans-Bold",15,19,TEAL)
    body = style("body","ResearchSerif",10.3,15)
    small = style("small","ResearchSans",8.25,11.8,MUTED)
    deck = style("deck","ResearchSans",11,16,MUTED)
    pages = (HERE/"manuscript.md").read_text().split("<!-- page -->")
    date = datetime(2026,12,1,tzinfo=timezone.utc)
    os.environ.setdefault("SOURCE_DATE_EPOCH",str(int(date.timestamp())))
    sink = canvas.Canvas(str(HERE/"madrid_sensor_pilot.pdf"),pagesize=A4,invariant=1)
    sink.setTitle("Can more sensors improve congestion warnings on unmonitored roads?")
    sink.setAuthor("nature-llm forecasting study")
    sink.setSubject("Madrid pilot of sensor placement, model capacity and 15-minute high-load warnings")
    sink.setCreator("nature-llm forecasting study")
    for page, content in enumerate(pages,1):
        sink.setFillColor(TEAL)
        sink.setFont("ResearchSans-Bold",8.7)
        sink.drawString(MARGIN,H-33,"ROAD NETWORK FORECASTING")
        sink.setFillColor(MUTED)
        sink.setFont("ResearchSans",8.7)
        sink.drawRightString(W-MARGIN,H-33,"Madrid  /  August 2024")
        sink.setStrokeColor(RULE)
        sink.line(MARGIN,H-43,W-MARGIN,H-43)
        flow = []
        for block in content.strip().split("\n\n"):
            if block.startswith("# "):
                flow.extend([Paragraph(links(block[2:]),title),Spacer(1,9)])
            elif block.startswith("## "):
                if flow:
                    flow.append(Spacer(1,3))
                flow.extend([Paragraph(links(block[3:]),section),Spacer(1,6)])
            elif block.startswith("|"):
                flow.extend([result_table(block),Spacer(1,7)])
            elif re.match(r"\[\d+\] ",block):
                for line in block.splitlines():
                    flow.extend([Paragraph(links(line.strip()),small),Spacer(1,3)])
            elif block.startswith("A Madrid test"):
                flow.extend([Paragraph("<br/>".join(links(x.strip()) for x in block.splitlines()),deck),Spacer(1,10)])
            else:
                chosen = small if block.startswith("FPR is") else body
                flow.extend([Paragraph(links(block),chosen),Spacer(1,8)])
        frame = KeepInFrame(WIDTH,H-108,flow,mode="shrink",hAlign="LEFT")
        _, height = frame.wrapOn(sink,WIDTH,H-108)
        frame.drawOn(sink,MARGIN,H-58-height)
        sink.setStrokeColor(RULE)
        sink.line(MARGIN,39,W-MARGIN,39)
        sink.setFillColor(MUTED)
        sink.setFont("ResearchSans",8)
        sink.drawString(MARGIN,25,"nature-llm forecasting study   •   1 December 2026")
        sink.drawRightString(W-MARGIN,25,f"{page} / {len(pages)}")
        sink.showPage()
    sink.save()


if __name__=="__main__":
    render()
