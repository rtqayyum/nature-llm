"""Render the written development paper with its audit figures and a caption for every panel."""
from pathlib import Path
from html import escape
import re,pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image,KeepTogether
from PIL import Image as PIL
from acquire import ROOT
W,H=A4
styles={name:ParagraphStyle(name,fontName=face,fontSize=size,leading=lead,textColor=colors.HexColor(col),spaceAfter=gap) for name,face,size,lead,col,gap in [
 ('title','Helvetica-Bold',23,26,'#173943',13),('h2','Helvetica-Bold',15,19,'#175963',8),('h3','Helvetica-Bold',11,14,'#173943',5),('text','Helvetica',10,14,'#263943',8),('small','Helvetica',9,12,'#405663',8),('cell','Helvetica',8,10,'#263943',0),('header','Helvetica-Bold',8,10,'#ffffff',0)]}
def para(s,st='text'):
 return Paragraph(escape(s).replace('≥','&gt;=').replace('≤','&lt;=').replace('×',' x ').replace('→','to'),styles[st])
def assemble():
 out=ROOT/'Motorway_Incident_Message_Study.pdf';doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=45,rightMargin=45,topMargin=45,bottomMargin=44,title='Can official incident messages warn of motorway slowdowns?',author='Motorway incident-message forecasting study')
 story=[];rows=[]
 def flush_table():
  if not rows:return
  data=[[para(x,'header' if i==0 else 'cell') for x in row] for i,row in enumerate(rows)];n=len(rows[0]);widths=[(W-90)*.36]+[(W-90)*.64/(n-1)]*(n-1) if n>=4 else [(W-90)/n]*n
  t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),'#175963'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#edf4f3')]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
  story.extend([t,Spacer(1,9)]);rows.clear()
 for line in (ROOT/'MANUSCRIPT.md').read_text().splitlines():
  if line.startswith('|'):
   if not re.match(r'^\|[ |:\-]+$',line):rows.append([s.strip() for s in line.strip('|').split('|')])
   continue
  flush_table()
  if not line:continue
  if line.startswith('<!-- page -->'):story.append(PageBreak());continue
  if line.startswith('# '):story.append(para(line[2:],'title'));continue
  if line.startswith('## '):story.append(para(line[3:],'h2'));continue
  if line.startswith('### '):story.append(para(line[4:],'h3'));continue
  story.append(para(line))
 flush_table()
 cap=pd.read_csv(ROOT/'figures'/'captions.csv')
 for i,r in cap.iterrows():
  if i%2==0:
   story.append(PageBreak());story.append(para('Evidence figures','h2'))
  path=ROOT/'figures'/(r.figure+'.png')
  with PIL.open(path) as im:ratio=im.width/im.height
  w=min(W-92,235*ratio)
  block=[Image(str(path),width=w,height=w/ratio),Spacer(1,4),para(f'Figure {i+1}. {r.caption}','small')]
  story.append(KeepTogether(block));story.append(Spacer(1,7))
 def footer(canv,doc):
  canv.setFont('Helvetica',8);canv.setFillColor(colors.HexColor('#627983'));canv.drawString(45,24,'MOTORWAY INCIDENT-MESSAGE STUDY   /   DEVELOPMENT REPORT');canv.drawRightString(W-45,24,str(doc.page))
 doc.build(story,onFirstPage=footer,onLaterPages=footer)
if __name__=='__main__':assemble()
