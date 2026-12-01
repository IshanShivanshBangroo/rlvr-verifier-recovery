#!/usr/bin/env python3
"""Render the research manuscript as a readable single-column academic paper."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, html, json, re, shutil
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, KeepTogether, Table, TableStyle, Image, HRFlowable
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4

ROOT=Path(__file__).resolve().parents[2]
FONTS=Path('/usr/share/fonts/truetype/dejavu')
for name,fn in [('Paper','DejaVuSerif.ttf'),('PaperBold','DejaVuSerif-Bold.ttf'),('PaperItalic','DejaVuSerif-Italic.ttf'),('PaperMono','DejaVuSansMono.ttf'),('PaperSans','DejaVuSans.ttf'),('PaperSansBold','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTS/fn)))
pdfmetrics.registerFontFamily('Paper',normal='Paper',bold='PaperBold',italic='PaperItalic',boldItalic='PaperBold')
INK=colors.HexColor('#17212B'); MUTED=colors.HexColor('#53616D'); ACCENT=colors.HexColor('#22576A'); LINE=colors.HexColor('#D6DEE3'); TINT=colors.HexColor('#F4F7F9')
PAGE_W,PAGE_H=A4;MARGIN=47;WIDTH=PAGE_W-2*MARGIN
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='PaperTitle',fontName='PaperBold',fontSize=19,leading=24,textColor=INK,spaceAfter=14))
styles.add(ParagraphStyle(name='PaperH2',fontName='PaperBold',fontSize=13.5,leading=18,textColor=INK,spaceBefore=16,spaceAfter=8,keepWithNext=True))
styles.add(ParagraphStyle(name='PaperH3',fontName='PaperBold',fontSize=11.4,leading=15.3,textColor=INK,spaceBefore=12,spaceAfter=7,keepWithNext=True))
styles.add(ParagraphStyle(name='PaperBody',fontName='Paper',fontSize=10.5,leading=14.4,textColor=INK,spaceAfter=8,splitLongWords=True,allowWidows=0,allowOrphans=0))
styles.add(ParagraphStyle(name='PaperSmall',parent=styles['PaperBody'],fontSize=9,leading=12.3,textColor=MUTED,spaceAfter=8))
styles.add(ParagraphStyle(name='PaperCaption',parent=styles['PaperBody'],fontSize=9.2,leading=12.5,spaceAfter=10))
styles.add(ParagraphStyle(name='PaperTableCaption',parent=styles['PaperCaption'],keepWithNext=True))
styles.add(ParagraphStyle(name='PaperCell',fontName='PaperSans',fontSize=8.6,leading=11.7,textColor=INK,spaceAfter=0,splitLongWords=True))
styles.add(ParagraphStyle(name='PaperCellHead',parent=styles['PaperCell'],fontName='PaperSansBold',textColor=colors.white))
styles.add(ParagraphStyle(name='PaperBullet',parent=styles['PaperBody'],leftIndent=14,firstLineIndent=-12,spaceAfter=7))
styles.add(ParagraphStyle(name='PaperCode',fontName='PaperMono',fontSize=8.4,leading=12,textColor=INK,spaceAfter=9,backColor=TINT,borderPadding=6,splitLongWords=True))
styles.add(ParagraphStyle(name='PaperRef',parent=styles['PaperBody'],fontSize=9.3,leading=12.4,spaceAfter=8))
styles.add(ParagraphStyle(name='PaperAppendix',parent=styles['PaperBody'],fontSize=9.6,leading=13,spaceAfter=7))


def inline(s):
    s=s.replace('\u2011','-').replace('\u2013','-').replace('\u2014','; ')
    chunks=[]
    def protect(pattern,fn,text):
        def sub(m):chunks.append(fn(m));return f'ZZZSAFE{len(chunks)-1}ZZZ'
        return re.sub(pattern,sub,text)
    s=protect(r'`([^`]+)`',lambda m:f'<font name="PaperMono" size="8.5">{html.escape(m[1])}</font>',s)
    s=protect(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:f'<link href="{html.escape(m[2],quote=True)}" color="#22576A">{html.escape(m[1])}</link>',s)
    s=protect(r'https?://[^\s<>]+',lambda m:f'<link href="{html.escape(m[0],quote=True)}" color="#22576A">{html.escape(m[0])}</link>',s)
    s=html.escape(s)
    s=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',s)
    s=re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)',r'<i>\1</i>',s)
    for i,c in enumerate(chunks):s=s.replace(f'ZZZSAFE{i}ZZZ',c)
    return s


def table_flow(lines):
    rows=[[x.strip() for x in line.strip().strip('|').split('|')] for line in lines]
    rows=[r for r in rows if not all(re.match(r'^:?-{2,}:?$',x) for x in r)]
    n=max(map(len,rows));rows=[r+['']*(n-len(r)) for r in rows];head=' '.join(rows[0]).lower()
    if 'enrolled identifier' in head:ratios=[.60,.18,.22]
    elif 'model implementation' in head and n==5:ratios=[.34,.10,.12,.30,.14]
    elif 'implementation and question' in head and n==5:ratios=[.30,.27,.15,.15,.13]
    elif 'implementation and setting' in head and n==5:ratios=[.34,.165,.165,.165,.165]
    elif n==2:ratios=[.60,.40]
    elif n==3:ratios=[.48,.26,.26]
    elif n==4:ratios=[.37,.21,.21,.21]
    elif 'addition counts' in head and n==5:ratios=[.20,.27,.13,.27,.13]
    elif 'seed and branch' in head and n==5:ratios=[.28,.16,.13,.20,.23]
    elif n==5:ratios=[.09,.30,.20,.16,.25]
    elif n==6:ratios=[.30,.14,.14,.14,.14,.14]
    elif n==7:ratios=[.28]+[.12]*6
    else:ratios=[1/n]*n
    data=[[Paragraph(inline(x),styles['PaperCellHead' if i==0 else 'PaperCell']) for x in row] for i,row in enumerate(rows)]
    t=Table(data,colWidths=[WIDTH*x for x in ratios],repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),INK),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.6,INK),('LINEBELOW',(0,1),(-1,-1),.35,LINE),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,TINT])]))
    return [t,Spacer(1,10)]


def page(canvas,doc):
    canvas.saveState();canvas.setStrokeColor(LINE);canvas.setLineWidth(.5)
    canvas.line(MARGIN,PAGE_H-30,PAGE_W-MARGIN,PAGE_H-30)
    canvas.setFont('PaperSans',7.3);canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN,PAGE_H-23,'Numerical verifier faults | Training and inference evidence')
    canvas.drawRightString(PAGE_W-MARGIN,PAGE_H-23,'Ishan Shivansh Bangroo')
    canvas.line(MARGIN,30,PAGE_W-MARGIN,30)
    canvas.drawString(MARGIN,19,'IST 597-002 | 1 December 2026')
    canvas.drawRightString(PAGE_W-MARGIN,19,str(doc.page));canvas.restoreState()


def render(source,out,preview=False):
    raw=source.read_text();lines=raw.splitlines();story=[];i=0;figures=[];section='';title=''
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line=='<!-- pagebreak -->':story.append(PageBreak());i+=1;continue
        if line.startswith('<!--'):i+=1;continue
        if line.startswith('|'):
            block=[]
            while i<len(lines) and lines[i].strip().startswith('|'):block.append(lines[i]);i+=1
            story.extend(table_flow(block));continue
        if line.startswith('```'):
            block=[];i+=1
            while i<len(lines) and not lines[i].strip().startswith('```'):block.append(lines[i]);i+=1
            story.append(Paragraph('<br/>'.join(html.escape(x).replace(' ','&#160;') for x in block),styles['PaperCode']));i+=1;continue
        m=re.match(r'^!\[([^]]*)\]\(([^)]+)\)$',line)
        if m:
            p=Path(m[2]);p=p if p.is_absolute() else (source.parent/p).resolve()
            if not p.exists():
                if preview:story.append(Paragraph('Figure pending in working preview.',styles['PaperSmall']));i+=1;continue
                raise FileNotFoundError(p)
            with PILImage.open(p) as im:w,h=im.size
            fw=WIDTH;fh=fw*h/w
            if fh>570:fw*=570/fh;fh=570
            figure=Image(str(p),width=fw,height=fh,hAlign='CENTER')
            caption=Paragraph(inline(m[1]),styles['PaperCaption']) if m[1] else Spacer(1,2)
            story.append(KeepTogether([figure,Spacer(1,5),caption]));story.append(Spacer(1,6));figures.append((m[2],p));i+=1;continue
        m=re.match(r'^(#{1,3})\s+(.+)$',line)
        if m:
            level=len(m[1]);text=m[2]
            if level==1:title=text
            if level==2:
                section=text
                if text.startswith('4 Results'):story.append(PageBreak())
            kind={1:'PaperTitle',2:'PaperH2',3:'PaperH3'}[level]
            story.append(Paragraph(inline(text),styles[kind]));i+=1;continue
        if line in ['---','***']:
            story.append(HRFlowable(width=WIDTH,thickness=.5,color=LINE,spaceBefore=7,spaceAfter=9));i+=1;continue
        m=re.match(r'^(?:([-*])|([0-9]+)\.)\s+(.+)$',line)
        if m:
            prefix='\u2022' if m[1] else m[2]+'.';story.append(Paragraph(prefix+' '+inline(m[3]),styles['PaperBullet']));i+=1;continue
        block=[line];linebreak=lines[i].endswith('  ');i+=1
        while i<len(lines) and lines[i].strip() and not re.match(r'^(#|\||!\[|```|<!--|[-*] |[0-9]+\. )',lines[i].strip()):
            block.append(lines[i].strip());linebreak=linebreak or lines[i].endswith('  ');i+=1
        body=('<br/>'.join(inline(x) for x in block)) if linebreak else inline(' '.join(block))
        style='PaperRef' if section=='References' else 'PaperTableCaption' if line.startswith('**Table ') else 'PaperAppendix' if section.startswith('Appendix ') else 'PaperBody'
        story.append(Paragraph(body,styles[style]))
    out.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=MARGIN,leftMargin=MARGIN,topMargin=43,bottomMargin=43,title=title,author='Ishan Shivansh Bangroo',subject='Numerical verifier faults, development training and cross-model inference',allowSplitting=True)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    figure_dest=out.parent/(out.stem+'_figures');figure_dest.mkdir(exist_ok=True)
    copy=raw
    for rel,p in figures:
        dest=figure_dest/p.name;shutil.copyfile(p,dest);copy=copy.replace(']('+rel+')',']('+figure_dest.name+'/'+p.name+')')
    out.with_suffix('.md').write_text(copy)
    import fitz
    pdf=fitz.open(out);previews=ROOT/'tmp/pdfs'/out.stem;previews.mkdir(parents=True,exist_ok=True)
    for previous in previews.glob('page_*.png'):
        previous.unlink()
    for n,p in enumerate(pdf):p.get_pixmap(matrix=fitz.Matrix(1.25,1.25)).save(previews/f'page_{n+1:02d}.png')
    figure_records=[]
    for rel,p in figures:
        with PILImage.open(p) as im: dimensions=list(im.size)
        figure_records.append({'source':str(p),'source_markdown_target':rel,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'pixel_dimensions':dimensions})
    receipt={'rendered_at_utc':datetime.now(timezone.utc).isoformat(),'source':str(source),'source_sha256':hashlib.sha256(raw.encode()).hexdigest(),'pdf':str(out),'pdf_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'pdf_bytes':out.stat().st_size,'page_count':len(pdf),'figures':len(figures),'figure_sources':figure_records,'preview_only':preview,'page_preview_folder':str(previews),'author':pdf.metadata['author'],'scientific_records_modified':False,'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'page_image_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(previews.glob('page_*.png'))}}
    if source.read_text()!=raw:raise RuntimeError('Manuscript changed during rendering; render the finalized source again.')
    receipt_path=ROOT/'current_review/paper'/('preview_render_receipt.json' if preview else 'final_render_receipt.json');receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=ROOT/'current_review/paper/RLVR_Verifier_Study.md');ap.add_argument('--out',type=Path,default=ROOT/'deliverables/RLVR_Verifier_Study_2026-11-30.pdf');ap.add_argument('--preview',action='store_true');a=ap.parse_args();render(a.source,a.out,a.preview)

