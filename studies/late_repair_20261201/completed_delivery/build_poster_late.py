from pathlib import Path
import csv, hashlib, html, json, math
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import fitz

ROOT=Path('/workspace/scratch/7085a0646705')
OUT=Path(__file__).resolve().parent/'poster';OUT.mkdir(parents=True,exist_ok=True)
SOURCE=ROOT/'final_results_20261201/verified_analysis/report'
W,H=2592,1728
C=dict(navy='#142B47',teal='#00878E',ochre='#B36A28',purple='#7853A3',ink='#263C50',muted='#617183',line='#D8E1E8',pale='#F1F6F8',white='#FFFFFF',gray='#A2AFBB',lightteal='#E9F5F3')
for name,f in [('Noto','NotoSans-Regular.ttf'),('Noto-Bold','NotoSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,'/usr/share/fonts/truetype/noto/'+f))
PDF=OUT/'RLVR_Research_Poster_2026-12-01_LATE.pdf'
c=canvas.Canvas(str(PDF),pagesize=(W,H),pageCompression=1)
c.setTitle('Verifier errors, correction and delayed deterioration')
c.setAuthor('Ishan Shivansh Bangroo')
c.setSubject('Completed controlled numerical-verifier study with independent training and inference measurements')
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="36in" height="24in" viewBox="0 0 {W} {H}">',
     '<title>Verifier errors, correction and delayed deterioration</title>',
     '<desc>Editable one-page research poster. Three-seed controlled arithmetic training study and separate sixteen-implementation inference audit. All displayed results are from the completed original study.</desc>']
texts=[];bounds=[];panels=[]

def rect(x,y,w,h,fill,stroke=None,r=0):
    c.setFillColor(HexColor(fill));c.setStrokeColor(HexColor(stroke or fill))
    c.roundRect(x,H-y-h,w,h,r,stroke=bool(stroke),fill=1)
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
def line(x1,y1,x2,y2,color=None,width=1,dash=None):
    color=color or C['line'];c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.setDash(dash or [])
    c.line(x1,H-y1,x2,H-y2);c.setDash([])
    svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"'+(f' stroke-dasharray="{",".join(map(str,dash))}"' if dash else '')+'/>')
def txt(x,y,s,size=28,bold=False,color=None,anchor='start'):
    color=color or C['ink'];font='Noto-Bold' if bold else 'Noto';width=pdfmetrics.stringWidth(s,font,size)
    xx=x if anchor=='start' else x-width/2 if anchor=='middle' else x-width
    c.setFillColor(HexColor(color));c.setFont(font,size);c.drawString(xx,H-y,s)
    svg.append(f'<text x="{x}" y="{y}" font-family="Noto Sans, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{html.escape(s)}</text>')
    bounds.append([xx,y-size,xx+width,y,s]);texts.append(s)

def wrap(x,y,s,w,size=28,leading=38,bold=False,color=None):
    font='Noto-Bold' if bold else 'Noto'
    for para in s.split('\n'):
        current=''
        for word in para.split():
            candidate=(current+' '+word).strip()
            if current and pdfmetrics.stringWidth(candidate,font,size)>w:
                txt(x,y,current,size,bold,color);y+=leading;current=word
            else:current=candidate
        if current:txt(x,y,current,size,bold,color);y+=leading
    return y

def circle(x,y,r,color,fill=True):
    c.setFillColor(HexColor(color));c.setStrokeColor(HexColor(color));c.circle(x,H-y,r,stroke=1,fill=int(fill))
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color if fill else C["white"]}" stroke="{color}"/>')
def diamond(x,y,r,color):
    points=[(x,y-r),(x+r,y),(x,y+r),(x-r,y)]
    p=c.beginPath();p.moveTo(points[0][0],H-points[0][1])
    for xx,yy in points[1:]:p.lineTo(xx,H-yy)
    p.close();c.setFillColor(HexColor(color));c.drawPath(p,fill=1,stroke=0)
    svg.append(f'<polygon points="{" ".join(f"{xx},{yy}" for xx,yy in points)}" fill="{color}"/>')
def heading(x,y,label,w,size=34):
    return wrap(x,y,label,w,size,size*1.25,True,C['navy'])


rect(0,0,W,H,C['white']);rect(0,0,W,13,C['navy'])
txt(66,110,'Correction after verifier errors',78,True,C['navy'])
txt(69,174,'Final accuracy and the path of repair give different answers',42,color=C['teal'])
txt(69,237,'Ishan Shivansh Bangroo | The Pennsylvania State University | 1 December 2026',30)
line(66,280,2526,280,C['navy'],2)
XL,WL=66,660;XM,WM=800,980;XR,WR=1854,672
y=heading(XL,345,'Question and design',WL)
y=wrap(XL,y+15,'After permanent verifier correction, should training continue from the affected state or restore the complete last-clean state?',WL,29,40)
y=wrap(XL,y+18,'One pinned Qwen2.5-0.5B-Instruct model, rank-8 adaptation and three source histories. Rollback restores weights, optimizer, scheduler, random state and data position together.',WL,28,38)
y=heading(XL,y+55,'Original fixed study',WL)
y=wrap(XL,y+15,'Repair at round 35; five branches per seed. Primary rollback-minus-continuation endpoint after 30 further rounds',WL,28,38)
txt(XL,y+24,'+0.146 pp [-0.456, +0.749]',37,True,C['purple'])
y=wrap(XL,y+79,'No resolved directional advantage; not equivalence. All original discovery gaps failed the five-point gate. Recovery time was not assessed.',WL,28,38)
y=wrap(XL,y+18,'Exploratory original result at round 65: never-corrected accuracy was 9.391 points below clean. This motivated the separate late follow-up.',WL,28,38)
y=heading(XL,y+55,'Separate inference audit',WL)
wrap(XL,y+15,'16 implementations, 1,280 saved outputs, no training. Relaxing the marker rule increased false-credit events from 18 to 54. This audit does not measure trained recovery.',WL,27,37)
y=heading(XM,345,'Late-correction endpoint',WM)
y=wrap(XM,y+12,'Repair at round 65; 30 additional rounds. Same three histories, four branches, fresh 2,048 addition and 2,048 subtraction questions.',WM,28,38)
txt(XM,y+35,'Continuation 92.529% | Rollback 90.902%',34,True,C['navy'])
txt(XM,y+95,'Rollback minus continuation',30,True,C['muted'])
fx=XM+85;fw=WM-160;fy=y+225
f=lambda v:fx+(v+3)/4*fw
for t in [-3,-2,-1,0,1]:
 line(f(t),fy-70,f(t),fy+50,C['line'],1.5,dash=[5,5] if t==0 else None)
 txt(f(t),fy+87,str(t),26,anchor='middle')
line(f(-2.24609375),fy,f(-1.025390625),fy,C['teal'],9)
for v in [-2.24609375,-1.025390625]:line(f(v),fy-15,f(v),fy+15,C['teal'],4)
diamond(f(-1.6276041667),fy,15,C['navy'])
txt(XM+WM/2,fy-92,'-1.628 pp [-2.246, -1.025]',39,True,C['navy'],anchor='middle')
y=wrap(XM,fy+150,'95% question-bootstrap interval, conditional on three fixed histories. Resample 2,048 question identities while retaining all seed vectors. Conservative Hoeffding interval [-7.630, +4.374] pp.',WM,26,36)
y=heading(XM,y+54,'Every history is retained',WM)
for j,(seed,rb,co,delta,hp) in enumerate([(1173,1867,1890,-1.123,'.0152'),(1271,1852,1894,-2.051,'5.08e-7'),(1379,1866,1901,-1.709,'.000374')]):
 yy=y+60+j*65
 if j==0:
  for x,label in [(XM,'Seed'),(XM+160,'Rollback'),(XM+355,'Continue'),(XM+550,'Diff. pp'),(XM+765,'Holm p')]:txt(x,y+5,label,24,True)
 for x,val in [(XM,str(seed)),(XM+160,str(rb)),(XM+355,str(co)),(XM+550,f'{delta:.3f}'),(XM+765,hp)]:txt(x,yy,val,27)
y+=265
wrap(XM,y,'Counts out of 2,048 per cell. Seed-specific McNemar tests form the secondary three-test Holm family. Fresh questions do not create new training seeds.',WM,26,36)
y=heading(XR,345,'Early repair differs from final accuracy',WR)
y=wrap(XR,y+15,'Fresh clean-minus-faulty gaps were 11.670, 11.133 and 8.105 pp. Every seed passed the fixed >5 pp gate.',WR,28,38)
y=heading(XR,y+42,'Time-averaged deficit',WR,31)
y=wrap(XR,y+13,'Continuation 3.887 pp; rollback 1.137 pp below simultaneous clean accuracy.',WR,29,39)
y=wrap(XR,y+10,'Paired rollback-minus-continuation deficit -2.751 pp [-3.809, -1.714]. This prespecified secondary measure includes the immediate restore at round zero.',WR,27,37)
y=heading(XR,y+43,'Operational recovery',WR,31)
y=wrap(XR,y+12,'Rollback first qualifies at 0 and confirms at 20 for every seed. Continuation confirms at 30 for seed 1379; 1173 and 1271 are right-censored at 30.',WR,28,38)
y=wrap(XR,y+12,'Three consecutive checks within five points of clean are required. This is not equivalence or permanent recovery.',WR,26,36)
y=heading(XR,y+42,'Scope and integrity',WR,31)
wrap(XR,y+10,'All 12 late trajectories audited. 147,456 evaluation and 23,040 training responses; zero scoring disagreements. Frozen analysis reproduced byte for byte.',WR,27,37)
line(66,1515,2526,1515,C['navy'],2)
wrap(66,1564,'Interpretation   Restoration reduces the early deficit, while continuation finishes higher in these selected histories. Equal rounds do not mean equal compute. Full-state restoration does not isolate an optimizer mechanism. Original and fresh questions are analyzed separately.',2460,27,37,True,C['navy'])
wrap(66,1683,'Prior work   Egashira et al. (2026), Delay, Plateau, or Collapse; Lu et al. (2026), Online Environment Repair for Coding Agents. No first-repair claim. Exact frozen sources, raw data, paired tables and measured costs are retained.',2460,18,24,color=C['muted'])
c.showPage();c.save();svg.append('</svg>')
(OUT/'RLVR_Research_Poster_2026-12-01_LATE.svg').write_text('\n'.join(svg))
doc=fitz.open(PDF)
doc[0].get_pixmap(matrix=fitz.Matrix(.6,.6)).save(OUT/'RLVR_Research_Poster_2026-12-01_LATE.png')
(OUT/'poster_validation.json').write_text(json.dumps({'page_count':len(doc),'out_of_page':[b for b in bounds if b[0]<0 or b[1]<0 or b[2]>W or b[3]>H],'text_bounds':bounds},indent=2))
print(PDF)
