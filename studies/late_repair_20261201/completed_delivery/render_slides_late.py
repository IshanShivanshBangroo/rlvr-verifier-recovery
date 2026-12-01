from pathlib import Path
import csv, json, math, re, html, hashlib
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import fitz

ROOT=Path('/workspace/scratch/7085a0646705')
BASE=Path(__file__).resolve().parent
OUT=BASE/'deliverables'; OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'final_results_20261201/verified_analysis'
W,H=1280,720
C={'navy':'#142B47','ink':'#24364A','muted':'#5E6D7C','line':'#D7E0E7','teal':'#00878E','orange':'#B36A28','purple':'#7853A3','blue':'#2869A5','gray':'#8A929B','white':'#FFFFFF'}
COL={'clean':C['navy'],'never_fixed':C['orange'],'continue':C['teal'],'rollback':C['purple'],'random':C['gray'],'shared_clean':'#24364A','shared_fault':'#B36A28','rollback_restore':C['purple']}
LABEL={'clean':'Clean','never_fixed':'Never corrected','continue':'Continuation','rollback':'Rollback','random':'Random control'}
BRANCH=list(LABEL); SEEDS=[1173,1271,1379]
for n,f in [('Noto','NotoSans-Regular.ttf'),('Noto-Bold','NotoSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(n,'/usr/share/fonts/truetype/noto/'+f))

slides=json.loads((BASE/'deck_spec.json').read_text())
def draw_pdf():
    p=canvas.Canvas(str(OUT/'RLVR_Presentation_2026-12-01_LATE.pdf'),pagesize=(W,H),pageCompression=1)
    p.setTitle('After the verifier is corrected');p.setAuthor('Ishan Shivansh Bangroo')
    for sl in slides:
        for o in sl['ops']:
            if o['kind']=='text':
                p.setFillColor(HexColor(o['color']));p.setFont('Noto-Bold' if o['bold'] else 'Noto',o['size'])
                tw=pdfmetrics.stringWidth(o['text'],'Noto-Bold' if o['bold'] else 'Noto',o['size'])
                xx=o['x']+(o['w']-tw)/2 if o['align']=='center' else o['x']+o['w']-tw if o['align']=='right' else o['x']
                p.drawString(xx,H-o['y']-o['size']*.94,o['text'])
            elif o['kind'] in ['rect','ellipse']:
                p.setFillColor(HexColor(o['fill']));p.setStrokeColor(HexColor(o['fill']))
                if o['kind']=='rect':p.rect(o['x'],H-o['y']-o['h'],o['w'],o['h'],stroke=0,fill=1)
                else:p.ellipse(o['x'],H-o['y']-o['h'],o['x']+o['w'],H-o['y'],stroke=0,fill=1)
            elif o['kind']=='path':
                p.setStrokeColor(HexColor(o['color']));p.setLineWidth(o['width']);p.setDash(5,4) if o['dash'] else p.setDash()
                pp=p.beginPath();pp.moveTo(o['points'][0][0],H-o['points'][0][1])
                for xx,yy in o['points'][1:]:pp.lineTo(xx,H-yy)
                p.drawPath(pp)
        p.showPage()
    p.save()
draw_pdf()
doc=fitz.open(OUT/'RLVR_Presentation_2026-12-01_LATE.pdf');pd=BASE/'slides/previews';pd.mkdir(parents=True,exist_ok=True)
for i,page in enumerate(doc):page.get_pixmap(matrix=fitz.Matrix(1,1)).save(pd/f'slide_{i+1:02d}.png')
from PIL import Image,ImageOps,ImageDraw
thumbs=[]
for i in range(len(doc)):
    im=Image.open(pd/f'slide_{i+1:02d}.png').convert('RGB');im.thumbnail((480,270));thumbs.append(im)
mont=Image.new('RGB',(480*4,294*math.ceil(len(thumbs)/4)),'#CCD4DD')
for i,im in enumerate(thumbs):mont.paste(im,((i%4)*480,(i//4)*294))
mont.save(BASE/'slides/montage.png')
