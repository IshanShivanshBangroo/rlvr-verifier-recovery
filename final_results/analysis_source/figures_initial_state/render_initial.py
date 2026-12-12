"""Create the report figure from the checked decomposition."""
import csv, json, hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.patches import Rectangle
import fitz

out = Path(__file__).resolve().parent
receipt = json.loads((out/'raw_validation.json').read_text())
source = out/'pooled_summary.csv'
if hashlib.sha256(source.read_bytes()).hexdigest()!=receipt['outputs_sha256'][source.name]:
    raise ValueError('Mismatch with raw validation')
with source.open() as f:
    rows = list(csv.DictReader(f))
ink,grey,grid,amber,teal = '#192B3D','#536372','#D9E0E5','#B84D0A','#007667'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':ink,
                     'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'initial-state'})
fig = plt.figure(figsize=(6.5,2.55),dpi=160)
a = fig.add_axes([0,0,1,1])
a.set_xlim(0,468)
a.set_ylim(0,183.6)
a.axis('off')

def write(x,y,text,col=ink,align='center',size=8.25,bold=False):
    return a.text(x,y,text,ha=align,va='center',fontsize=size,weight='bold' if bold else 'normal',color=col)

def horizontal(y,x1=3,x2=465,col=grid,lw=.7):
    a.plot([x1,x2],[y,y],color=col,lw=lw)
def sign(v, d=0):
    return (f'{v:+.{d}f}' if v else f'{0:.{d}f}').replace('-','−')

for l,r,title in [(3,119,'Round 0'),(124,233,'After faulty training'),(238,465,'Window contribution (pp)')]:
    write((l+r)/2,174,title,bold=True,size=9.0)
    horizontal(164,l,r)
xs = [21,62,102,141,178,215,258,303,345]
for x,label in zip(xs,['Faulty','Clean','Pairs','R10','R20','R30','Faulty','Clean','Interaction']):
    write(392 if label=='Interaction' else x,154,label,col=grey,bold=True,size=7.95)
horizontal(145)
ys = [134,113,92,71,48]
a.add_patch(Rectangle((3,37),462,22,facecolor='#F1F5F7',edgecolor='none'))
horizontal(59)
x0 = 354
factor = 41
a.plot([x0,x0],[38,144],color=grey,lw=.65)
for r,y in zip(rows,ys):
    total = r['cell']=='all'
    if total: write(39,y,'All pairs',bold=True)
    else:
        for x,letter in zip(xs[:2],r['cell']):
            write(x,y,'Correct' if letter=='C' else 'Wrong',size=8.15)
    write(116,y,format(int(r['pairs']),','),align='right',bold=total)
    for x,t in zip([150,187,224],[10,20,30]):
        cnt = int(r[f'faulty_net_{t}'])
        col = ink if total else teal if cnt>0 else amber if cnt<0 else grey
        write(x,y,sign(cnt),col=col,align='right',bold=total)
    for x,name in zip((274,319),('faulty','clean')):
        v = float(r[name+'_contribution_pp'])
        write(x,y,sign(v,3),align='right',bold=total)
    val = float(r['interaction_contribution_pp'])
    color = ink if total else (teal if val>=0 else amber)
    a.add_patch(Rectangle((x0,y-4.4),factor*val,8.8,facecolor=color,edgecolor='none'))
    write(463,y,sign(val,3),col=color,bold=True,align='right',size=8.15)
for x in (121.5,235.5,328.5):
    a.plot([x,x],[37,144],lw=.56,color=grid)
write(4,24,'R10, R20 and R30 show the number correct with full reset minus the number with counter-only reset.',col=grey,align='left',size=7.65)
write(4,10,'Interaction = faulty minus clean. All contributions use the same denominator of 1,536 question–history pairs.',col=grey,align='left',size=7.65)
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
seen=[]
for t in fig.findobj(Text):
    if not t.get_visible() or not t.get_text():continue
    box=t.get_window_extent(renderer)
    if box.x0<0 or box.x1>fig.bbox.width or box.y0<0 or box.y1>fig.bbox.height:
        raise ValueError('Text overflow '+t.get_text())
    for old,txt in seen:
        if old.overlaps(box):raise ValueError('Overlapping labels '+txt+' and '+t.get_text())
    seen.append((box,t.get_text()))
stem = out/'initial_state_6p5in'
for ext in ['png','pdf','svg']:
    fig.savefig(stem.with_suffix('.'+ext),facecolor='white',dpi=300)
plt.close(fig)
with fitz.open(stem.with_suffix('.pdf')) as doc:
    if abs(doc[0].rect.width-468)>1e-5 or doc[0].get_images():
        raise ValueError('Vector width or embedding')
    doc[0].get_pixmap(dpi=140).save(out/'proof.png')
