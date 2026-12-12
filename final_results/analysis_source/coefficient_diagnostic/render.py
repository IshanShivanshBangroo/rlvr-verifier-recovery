"""Render the checked worked example and per-history percentages."""
import csv, json, hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root=Path(__file__).resolve().parent
receipt=json.loads((root/'compact_check.json').read_text())
def read(name):
    f=root/(name+'.csv')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt['output_sha256'][f.name]
    return list(csv.DictReader(f.open()))
example=read('example')
exposure=read('exposure')
eligible=read('eligibility')
assert receipt['status']=='passed'
assert len(example)==8 and receipt['example_batch']['nonzero_advantages']==0
ink,grey,grid,amber,teal,blue='#192B3D','#536372','#D9E0E5','#B84D0A','#007667','#0069A2'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'pdf.fonttype':42,
                     'svg.fonttype':'none','axes.unicode_minus':True})
W,H=468,266
fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
a=fig.add_axes([0,0,1,1])
a.set(xlim=(0,W),ylim=(H,0))
a.axis('off')
def text(x,y,s,fs=8.25,c=ink,bold=False,ha='left'):
    return a.text(x,y,s,fontsize=fs,color=c,fontweight='bold' if bold else 'normal',ha=ha,va='center')
def line(x1,x2,y,c=grid):
    a.plot([x1,x2],[y,y],color=c,lw=.55,zorder=0)
def dot(x,y,col,pooled=False):
    a.scatter([x],[y],s=24 if pooled else 16,marker='D' if pooled else 'o',facecolors=ink if pooled else 'white',
              edgecolors=ink if pooled else col,lw=.5 if pooled else 1,zorder=4 if pooled else 3)
text(3,8,'A   One extra reward removes the only contrast in the batch',10,ink,True)
text(3,23,'1.5B   ·   History 21173   ·   Round 9   ·   58.14 + 8.87 = 67.01',8.4,grey)
centers=[114+i*46.5 for i in range(8)]
for i,x in enumerate(centers):
    bad=example[i]['exact_reward']=='0'
    if bad: a.add_patch(Rectangle((x-22.4,32),44.8,71,facecolor='#FCEADB',lw=0,zorder=-1))
    text(x,39,example[i]['text'].split()[-1],8.45,amber if bad else ink,True,'center')
    text(x,53,example[i]['exact_reward'],8.5,amber if bad else ink,bad,'center')
    text(x,67,example[i]['faulty_reward'],8.5,amber if bad else ink,bad,'center')
    val=float(example[i]['exact_advantage'])
    text(x,81,f'{val:+.3f}'.replace('-','−'),8.25,amber if bad else teal,bad,'center')
    text(x,95,'0',8.5,grey,False,'center')
for y,s in [(39,'Answer'),(53,'Exact reward'),(67,'Faulty reward'),(81,'Exact advantage'),(95,'Faulty advantage')]:
    text(3,y,s,8.25,ink,y==39)
for y in [32,46,74,103]:line(3,465,y)
text(3,114,'The other 56 answers were correct. All 64 rewards became one, so the optimizer skipped this batch.',8.15,grey)
line(3,465,125)
text(3,139,'B   What the faulty rule removed on the same responses',10,ink,True)
dot(6,154,grey)
text(14,154,'One training history',8.0,grey)
dot(124,154,ink,True)
text(132,154,'Ratio of pooled counts',8.0,grey)
text(462,154,'Lost / eligible under exact scoring',8.0,grey,False,'right')
lo,hi=151,337
def scale(p):return lo+(p-20)*(hi-lo)/50
for p in range(20,71,10):
    x=scale(p)
    a.plot([x,x],[166,245],lw=.55,color=grid,zorder=0)
    text(x,255,f'{p}%',7.8,grey,False,'center')
text(3,183,'Positive advantages\non correct answers',8.45,ink,True)
text(3,228,'Batches eligible\nfor an update',8.45,ink,True)
line(3,465,205)
for data,top,cols in [(exposure,174,('correct_erased','correct_positive')),(eligible,219,('lost','exact_eligible'))]:
    for idx,(model,c) in enumerate([('0.5B',blue),('1.5B',teal)]):
        y=top+idx*17
        text(130,y,model,8.2,c,True,'center')
        rows=[r for r in data if r['model']==model]
        pts=[100*int(r[cols[0]])/int(r[cols[1]]) for r in rows if r['history']!='all']
        assert len(pts)==3
        for j,p in enumerate(pts): dot(scale(p),y+[-4.25,0,4.25][j],c)
        r=next(r for r in rows if r['history']=='all')
        n,d=[int(r[k]) for k in cols]
        dot(scale(100*n/d),y,ink,True)
        text(413,y,f'{n:,} / {d:,}',8.3,ink,False,'right')
        text(463,y,f'{100*n/d:.1f}%',8.45,ink,True,'right')
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for t in a.texts:
    b=t.get_window_extent(renderer)
    assert b.xmin>=0 and b.xmax<=fig.bbox.xmax and b.ymin>=0 and b.ymax<=fig.bbox.ymax,t.get_text()
fig.savefig(root/'coefficient_diagnostic.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(root/'coefficient_diagnostic.png',dpi=450)
