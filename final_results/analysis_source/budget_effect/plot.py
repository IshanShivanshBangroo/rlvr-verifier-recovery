"""Per-history training depths and pooled work, using the verified retained-round tables."""
from pathlib import Path
import matplotlib as mpl, csv
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
def read(name,key):
 with (here.parent/'retained_accounting'/(name+'.csv')).open() as f:
  return {r[key]:r for r in csv.DictReader(f) if r.get('history','all')=='all'}
c=read('costs','stage')
g=read('contrasts','contrast')
p=read('paired_counts','contrast')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.25,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(6.5,2.98))
ax=fig.add_axes([0,0,1,1])
ax.set(xlim=(0,468),ylim=(214.56,0));ax.axis('off')
ink,gray,line,blue,orange,light='#172C42','#52667C','#CCD6E0','#07699C','#A74310','#EAF1F6'
def text(x,y,t,b=0,col=ink,sz=8.25,ha='left'):
 ax.text(x,y,t,fontweight='bold' if b else 'normal',fontsize=sz,va='center',ha=ha,color=col)
def rule(y,x=4,end=464): ax.plot([x,end],[y,y],color=line,lw=.55,zorder=0)
def rect(x,y,w,h,cl):ax.add_patch(Rectangle((x,y-h/2),w,h,fc=cl,ec='none',lw=0))
text(3,8,'A   Rounds retained per history',1,sz=9.4)
text(299,8,'New work across histories',1,sz=9.4)
for x,cl,label in [(4,gray,'First 5 clean'),(74,orange,'Faulty'),(120,blue,'Exact after correction')]:
 rect(x,24,8,7,cl); text(x+11,24,label,col=gray,sz=7.85)
for x,label in [(339,'Batches'),(393,'Updates'),(463,'Tokens')]:
 text(x,24,label,1,gray,7.9,'right')
rule(33)
for i,(br,t,fault) in enumerate([('continue95','Continue',60),('rollback35','Rollback',0),('rollback95','Extended rollback',0)]):
 r=c[br];y=46+i*23
 text(3,y,t,sz=8.1)
 n=int(r['batches'])//3
 assert n*3==int(r['batches'])
 left=86
 for length,color in [(5,gray),(fault,orange),(n,blue)]:
  if not length: continue
  w=length*1.91
  rect(left,y,w-.65,14,color)
  if length>5:text(left+w/2,y,str(length),1,'white',7.9,'center')
  left+=w
 text(left+3,y,str(5+fault+n),1,ink,8.1)
 for x,k in zip([339,393,463],['batches','updates','tokens']):text(x,y,f"{int(r[k]):,}",ha='right')
rule(105)
text(3,118,'B   Rollback minus continuation on two separate sets of 2,048 questions',1,sz=9.25)
text(3,135,'Matched quantity',1,gray,7.85)
text(196,135,'Difference (pp)',1,gray,7.85,'center')
text(351,135,'Mean [95% CI]',1,gray,7.85,'right')
text(463,135,'Wins / losses',1,gray,7.85,'right')
X=lambda v:139+(v+2.5)*35
for tick in [-2,-1,0]:
 ax.plot([X(tick)]*2,[144,190],lw=.7,color='#8294A6' if tick==0 else line,zorder=0)
 text(X(tick),198,str(tick).replace('-','−'),col=gray,ha='center',sz=7.65)
def fmt(v):return ('%+.2f'%float(v)).replace('-','−')
for i,(nm,label) in enumerate([('rollback35_minus_continue95','30 new rounds each'),('rollback95_minus_continue95','95 retained rounds each')]):
 r=g[nm];v=p[nm];y=155+23*i
 assert int(r['net_predictions'])==int(v['only_left'])-int(v['only_right'])
 lo,m,hi=map(float,[r['bootstrap_lower_pp'],r['difference_pp'],r['bootstrap_upper_pp']])
 text(3,y,label,sz=8.1)
 ax.errorbar(X(m),y,xerr=[[X(m)-X(lo)],[X(hi)-X(m)]],capsize=3,fmt='D',ms=5.8,mec='white',mew=.8,lw=1.5,color=ink)
 text(351,y,f'{fmt(m)} [{fmt(lo)}, {fmt(hi)}]',1,ink,7.95,'right')
 text(463,y,f"{int(v['only_left'])} / {int(v['only_right'])}",ha='right')
text(3,209,'Wins and losses count paired predictions on which only one policy was correct.',col=gray,sz=7.9)
fig.savefig(here/'budget.pdf',metadata={'CreationDate':None})
fig.savefig(here/'budget.png',dpi=140)
