"""Plot the conditional 0.5B late follow-up using the pinned completed tables.
Run python render_late.py. To validate the counts against the downloaded JSONL
files as well, add --raw-root /path/to/late/run. No new statistical tests.
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import argparse, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import fitz
from PIL import Image

out=Path(__file__).resolve().parent
inp=out/'inputs'
pins={'counts.csv':'9fd64d5d4fcfc4cd7c18a42d65187c0897b0bc96d04c497433c94af1e5eb7443',
      'addition_contrasts.csv':'b4f13e4f87c3d446c9e62c0db7c4c780e2d4bb84262ba82d0c4679c4ce811af2',
      'audit_receipt.json':'7b03164c55c196eccbc1b2656e98b2c3874264580af123ee64c5be8302ddf97c'}
def check(condition,reason):
    if not condition: raise ValueError(reason)
def digest(p): return sha256(p.read_bytes()).hexdigest()
def rows(p):
    with (inp/p).open(newline='') as f: return list(csv.DictReader(f))
def save(p,rows):
    with (out/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def signed(x): return f'{x:+.2f}'.replace('-','−')
def close(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)

def make(rawroot):
    for p,h in pins.items(): check(digest(inp/p)==h,'Input changed '+p)
    audit=json.loads((inp/'audit_receipt.json').read_text())
    check(audit['status']=='passed' and not audit['errors'],'Audit incomplete')
    times=[0,10,20,30]
    weights=np.array([1.,2.,2.,1.])/6
    seeds=[1173,1271,1379]
    arms=['clean','continue','rollback','never_fixed']
    keys={(s,a,t) for s in seeds for a in arms for t in times}
    counts={}
    for row in rows('counts.csv'):
        if row['task']!='decimal_addition': continue
        key=(int(row['seed']),row['branch'],int(row['followup_round']))
        check(key not in counts and int(row['questions'])==2048,'Count unit or duplicate')
        counts[key]=int(row['strict_correct_count'])
        close(counts[key]/2048,float(row['strict_correct_rate']))
    check(set(counts)==keys,'Missing addition cells')
    if rawroot:
        raw=defaultdict(dict)
        for s in seeds:
            fn=f'seed_{s}/evaluations.jsonl'
            check(digest(rawroot/fn)==audit['input_sha256'][fn], 'Raw file mismatch')
            with (rawroot/fn).open() as f:
                for line in f:
                    r=json.loads(line)
                    if r['task']!='decimal_addition': continue
                    k=(r['seed'],r['branch'],r['followup_round'])
                    check(r['seed']==s and r['task_id'] not in raw[k] and type(r['strict_correct'])==bool,'Invalid record')
                    raw[k][r['task_id']]=r['strict_correct']
        check(set(raw)==keys,'Unexpected raw keys')
        for k in keys:
            check(len(raw[k])==2048 and raw[k].keys()==raw[(1173,'clean',0)].keys() and sum(raw[k].values())==counts[k],'Raw coverage or count mismatch')
    rates={arm:np.array([[counts[s,arm,t] for t in times] for s in seeds])*100/2048 for arm in arms}
    means={k:v.mean(axis=0) for k,v in rates.items()}
    diff=rates['rollback']-rates['continue']
    clean_relative=(rates['clean']-rates['continue'])-(rates['clean']-rates['rollback'])
    close(diff,clean_relative)
    terms=diff.mean(axis=0)*weights
    close(terms,audit['rollback_advantage_weighted_terms_pp'])
    close(100*terms[0]/terms.sum(),audit['round_zero_share_percent'])
    contrasts={r['contrast']:r for r in rows('addition_contrasts.csv')}
    labels=['Immediate','Window average','Round 30']
    names=['pre_fault_minus_faulty_at_fresh_baseline','rollback_minus_continue_time_averaged_deficit','rollback_minus_continue_endpoint']
    estimates=[diff.mean(axis=0)[0],terms.sum(),diff.mean(axis=0)[-1]]
    intervals=[]
    for i,name in enumerate(names):
        r=contrasts[name]
        d=audit['addition_contrasts'][name]
        check([int(r[f]) for f in ('question_units','fixed_training_seeds','bootstrap_resamples','bootstrap_seed')]==[2048,3,19999,2026120101], 'Conditional resampling mismatch')
        triple=[float(r[f]) for f in ('difference_pp','bootstrap_95_low_pp','bootstrap_95_high_pp')]
        close(triple,[d[f] for f in ('difference_pp','bootstrap_95_low_pp','bootstrap_95_high_pp')])
        mean,lo,hi=triple
        # The archive reports rollback minus continuation in deficit below clean.
        # Convert that one contrast to accuracy by negation and reversing limits.
        if i==1: mean,lo,hi=-mean,-hi,-lo
        close(mean,estimates[i])
        intervals.append(dict(summary=labels[i],estimate_pp=mean,lower_pp=lo,upper_pp=hi,role=r['role'],source_contrast=name,source_multiplier=-1 if i==1 else 1))
    save('late_intervals.csv',intervals)
    data=[]
    for j,s in enumerate(seeds+['Mean']):
        for i,t in enumerate(times+['Window average']):
            def value(x):
                series=x[j] if j<3 else x.mean(axis=0)
                return series[i] if i<4 else series@weights
            data.append({'history':s, 'round':t,'weight':weights[i] if i<4 else '',
                         **{k+'_correct':counts[s,k,t] if j<3 and i<4 else '' for k in arms},
                         **{k+'_pct':value(rates[k]) for k in arms},
                         'rollback_minus_continue_pp':value(diff),
                         'weighted_contribution_pp':value(diff)*weights[i] if i<4 else value(diff)})
    save('late_points.csv',data)
    table=np.column_stack([diff,diff@weights])
    table=np.vstack((table,table.mean(axis=0)))
    check(np.all(table[:3,3]<0) and np.all(table[:3,4]>0),'Sign reversal not present in every history')
    check(np.all(table[:3,0]>0),'Immediate improvement inconsistent')
    return means,intervals,table,terms

def plot(means,intervals,table,terms):
    ink='#192B3D'
    grey='#536372'
    grid='#D9E0E5'
    orange='#B84D0A'
    blue='#0069A2'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':ink,
                         'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,
                         'axes.spines.left':False,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':grid,'axes.linewidth':.7,'pdf.fonttype':42,
                         'xtick.major.size':0,'ytick.major.size':0})
    fig=plt.figure(figsize=(6.5,4.7),dpi=144)
    def heading(x,y,txt): fig.text(x,y,txt,va='top',fontsize=9.1,weight='bold')
    heading(.01,.982,'A   Strict addition accuracy (%)')
    heading(.52,.982,'B   Rollback − continuation (pp)')
    fig.text(.524,.906,'Mean and 95% paired bootstrap interval',fontsize=7.9,color=grey,va='center')
    a=fig.add_axes([.065,.525,.397,.33])
    a.set_xlim(-1.6,31.6)
    a.set_ylim(80,94)
    a.set_xticks([0,10,20,30])
    a.set_yticks([80,83,86,89,92])
    a.set_xlabel('Rounds after correction',labelpad=3)
    a.grid(axis='y',color=grid,lw=.6)
    a.set_axisbelow(True)
    handles=[]
    for arm,label,col,marker,style,lw in [('clean','Clean',grey,'D','--',1.15),('rollback','Rollback',orange,'s','-',1.65),('continue','Continue',blue,'o','-',1.65)]:
        fill='white' if arm=='clean' else col
        a.plot([0,10,20,30],means[arm],color=col,ls=style,lw=lw)
        a.plot([0,10,20,30],means[arm],color=col,ls='',marker=marker,ms=4.2 if arm=='clean' else 4.5,mec=col if arm=='clean' else 'white',mfc=fill,mew=.8)
        handles.append(Line2D([],[],color=col,lw=lw,ls=style,marker=marker,ms=4,mfc=fill,label=label))
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.01,.916),borderaxespad=0,frameon=False,ncol=3,fontsize=7.7,columnspacing=.9,handlelength=1.35,handletextpad=.4,borderpad=0)
    a.annotate(f"{means['continue'][0]:.2f}",xy=(0,means['continue'][0]),xytext=(6,-3),textcoords='offset points',color=blue,weight='bold',fontsize=7.9)
    a.annotate(f"{means['rollback'][0]:.2f}",xy=(0,means['rollback'][0]),xytext=(4,-11),textcoords='offset points',color=orange,weight='bold',fontsize=7.9)
    a.annotate(f"{means['rollback'][-1]:.2f}",xy=(30,means['rollback'][-1]),xytext=(-3,-12),textcoords='offset points',color=orange,ha='right',weight='bold',fontsize=7.9)
    a.annotate(f"{means['continue'][-1]:.2f}",xy=(30,means['continue'][-1]),xytext=(4,5),textcoords='offset points',color=blue,ha='right',weight='bold',fontsize=7.9)
    b=fig.add_axes([.524,.525,.459,.38])
    b.set_xlim(-3.5,11.7)
    b.set_ylim(-.25,2.72)
    b.set_xticks([-3,0,3,6,9])
    b.set_yticks([])
    b.set_xlabel('Accuracy difference (percentage points)',labelpad=3,fontsize=7.9)
    for i,row in enumerate(intervals):
        x,lo,hi=row['estimate_pp'],row['lower_pp'],row['upper_pp']
        col=orange if x>0 else blue
        y=2-i
        b.vlines(0,y-.23,y+.22,color='#8698A5',lw=.9,zorder=2)
        b.hlines(y,-3.5,11.7,color=grid,lw=.55,zorder=0)
        b.hlines(y,lo,hi,color=col,lw=1.6,zorder=3)
        b.plot([lo,hi],[y,y],marker='|',ls='',ms=6,color=col,zorder=4)
        b.plot(x,y,marker='D' if i==2 else 'o',mec='white',mew=.7,ms=6,color=col,zorder=5)
        b.text(-3.5,y+.44,row['summary'],fontsize=7.9,va='center',weight='bold' if i==2 else 'normal')
        b.text(11.7,y+.44,f'{signed(x)}  [{signed(lo)}, {signed(hi)}]',fontsize=7.75,ha='right',va='center',color=col,weight='bold')
    fig.add_artist(Line2D([.01,.985],[.411,.411],color=grid,lw=.75,transform=fig.transFigure))
    heading(.01,.385,'C   Rollback − continuation by training history (pp)')
    c=fig.add_axes([.01,.038,.975,.292])
    c.set_axis_off()
    c.set_xlim(0,6.2)
    c.set_ylim(0,5.02)
    widths=[.02,1.43,2.42,3.41,4.4,5.62]
    for i,label in enumerate(['History','Round 0','Round 10','Round 20','Round 30','Window avg.']):
        c.text(widths[i],4.55,label,color=grey,va='center',ha='center' if i else 'left',fontsize=8.05,weight='bold')
    for j,s in enumerate(['1173','1271','1379','Mean']):
        y=3.5-j
        c.text(.02,y,s,va='center',weight='bold' if j==3 else 'normal')
        for i,x in enumerate(widths[1:]):
            v=table[j,i]
            col=orange if v>0 else blue if v<0 else grey
            c.add_patch(Rectangle((x-.47,y-.475),.94,.95,facecolor=col,alpha=.105 if j!=3 else .17,edgecolor='none'))
            c.text(x,y,signed(v),va='center',ha='center',color=ink,fontsize=8.25,weight='bold' if j==3 else 'normal')
    c.vlines(5.01,0,4.9,color=grid,lw=.8)
    c.hlines(1.,.01,6.12,color='#9CB0BE',lw=.65)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for obj in fig.findobj(Text):
        if obj.get_visible() and obj.get_text():
            box=obj.get_window_extent(renderer)
            check(box.x0>=-.1 and box.x1<=fig.bbox.width+.1 and box.y0>=-.1 and box.y1<=fig.bbox.height+.1,'Text outside canvas '+obj.get_text())
    fig.savefig(out/'late_repair_6p5in.pdf',metadata={'Title':'Late correction in Qwen2.5 0.5B','CreationDate':None,'ModDate':None})
    fig.savefig(out/'late_repair_6p5in.png',dpi=300)
    plt.close(fig)
    with fitz.open(out/'late_repair_6p5in.pdf') as pdf:
        check(len(pdf)==1 and abs(pdf[0].rect.width-468)<.1,'PDF geometry')
        pdf[0].get_pixmap(dpi=144).save(out/'preview_pdf.png')
        rendered=pdf[0].get_text()
        for v in table.ravel(): check(signed(v) in rendered, 'Missing label '+signed(v))
        for r in intervals:
            for k in ('lower_pp','upper_pp','estimate_pp'): check(signed(r[k]) in rendered,'Missing interval '+k)
    check(Image.open(out/'late_repair_6p5in.png').size==(1950,1410),'PNG resolution')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw-root',type=Path)
    args=parser.parse_args()
    results=make(args.raw_root)
    plot(*results)
    receipt={'source_sha256':pins, 'source_history_count':3,'paired_questions':2048,'audit_checked':True,
             'verified_48_cells_against_raw_record_counts':bool(args.raw_root),
             'descriptive_effects_pp':results[2].tolist(),'round_contributions_pp':results[3].tolist(),
             'conditional_bootstrap':results[1],'primary':'Round 30','window_weights':[1/6,1/3,1/3,1/6],
             'png_300dpi_size':[1950,1410],'all_labels_within_bounds':True,
             'output_sha256':{f:digest(out/f) for f in ['late_points.csv','late_intervals.csv','late_repair_6p5in.pdf','late_repair_6p5in.png','render_late.py']}}
    (out/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
