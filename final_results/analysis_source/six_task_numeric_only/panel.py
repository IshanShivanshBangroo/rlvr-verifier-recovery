"""Reproduce six-task numerical and strict accuracy. All inference predates this analysis."""
from pathlib import Path
import os,gzip,io,json,math,hashlib,csv,argparse,zipfile
from collections import defaultdict
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import fitz
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
AUD='b685a8865bd15487e2dea5e5faf58077e039e13a047332aa5d1e1a4c0050f957'
ZIP='1f83a47156dbf43ca1d5f9f3d714df314bfd77b2da97fd2d0c1214cf3634b057'
PRE='a72d74bbde37c2a07770c7d92a658c186200ffda1c36e341771e29d0869889f0'
SUITE='174ec6a126448cbabe4a54b2d68db460abc85249f3709d23cde0b78312c4cb81'
TASKS={'decimal_addition':'Addition','decimal_subtraction':'Subtraction','decimal_multiplication':'Multiplication','two_step_add_sub':'Add, then subtract','decimal_max':'Larger decimal','decimal_copy':'Copy number'}
# Every response is counted once. The saved uncorrected policy used the same frozen suite.
CONDS={'clean95':('Clean','matched','late_{}_clean_95',95,95),
       'never_fixed95':('Uncorrected','saved','late_{}_never_fixed_95',95,95),
       'continue95':('Continue','matched','late_{}_continue_95',95,95),
       'rollback35':('Rollback','matched','matched_{}_rollback_0',35,95),
       'rollback95':('Rollback','matched','matched_{}_rollback_60',95,155)}
SEEDS=[1173,1271,1379]
KEYS=['strict_correct','numeric_correct','format_failure','truncated','marker_missing','correct_without_format']
def sha(data):return hashlib.sha256(data).hexdigest()
def filehash(p):return sha(p.read_bytes())
def verify(ok,desc):
    if not ok:raise ValueError(desc)
def save_csv(name,rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
    (HERE/name).write_bytes(s.getvalue().encode())
def load():
    audit=ROOT/'completed_retained_independent_20261211'/'AUDIT_COMPLETE.json'
    verify(filehash(audit)==AUD,'audit changed')
    status=json.loads(audit.read_bytes())
    verify(status['archive_sha256']==ZIP and status['status']=='completed_retained_text_records_independently_rechecked','audit incomplete')
    path=ROOT/'six_task_figures_completed'
    verify(filehash(path/'FIGURE_RECEIPT.json')==PRE,'source receipt changed')
    receipt=json.loads((path/'FIGURE_RECEIPT.json').read_bytes())
    verify(receipt['audit_sha256']==AUD and receipt['archive_sha256']==ZIP and receipt['repeated_responses_checked']==6912 and receipt['overlapping_primary_pairs']==0 and receipt['input_tokens_equal_for_each_shared_prompt'],'suite consistency')
    src=path/'all_checkpoint_diagnostics.csv';verify(filehash(src)==receipt['output_sha256'][src.name],'source CSV changed')
    original={(r['phase'],r['checkpoint_id'],r['task']):r for r in csv.DictReader(src.read_text().splitlines())}
    verify(len(original)==648,'source cells')
    zp,=(ROOT/'verified_exports'/'retained').glob('*.zip')
    verify(filehash(zp)==ZIP,'source archive changed')
    ids={};subsets=[];detail=[]
    with zipfile.ZipFile(zp) as z:
        files=json.loads(z.read('EXPORT_RECEIPT.json'))['files']
        def read(name):
            raw=z.read(name);verify(sha(raw)==files[name]['sha256'],'source member hash')
            return json.loads(raw)
        q=read('matched_prepared/spread_suite.json')
        verify(sha(z.read('matched_prepared/spread_suite.json'))==sha(z.read('frozen_prepared/prepared_evaluation_v2/spread_suite.json'))==SUITE,'suite hash')
        verify(len(q)==768 and len({v['task_id'] for v in q})==768,'question set')
        for role,(name,phase,model_id,depth,seen) in CONDS.items():
            for seed in SEEDS:
                mid=model_id.format(seed)
                for j,task in enumerate(TASKS):
                    o=original[phase,mid,task]
                    verify((int(o['history']),int(o['n']),int(o['retained_rounds']),int(o['external_round']))==(seed,128,depth,seen),'history identity')
                    totals=dict.fromkeys(KEYS,0)
                    for offset in [j*128,j*128+64]:
                        entries=read(f'{phase}_evaluation/responses/{mid}/spread_suite/batch_{offset:06d}.json')['rows']
                        verify(len(entries)==64,'batch length')
                        for k,row in enumerate(entries):
                            item=q[offset+k]
                            verify(all(row[key]==v for key,v in item.items()) and row['checkpoint_id']==mid and row['checkpoint_sha256']==o['checkpoint_sha256'] and row['task']==task,'response alignment')
                            verify(ids.setdefault(item['task_id'],row['input_ids'])==row['input_ids'],'input tokens changed')
                            num,fmt,strict,trunc=[row[key] for key in ('numeric_correct','format_ok','strict_correct','truncated')]
                            verify(all(type(x) is bool for x in (num,fmt,strict,trunc)) and strict==(num and fmt and not trunc) and not (num and trunc),'invalid score fields')
                            flags=[strict,num,not fmt,trunc,'####' not in row['text'],num and not fmt]
                            for key,val in zip(KEYS,flags):totals[key]+=int(val)
                            detail.append([role,seed,item['task_id'],*[int(x) for x in flags]])
                    for key in KEYS[:4]:verify(totals[key]==int(o[key+'_count']),'different cell count')
                    subsets.append(dict(policy=role,history=seed,checkpoint=mid,retained_depth=depth,external_round=seen,task=task,responses=128,**totals))
    verify(len(ids)==768 and len(detail)==11520 and len(set(tuple(x[:3]) for x in detail))==11520,'diagnostic coverage')
    save_csv('by_history.csv',subsets)
    lines=io.StringIO(newline='')
    w=csv.writer(lines,lineterminator='\n');w.writerow(['policy','history','task_id']+KEYS);w.writerows(detail)
    (HERE/'diagnostic_flags.csv.gz').write_bytes(gzip.compress(lines.getvalue().encode(),mtime=0))
    return subsets
def compact():
    file=HERE/'diagnostic_flags.csv.gz'
    verify(filehash(file)==json.loads((HERE/'verification.json').read_bytes())['files'][file.name],'compact flag digest')
    arr=list(csv.DictReader(gzip.decompress(file.read_bytes()).decode().splitlines()))
    verify(len(arr)==11520 and len(set((x['policy'],int(x['history']),x['task_id']) for x in arr))==11520,'compact identities')
    lookup={(x['policy'],int(x['history']),x['task_id']):x for x in arr}
    subsets=[]
    for role,(name,phase,model_id,depth,seen) in CONDS.items():
        for seed in SEEDS:
            for task in TASKS:
                data=[lookup[role,seed,f'spread_{task}_{k:04d}']for k in range(128)]
                verify(all(r[k] in ('0','1') for r in data for k in KEYS),'compact flags')
                totals={k:sum(int(r[k]) for r in data) for k in KEYS}
                subsets.append(dict(policy=role,history=seed,checkpoint=model_id.format(seed),retained_depth=depth,external_round=seen,task=task,responses=128,**totals))
    return subsets
def pool(subsets):
    table={}
    for task in TASKS:
        for role,(name,phase,mid,depth,external) in CONDS.items():
            selected=[x for x in subsets if x['policy']==role and x['task']==task]
            verify(sorted(x['history'] for x in selected)==SEEDS,'incomplete histories')
            counts={k:sum(x[k] for x in selected) for k in KEYS}
            verify(counts['strict_correct']+counts['correct_without_format']==counts['numeric_correct'] and counts['truncated']==0,'format or truncation')
            pct={k+'_pct':100*v/384 for k,v in counts.items()}
            table[task,role]=dict(task=task,policy=role,retained_depth=depth,external_round=external,questions=128,histories=3,responses=384,**counts,**pct)
    totals={task:{k:sum(table[task,role][k] for role in CONDS) for k in KEYS} for task in TASKS}
    verify(all(totals[k]['correct_without_format']==0 for k in list(TASKS)[:4]),'first four scoring rules diverge')
    mx=totals['decimal_max'];cp=totals['decimal_copy']
    verify(mx['strict_correct']==0 and mx['marker_missing']==1920 and cp['numeric_correct']==1920 and cp['marker_missing']==cp['format_failure'],'unexpected marker errors')
    verify(sum(k['responses']for k in table.values())==11520,'missing records')
    save_csv('numeric_and_strict.csv',list(table.values()))
    save_csv('task_totals.csv',[dict(task=t,responses=1920,**r)for t,r in totals.items()])
    return table,totals
def plot(table,totals):
    mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'six-task-panel-0.5B','text.color':'#192B3D'})
    W,H=468,253
    fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
    ink='#192B3D';grey='#536372';light='#E3E9EE';blue='#0069A2';teal='#007667';orange='#B84D0A'
    a=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0));a.set_axis_off()
    texts=[]
    def T(x,y,s,size=8.4,c=ink,align='left',bold=False):
        texts.append(a.text(x,y,s,ha=align,va='center',color=c,fontsize=size,fontweight='bold' if bold else 'normal',clip_on=False))
    def rect(x,y,w,h,c):a.add_patch(Rectangle((x,y),w,h,fc=c,ec='none',zorder=0))
    def rule(y,x=1,w=466):rect(x,y,w,.55,'#C5D0D9')
    def bar(x,y,s,n):
        rect(x-30,y,60,2.5,light)
        if n>s:rect(x-30,y,.6*n,2.5,'#EAA066')
        if s>0:rect(x-30,y,.6*s,2.5,blue)
    X=[120,196,272,348,424]
    T(3,8,'Policy',8.7,ink,bold=True)
    T(3,21,'Retained rounds',8.0,grey)
    for x,(lab,phase,mid,depth,external) in zip(X,CONDS.values()):
        T(x,8,lab,8.4,ink,'center',True)
        T(x,21,str(depth),8.4,grey,'center')
    rule(29)
    T(3,40,'A    Strict and numeric accuracy agree (%)',9.25,ink,bold=True)
    for j,(task,label) in enumerate(list(TASKS.items())[:4]):
        y=57+20*j
        T(3,y,label,8.35,ink)
        for x,role in zip(X,CONDS):
            z=table[task,role];s=z['strict_correct_pct'];n=z['numeric_correct_pct']
            T(x,y-1.7,f'{s:.1f}',8.6,ink,'center')
            bar(x,y+4.2,s,n)
    rule(130)
    T(3,141,'B    Correct values can fail the format check',9.25,ink,bold=True)
    T(277,141,'Strict %',8.25,blue,'left',True);T(322,141,'/',8.25,grey,'left');T(331,141,'Numeric %',8.25,orange,'left',True)
    for j,(task,label) in enumerate(list(TASKS.items())[4:]):
        y=160+23*j
        T(3,y,label,8.35,ink)
        for x,role in zip(X,CONDS):
            z=table[task,role];s=z['strict_correct_pct'];n=z['numeric_correct_pct']
            T(x-5,y-1.7,f'{s:.1f}',8.65,blue,'right',True)
            T(x,y-1.7,'/',8.25,grey,'center')
            T(x+5,y-1.7,f'{n:.1f}',8.65,orange,'left',True)
            bar(x,y+4.5,s,n)
    rule(196)
    mx=totals['decimal_max'];cp=totals['decimal_copy']
    T(3,207,f"Each cell pools 128 shared questions across three fixed histories. No response was truncated.",8.05,grey)
    T(3,223,'Larger decimal',8.0,ink,bold=True);T(79,223,f"All 1,920 answers omitted the #### marker. {mx['numeric_correct']:,} had the correct value.",8.0,ink)
    T(3,238,'Copy number',8.0,ink,bold=True);T(79,238,f"All 1,920 answers had the correct value. Only {cp['strict_correct']:,} used the required format.",8.0,ink)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    boxes=[t.get_window_extent(renderer) for t in texts]
    for j,b in enumerate(boxes):
        verify(0<=b.x0<=b.x1<=fig.bbox.width and 0<=b.y0<=b.y1<=fig.bbox.height,'out of page '+texts[j].get_text())
        for k,bb in enumerate(boxes[:j]):
            verify(not b.overlaps(bb),'overlap '+texts[j].get_text()+' and '+texts[k].get_text())
    out=HERE/'six_task_numeric_6p5in'
    fig.savefig(out.with_suffix('.png'),dpi=300)
    fig.savefig(out.with_suffix('.pdf'),metadata={'Title':'Strict and numeric accuracy on six arithmetic tasks','Author':'Ishan Shivansh Bangroo','CreationDate':None})
    fig.savefig(out.with_suffix('.svg'),metadata={'Date':None})
    plt.close(fig)
    with fitz.open(out.with_suffix('.pdf'))as pdf:
        pg=pdf[0]
        verify(len(pdf)==1 and pg.rect.width==W and pg.rect.height==H and not pg.get_images(),'PDF vector page')
        pg.get_pixmap(matrix=fitz.Matrix(2,2)).save(str(HERE/'proof.png'))
    with Image.open(out.with_suffix('.png'))as png:verify(png.width==1950 and abs(png.height-H/72*300)<1,'PNG size')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--from-archive',action='store_true')
    args=parser.parse_args()
    src=load() if args.from_archive else compact()
    data,totals=pool(src);plot(data,totals)
    if args.from_archive:
        result={'source_archive_sha256':ZIP,'source_audit_sha256':AUD,'source_receipt_sha256':PRE,'source_suite_sha256':SUITE,'responses':11520,'policies':5,'seeds':SEEDS,'unique_questions':768,'question_count_per_task':128,'cell_count':30,'rows_checked_against_prior_diagnostics':90,'scoring_agreement_tasks':list(TASKS)[:4],'new_model_calls':0,'inferential_tests':0,'files':{p.name:filehash(p) for p in sorted(HERE.iterdir())if p.is_file()and p.suffix in ('.gz','.csv','.png','.pdf','.svg','.py')}}
        (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
        verify(compact()==src,'standalone replication differs')
    print('All checks passed.',totals)
