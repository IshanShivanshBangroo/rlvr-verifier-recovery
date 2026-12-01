"""Render the completed, independently audited late-correction analysis.

This reporting utility performs no model calls, training, bootstrap resampling,
or selection of endpoints. It consumes the frozen analysis tables and receipts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PROTOCOL_COMMIT='140fe209a2fe4c01e720cf929d9f1719bc8dbd39'
EXPECTED_FREEZE='a0eb806f8d3cc9dd4a098d8a7eeadea0b0f022f59d517cb7a08d94b63b3c0f79'
REPOSITORY='https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery'
SEEDS=(1173,1271,1379)
BRANCHES=('clean','never_fixed','continue','rollback')
LABELS={'clean':'Clean','never_fixed':'Never corrected','continue':'Corrected continuation','rollback':'Full-state rollback'}
COLORS={'clean':'#50545A','never_fixed':'#D55E00','continue':'#0072B2','rollback':'#009E73'}
MARKERS={'clean':'D','never_fixed':'^','continue':'o','rollback':'s'}
SCHEDULE={'decimal_addition':(0,10,20,30),'decimal_subtraction':(0,30)}
TABLES=('counts','addition_contrasts','subtraction_contrasts','per_seed_tests','baseline_contrasts','recovery','incremental_costs')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def number(row,key):
    value=float(row[key])
    if not math.isfinite(value):raise ValueError(f'Nonfinite {key}')
    return value


def integer(row,key):
    value=number(row,key)
    if value!=int(value):raise ValueError(f'Nonintegral {key}')
    return int(value)


def flag(value):
    if value in (True,'True','true'):return True
    if value in (False,'False','false'):return False
    raise ValueError(f'Invalid boolean value {value!r}')


def close(value,expected,label,tolerance=1e-8):
    if abs(value-expected)>tolerance:raise ValueError(f'Inconsistent table quantity {label}')


def read_csv(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def load_verified(analysis,audit_path,run=None):
    analysis,audit_path=Path(analysis),Path(audit_path)
    receipt_path=analysis/'analysis_receipt.json'
    receipt=json.loads(receipt_path.read_text());audit=json.loads(audit_path.read_text())
    if receipt.get('status')!='complete' or receipt.get('evaluation_records')!=147456:
        raise ValueError('A completed frozen analysis receipt is required')
    if audit.get('status')!='passed' or audit.get('scoring_disagreements')!=0:
        raise ValueError('A passed independent scoring audit is required')
    if audit.get('counts')!={'evaluation':147456,'training':23040}:
        raise ValueError('Independent audit coverage differs from the fixed design')
    if audit.get('source_inputs_unchanged') is not True or audit.get('frozen_question_identity_verified') is not True:
        raise ValueError('Audit does not verify immutable source inputs and frozen question identity')
    if receipt.get('input_sha256_before')!=receipt.get('input_sha256_after'):
        raise ValueError('Analysis scientific inputs changed')
    frozen=receipt.get('frozen_input_sha256_before',{})
    if not frozen or frozen!=receipt.get('frozen_input_sha256_after') or frozen.get('FREEZE.json')!=EXPECTED_FREEZE:
        raise ValueError('Analysis is not bound to the intended immutable follow-up freeze')
    if receipt.get('source_sha256')!=frozen.get('source_bundle/analyze_late_repair.py'):
        raise ValueError('Analysis source does not match the frozen bundle')
    if audit.get('audit_source_sha256')!=frozen.get('source_bundle/audit_late_repair.py'):
        raise ValueError('Audit source does not match the frozen bundle')
    if audit.get('independent_scorer_sha256')!=frozen.get('source_bundle/independent_scoring.py'):
        raise ValueError('Independent scorer does not match the frozen bundle')
    for seed in SEEDS:
        key=f'seed_{seed}/evaluations.jsonl'
        if not audit.get('input_sha256',{}).get(key) or audit['input_sha256'][key]!=receipt['input_sha256_before'].get(key):
            raise ValueError('Analysis and independent audit refer to different responses')
    if run is not None:
        run=Path(run)
        all_hashes={**frozen,**receipt['input_sha256_before'],**audit['input_sha256']}
        for name,expected in all_hashes.items():
            if digest(run/name)!=expected:raise ValueError(f'Run bytes differ from verified receipt: {name}')
    tables={name:read_csv(analysis/(name+'.csv')) for name in TABLES}
    source_hashes={name+'.csv':digest(analysis/(name+'.csv')) for name in TABLES}
    source_hashes.update({'analysis_receipt.json':digest(receipt_path),'independent_audit.json':digest(audit_path)})
    state={'tables':tables,'analysis_receipt':receipt,'audit':audit,'source_hashes':source_hashes,
        'raw_files_reverified':run is not None}
    validate_tables(state)
    return state


def validate_tables(state):
    tables=state['tables'];index={}
    expected={(s,b,t,r) for s in SEEDS for b in BRANCHES for t,rounds in SCHEDULE.items() for r in rounds}
    for row in tables['counts']:
        key=(integer(row,'seed'),row['branch'],row['task'],integer(row,'followup_round'))
        if key in index or key not in expected or integer(row,'questions')!=2048:raise ValueError('Invalid count-table identity')
        for metric in ('strict_correct','numeric_correct','format_ok','truncated'):
            count=integer(row,metric+'_count')
            if not 0<=count<=2048:raise ValueError('Count outside denominator')
            close(number(row,metric+'_rate'),count/2048,'count/rate')
        if integer(row,'strict_correct_count')>min(integer(row,'numeric_correct_count'),integer(row,'format_ok_count')):
            raise ValueError('Strict success exceeds numeric or format counts')
        if integer(row,'numeric_correct_count')+integer(row,'truncated_count')>2048:raise ValueError('Censored numeric success')
        index[key]=row
    if set(index)!=expected:raise ValueError('Incomplete scheduled counts')
    state['count_index']=index
    mean=lambda b,t,r:sum(number(index[s,b,t,r],'strict_correct_rate') for s in SEEDS)/3
    addition={r['contrast']:r for r in tables['addition_contrasts']}
    subtraction={r['contrast']:r for r in tables['subtraction_contrasts']}
    if len(addition)!=len(tables['addition_contrasts']) or len(subtraction)!=1 or len(tables['subtraction_contrasts'])!=1:raise ValueError('Duplicate/missing contrasts')
    for row in list(addition.values())+list(subtraction.values()):
        if integer(row,'question_units')!=2048 or integer(row,'fixed_training_seeds')!=3 or integer(row,'bootstrap_resamples')!=19999:
            raise ValueError('Uncertainty metadata differs from frozen analysis')
        lo,hi=number(row,'bootstrap_95_low_pp'),number(row,'bootstrap_95_high_pp')
        if lo>hi:raise ValueError('Reversed confidence interval')
        number(row,'difference_pp')
    primary=addition['rollback_minus_continue_endpoint']
    if primary['role']!='primary' or sum(r['role']=='primary' for r in addition.values())!=1:raise ValueError('Primary identity differs')
    close(number(primary,'difference_pp'),100*(mean('rollback','decimal_addition',30)-mean('continue','decimal_addition',30)),'primary endpoint')
    for key in ('difference_pp','bootstrap_95_low_pp','bootstrap_95_high_pp','hoeffding_95_low_pp','hoeffding_95_high_pp'):
        close(number(primary,key),float(state['analysis_receipt']['primary'][key]),'receipt primary '+key)
    half=100*math.sqrt(2*math.log(40)/2048)
    close(number(primary,'hoeffding_95_high_pp')-number(primary,'difference_pp'),half,'Hoeffding bound')
    close(number(primary,'difference_pp')-number(primary,'hoeffding_95_low_pp'),half,'Hoeffding bound')
    weights=(1/6,1/3,1/3,1/6);gaps={}
    for branch in ('continue','rollback','never_fixed'):
        gaps[branch]=100*sum(w*(mean('clean','decimal_addition',r)-mean(branch,'decimal_addition',r)) for w,r in zip(weights,(0,10,20,30)))
        close(number(addition[branch+'_time_averaged_deficit_below_clean'],'difference_pp'),gaps[branch],'trajectory deficit')
        for r in (0,10,20,30):
            close(number(addition[f'clean_minus_{branch}_round_{r}'],'difference_pp'),
                100*(mean('clean','decimal_addition',r)-mean(branch,'decimal_addition',r)),'trajectory check')
    close(number(addition['rollback_minus_continue_time_averaged_deficit'],'difference_pp'),gaps['rollback']-gaps['continue'],'paired trajectory gap')
    close(number(addition['never_fixed_minus_clean_endpoint'],'difference_pp'),100*(mean('never_fixed','decimal_addition',30)-mean('clean','decimal_addition',30)),'faulty endpoint')
    close(number(addition['pre_fault_minus_faulty_at_fresh_baseline'],'difference_pp'),100*(mean('rollback','decimal_addition',0)-mean('continue','decimal_addition',0)),'own baseline')
    close(number(subtraction['rollback_minus_continue_subtraction_endpoint'],'difference_pp'),100*(mean('rollback','decimal_subtraction',30)-mean('continue','decimal_subtraction',30)),'subtraction endpoint')
    tests={integer(r,'seed'):r for r in tables['per_seed_tests']}
    if set(tests)!=set(SEEDS) or len(tests)!=len(tables['per_seed_tests']):raise ValueError('Incomplete seed tests')
    for seed,row in tests.items():
        for branch,key in [('rollback','rollback_correct'),('continue','continue_correct')]:
            if integer(row,key)!=integer(index[seed,branch,'decimal_addition',30],'strict_correct_count'):raise ValueError('Seed endpoint count differs')
        lo,ro=integer(row,'rollback_only'),integer(row,'continue_only')
        if lo+ro!=integer(row,'discordant') or lo-ro!=integer(row,'rollback_correct')-integer(row,'continue_correct'):raise ValueError('Paired discordance differs')
        close(number(row,'difference_pp'),100*(lo-ro)/2048,'seed difference')
        if not 0<=number(row,'exact_mcnemar_p')<=number(row,'holm_adjusted_p_three_seed_family')<=1:raise ValueError('Invalid seed-test p values')
    baseline={(integer(r,'seed'),r['contrast']):r for r in tables['baseline_contrasts']}
    if set(baseline)!={(s,c) for s in SEEDS for c in ('clean_minus_faulty','pre_fault_minus_faulty')} or len(tables['baseline_contrasts'])!=6:raise ValueError('Baseline table incomplete')
    for (seed,contrast),row in baseline.items():
        left='clean' if contrast=='clean_minus_faulty' else 'rollback'
        difference=100*(number(index[seed,left,'decimal_addition',0],'strict_correct_rate')-number(index[seed,'continue','decimal_addition',0],'strict_correct_rate'))
        close(number(row,'difference_pp'),difference,'seed baseline')
    gate=all(number(baseline[s,'clean_minus_faulty'],'difference_pp')>5 for s in SEEDS)
    if gate is not state['analysis_receipt']['discovery_gate']:raise ValueError('Fresh gate disagrees with receipt')
    recovery={(integer(r,'seed'),r['branch']):r for r in tables['recovery']}
    if set(recovery)!={(s,b) for s in SEEDS for b in ('continue','rollback')} or len(tables['recovery'])!=6:raise ValueError('Recovery table incomplete')
    for (seed,branch),row in recovery.items():
        if flag(row['all_seed_discovery_gate'])!=gate:raise ValueError('Inconsistent recovery gate')
        if not gate and row['status']!='not_assessed':raise ValueError('Recovery assigned after failed gate')
        if row['status'] not in ('not_assessed','right_censored','operationally_recovered'):raise ValueError('Unknown recovery status')
        if gate:
            gaps=[number(index[seed,'clean','decimal_addition',r],'strict_correct_rate')-
                number(index[seed,branch,'decimal_addition',r],'strict_correct_rate') for r in (0,10,20,30)]
            starts=[j for j in (0,1) if all(value<=.05 for value in gaps[j:j+3])]
            if starts:
                start=starts[0]
                if row['status']!='operationally_recovered' or integer(row,'first_qualifying_observed_round')!=10*start or integer(row,'confirmation_round')!=10*(start+2):
                    raise ValueError('Recovery table disagrees with observed fixed schedule')
            elif row['status']!='right_censored' or integer(row,'censor_round')!=30:
                raise ValueError('Incomplete operational recovery must be censored at 30')
    costs={(integer(r,'seed'),r['branch']):r for r in tables['incremental_costs']}
    if set(costs)!={(s,b) for s in SEEDS for b in BRANCHES} or len(tables['incremental_costs'])!=12:raise ValueError('Cost table incomplete')
    for row in costs.values():
        if integer(row,'rollout_rounds')!=30 or not 0<=integer(row,'optimizer_updates')<=30:raise ValueError('Invalid rollout/update count')
        if integer(row,'generated_tokens')<=0:raise ValueError('Missing generated tokens')
        for key in ('generation_seconds','update_seconds','elapsed_seconds','evaluation_seconds'):
            if number(row,key)<0:raise ValueError('Negative measured time')
    state.update(addition=addition,subtraction=subtraction,tests=tests,baseline=baseline,recovery=recovery,costs=costs,gate=gate,mean=mean)


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
        'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'xtick.labelsize':9,'ytick.labelsize':9,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white'})


def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=350,bbox_inches='tight',pad_inches=.16)
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


def interval(ax,row,y,color):
    point=number(row,'difference_pp');lo=number(row,'bootstrap_95_low_pp');hi=number(row,'bootstrap_95_high_pp')
    ax.plot([lo,hi],[y,y],color=color,lw=2.3,solid_capstyle='round',zorder=3)
    ax.plot([lo,lo],[y-.08,y+.08],color=color,lw=1.2)
    ax.plot([hi,hi],[y-.08,y+.08],color=color,lw=1.2)
    ax.plot(point,y,'o',color=color,ms=6,zorder=4)


def render_trajectories(s,out):
    fig,axes=plt.subplots(1,3,figsize=(11.4,4.4),sharey=True)
    all_values=[]
    for ax,seed in zip(axes,SEEDS):
        for branch in BRANCHES:
            values=[100*number(s['count_index'][seed,branch,'decimal_addition',r],'strict_correct_rate') for r in (0,10,20,30)]
            all_values+=values
            ax.plot((0,10,20,30),values,color=COLORS[branch],marker=MARKERS[branch],ms=5,
                lw=1.8,linestyle='--' if branch=='clean' else '-',label=LABELS[branch])
        ax.set(title=f'Seed {seed}',xlabel='Rounds after intervention',xticks=[0,10,20,30])
        ax.grid(axis='y',color='#E4E7EB',lw=.7);ax.set_axisbelow(True)
    lower=max(0,5*math.floor(min(all_values)/5)-5);upper=min(100,5*math.ceil(max(all_values)/5)+5)
    axes[0].set_ylim(lower,upper);axes[0].set_ylabel('Strict addition accuracy (%)')
    fig.suptitle('Corrected continuation reached higher final accuracy in all three histories',y=1.0,fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.08),ncol=2,frameon=False)
    fig.text(.5,.01,'2,048 shared fresh questions per check. Rollback round 0 is immediately after restoration.\nLines connect scheduled observations; they do not identify the unobserved path.',ha='center',fontsize=8.5,color='#444444')
    fig.subplots_adjust(bottom=.31,wspace=.12,top=.86)
    save(fig,out,'addition_trajectories')


def render_endpoint(s,out):
    fig,(ax,notes)=plt.subplots(1,2,figsize=(11.2,4.4),gridspec_kw={'width_ratios':[1.05,1.3]})
    primary=s['addition']['rollback_minus_continue_endpoint']
    ax.axvline(0,color='#777777',lw=.9,linestyle='--')
    ax.plot([number(primary,'hoeffding_95_low_pp'),number(primary,'hoeffding_95_high_pp')],[0,0],color='#ACB3BB',lw=5,zorder=1)
    interval(ax,primary,0,COLORS['continue'])
    for y,seed in enumerate(SEEDS,1):
        ax.plot(number(s['tests'][seed],'difference_pp'),y,'o',mfc='white',mec='#555555',ms=6)
    ax.set_yticks(range(4),['Three-seed mean']+[f'Seed {seed}' for seed in SEEDS]);ax.set_ylim(3.55,-.6)
    ax.set_xlabel('Rollback minus continuation (percentage points)')
    ax.grid(axis='x',color='#EEEEEE',lw=.6);ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([0],[0],color=COLORS['continue'],lw=2.3,label='95% question bootstrap'),
        Line2D([0],[0],color='#ACB3BB',lw=5,label='95% Hoeffding sensitivity')],loc='lower left',bbox_to_anchor=(0,-.35),frameon=False,fontsize=8.5)
    notes.set_xlim(0,1);notes.set_ylim(ax.get_ylim());notes.axis('off')
    notes.text(0,0,f"{number(primary,'difference_pp'):+.3f} pp\n95% question interval {ci_text(primary)}",va='center',fontsize=10)
    for y,seed in enumerate(SEEDS,1):
        row=s['tests'][seed]
        notes.text(0,y,f"{integer(row,'rollback_correct'):,} vs {integer(row,'continue_correct'):,} correct / 2,048\n"
            f"{integer(row,'discordant')} discordant pairs; Holm p = {number(row,'holm_adjusted_p_three_seed_family'):.4g}",va='center',fontsize=9)
    fig.suptitle('Corrected continuation finished 1.63 points above rollback',fontsize=13,y=.99)
    fig.text(.5,.005,'Intervals condition on the same three trained policy pairs. Seed points are descriptive; paired tests form one Holm family.\nPositive values favor rollback. A zero-crossing interval does not establish equivalence.',ha='center',fontsize=8.3,color='#444444')
    fig.subplots_adjust(left=.14,right=.99,bottom=.25,top=.85,wspace=.13)
    save(fig,out,'primary_endpoint')


def render_deficits(s,out):
    fig,ax=plt.subplots(figsize=(9.5,4.5))
    keys=['continue_time_averaged_deficit_below_clean','rollback_time_averaged_deficit_below_clean',
        'never_fixed_time_averaged_deficit_below_clean','rollback_minus_continue_time_averaged_deficit']
    labels=['Continuation below clean','Rollback below clean','Never corrected below clean','Rollback minus continuation\npaired deficit difference']
    for y,(key,color) in enumerate(zip(keys,[COLORS['continue'],COLORS['rollback'],COLORS['never_fixed'],'#6A4C93'])):
        interval(ax,s['addition'][key],y,color)
    ax.axvline(0,color='#777777',ls='--',lw=.8);ax.axhline(2.5,color='#D8DDE3',lw=.8)
    ax.set(yticks=range(4),yticklabels=labels,ylim=(3.6,-.6),xlabel='Time-averaged accuracy deficit (percentage points)')
    ax.grid(axis='x',color='#EEEEEE',lw=.6);ax.set_axisbelow(True)
    fig.suptitle('Rollback had a smaller time-averaged deficit below clean',fontsize=13,y=.99)
    fig.text(.5,.01,'Normalized trapezoid over rounds 0, 10, 20 and 30; negative values are retained.\nBars show pointwise 95% question-bootstrap intervals conditional on three histories.\nFor the bottom paired contrast, negative values favor rollback. This measure includes immediate restoration.',ha='center',fontsize=8.4,color='#444444')
    fig.subplots_adjust(left=.32,right=.97,top=.85,bottom=.24)
    save(fig,out,'time_averaged_deficits')


def render_costs(s,out):
    fig,axes=plt.subplots(2,2,figsize=(9.4,7))
    specs=[('generated_tokens',1000,'Generated training tokens (thousands)'),('optimizer_updates',1,'Actual optimizer updates'),
        ('elapsed_seconds',60,'Recorded training-round time (minutes)'),('evaluation_seconds',60,'Evaluation time (minutes)')]
    labels=['Clean','Never\ncorrected','Continue','Rollback']
    for ax,(key,divisor,label) in zip(axes.flat,specs):
        values=[sum(number(s['costs'][seed,b],key) for seed in SEEDS)/divisor for b in BRANCHES]
        bars=ax.bar(range(4),values,color=[COLORS[b] for b in BRANCHES],width=.64)
        ax.set_xticks(range(4),labels);ax.set_ylabel(label);ax.grid(axis='y',color='#E4E7EB',lw=.6);ax.set_axisbelow(True)
        ax.set_ylim(0,max(values)*1.18 if max(values) else 1)
        for bar,value in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+max(values)*.025,
                f'{value:.0f}' if key=='optimizer_updates' else f'{value:.2f}',ha='center',va='bottom',fontsize=8.5)
    fig.suptitle('Equal rollout rounds used different amounts of computation',fontsize=13,y=.99)
    fig.text(.5,.015,'Totals across the same three seeds. Each branch received 90 rollout rounds in total.\nTraining-round time and its generation/update components are alternative summaries.\nThe original training history, setup, restore and export costs are outside these incremental totals.',ha='center',fontsize=8.4,color='#444444')
    fig.subplots_adjust(left=.1,right=.98,top=.91,bottom=.18,hspace=.38,wspace=.3)
    save(fig,out,'measured_costs')



def render_aggregate_trajectory(s,out):
    fig,(ax,notes)=plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={'width_ratios':[3.2,1.25]})
    rounds=(0,10,20,30)
    for branch in BRANCHES:
        values=np.array([[100*number(s['count_index'][seed,branch,'decimal_addition',r],'strict_correct_rate') for r in rounds] for seed in SEEDS])
        for row in values:
            ax.plot(rounds,row,color=COLORS[branch],alpha=.22,lw=1,marker=MARKERS[branch],ms=3)
        means=values.mean(axis=0)
        ax.plot(rounds,means,color=COLORS[branch],lw=2.8,marker=MARKERS[branch],ms=6,
                linestyle='--' if branch=='clean' else '-',label=LABELS[branch])
    ax.set(xlabel='Rounds after late intervention',ylabel='Strict addition accuracy (%)',xticks=rounds,ylim=(65,97))
    ax.grid(axis='y',color='#E4E7EB',lw=.7);ax.set_axisbelow(True)
    notes.axis('off')
    notes.text(0,.92,'Mean accuracy at round 30',fontsize=10.5,weight='bold')
    for y,branch in zip((.75,.59,.43,.27),('clean','continue','rollback','never_fixed')):
        notes.text(0,y,LABELS[branch],fontsize=10,color=COLORS[branch],weight='bold')
        notes.text(0,y-.065,f"{100*s['mean'](branch,'decimal_addition',30):.2f}%",fontsize=15,color=COLORS[branch])
    fig.suptitle('Addition accuracy fell further under continued faulty rewards',fontsize=13,y=.98)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.12),ncol=2,frameon=False,fontsize=9)
    fig.text(.5,.025,'Thick lines show means across three existing histories; faint lines show each history.\n2,048 fresh addition questions per check. Round 0 is immediately after intervention; no interpolation-based recovery claim.',ha='center',fontsize=8.5,color='#444444')
    fig.subplots_adjust(left=.08,right=.99,bottom=.31,top=.85,wspace=.2)
    save(fig,out,'aggregate_addition_trajectory')


def render_recovery_timeline(s,out):
    fig,ax=plt.subplots(figsize=(12,5.7))
    labels=[]
    for y,(seed,branch) in enumerate((s,b) for s in SEEDS for b in ('rollback','continue')):
        row=s['recovery'][seed,branch]
        labels.append(f'{seed}  {LABELS[branch]}')
        color=COLORS[branch]
        ax.plot((0,30),(y,y),color='#DDE2E7',lw=1.1,zorder=0)
        for r in (0,10,20,30):
            deficit=100*(number(s['count_index'][seed,'clean','decimal_addition',r],'strict_correct_rate')-number(s['count_index'][seed,branch,'decimal_addition',r],'strict_correct_rate'))
            qualified=deficit<=5
            ax.plot(r,y,'o',ms=8,mec=color,mfc=color if qualified else 'white',mew=1.5,zorder=2)
        if row['status']=='operationally_recovered':
            first=integer(row,'first_qualifying_observed_round');confirmed=integer(row,'confirmation_round')
            ax.plot([first,confirmed],[y,y],color=color,lw=3,alpha=.6,zorder=1)
            ax.plot(first,y,'*',ms=17,mec='white',mfc=color,mew=.6,zorder=3)
            ax.plot(confirmed,y,'D',ms=9,mec='white',mfc=color,mew=.6,zorder=3)
            message=f'First qualifying check {first}; confirmed {confirmed}'
        else:
            ax.annotate('',xy=(31.4,y),xytext=(30.35,y),arrowprops={'arrowstyle':'->','color':color,'lw':1.8})
            message='Right-censored at 30; fewer than three qualifying checks'
        ax.text(33,y,message,va='center',fontsize=8.9,color='#333333')
    ax.set(yticks=range(6),yticklabels=labels,xticks=(0,10,20,30),xlabel='Rounds after late intervention',xlim=(-1.3,70),ylim=(5.65,-.65))
    ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_bounds(0,30)
    ax.tick_params(axis='y',length=0)
    for r in (0,10,20,30):ax.axvline(r,color='#EEF0F2',lw=.7,zorder=0)
    handles=[Line2D([0],[0],marker='o',color='none',mec='#555555',mfc='#555555',label='Deficit no more than 5 points'),
        Line2D([0],[0],marker='o',color='none',mec='#555555',mfc='white',label='Deficit greater than 5 points'),
        Line2D([0],[0],marker='*',color='none',mec='#555555',mfc='#555555',markersize=10,label='First qualifying check'),
        Line2D([0],[0],marker='D',color='none',mec='#555555',mfc='#555555',label='Third check confirms criterion')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.105),ncol=2,frameon=False,fontsize=8.5)
    fig.suptitle('Rollback met the three-check recovery criterion earlier',fontsize=13,y=.98)
    fig.text(.5,.022,'Recovery requires a deficit no greater than 5 points from simultaneous clean accuracy at three consecutive scheduled checks.\nRollback first qualifies immediately after restoration. This operational rule does not establish equivalence or permanent recovery.',ha='center',fontsize=8.4,color='#444444')
    fig.subplots_adjust(left=.25,right=.99,bottom=.3,top=.88)
    save(fig,out,'operational_recovery_timeline')


def ci_text(row):
    return f"[{number(row,'bootstrap_95_low_pp'):.3f}, {number(row,'bootstrap_95_high_pp'):.3f}]"


def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(map(str,row))+' |' for row in rows])


def result_report(s,out):
    p=s['addition']['rollback_minus_continue_endpoint'];lo=number(p,'bootstrap_95_low_pp');hi=number(p,'bootstrap_95_high_pp')
    interpretation=('The conditional question interval favors rollback at this endpoint.' if lo>0 else
        'The conditional question interval favors continuation at this endpoint.' if hi<0 else
        'The conditional question interval crosses zero and does not resolve the direction of the endpoint difference.')
    text=['# Late verifier correction after extended fault exposure','',
        'This completed follow-up reuses three existing trained source histories. The intervention time was selected after the earlier results were observed; its protocol and analysis were then frozen before new held-out responses. The estimates describe the three selected policy pairs and question generator. They do not establish a population effect over new training seeds or other models.','',
        '## Frozen primary result','',
        f"After 30 additional rollout rounds, strict addition accuracy averaged {100*s['mean']('rollback','decimal_addition',30):.3f}% for rollback and {100*s['mean']('continue','decimal_addition',30):.3f}% for corrected continuation. The paired difference was **{number(p,'difference_pp'):+.3f} percentage points**, with a 95% conditional question-bootstrap interval of **{ci_text(p)}**. The Hoeffding sensitivity interval was [{number(p,'hoeffding_95_low_pp'):.3f}, {number(p,'hoeffding_95_high_pp'):.3f}] points.",'',
        interpretation+' These intervals do not establish equivalence. The question analysis uses 2,048 shared identities, preserving the complete three-seed vector; 6,144 seed-question outcomes are not independent sampling units.','',
        markdown_table(['Seed','Rollback correct','Continuation correct','Difference, pp','Discordant pairs','Exact McNemar p','Holm p'],
            [[seed,integer(s['tests'][seed],'rollback_correct'),integer(s['tests'][seed],'continue_correct'),
              f"{number(s['tests'][seed],'difference_pp'):+.3f}",integer(s['tests'][seed],'discordant'),
              f"{number(s['tests'][seed],'exact_mcnemar_p'):.6g}",f"{number(s['tests'][seed],'holm_adjusted_p_three_seed_family'):.6g}"] for seed in SEEDS]),'',
        'Every seed-specific accuracy denominator is 2,048. The three addition tests form one secondary Holm family.','',
        '![Frozen primary endpoint](primary_endpoint.png)','',
        '## Fresh baseline and recovery eligibility','',
        markdown_table(['Seed','Clean minus faulty, pp','95% question interval','Pre-fault minus faulty, pp','95% question interval'],
            [[seed,f"{number(s['baseline'][seed,'clean_minus_faulty'],'difference_pp'):.3f}",ci_text(s['baseline'][seed,'clean_minus_faulty']),
              f"{number(s['baseline'][seed,'pre_fault_minus_faulty'],'difference_pp'):.3f}",ci_text(s['baseline'][seed,'pre_fault_minus_faulty'])] for seed in SEEDS]),'',
        'The clean-control gap and change from the model’s own pre-fault state answer different questions. The restored round-zero checkpoint supplies the latter baseline through fresh responses.','',
        ('All three fresh clean-minus-faulty gaps exceeded five points, so the operational recovery criterion was eligible for assessment.' if s['gate'] else
         'At least one fresh clean-minus-faulty gap did not exceed five points. The fixed eligibility gate failed, so recovery time was not assessed for either strategy in any seed. All endpoints remain included.'),'',
        markdown_table(['Seed','Strategy','Status','First qualifying check','Confirmation check','Censor round'],
            [[seed,LABELS[b],s['recovery'][seed,b]['status'],s['recovery'][seed,b]['first_qualifying_observed_round'] or 'NA',
              s['recovery'][seed,b]['confirmation_round'] or 'NA',s['recovery'][seed,b]['censor_round'] or 'NA'] for seed in SEEDS for b in ('continue','rollback')]),'',
        'Operational recovery requires three consecutive scheduled checks within five points of simultaneous clean accuracy. A reported first check at zero is immediately after restoration; a first check at ten bounds onset to (0, 10]. Confirmation is separate from onset. These pointwise checks do not establish simultaneous equivalence or permanent recovery.','',
        '![Observed addition trajectories](addition_trajectories.png)','',
        '![Mean addition trajectory across the fixed histories](aggregate_addition_trajectory.png)','',
        '![Operational recovery and censoring](operational_recovery_timeline.png)','',
        '## Prespecified supporting results','',
        markdown_table(['Quantity','Estimate, pp','95% conditional question interval'],
            [[label,f"{number(s['addition'][key],'difference_pp'):+.3f}",ci_text(s['addition'][key])] for label,key in
             [('Continuation time-averaged deficit below clean','continue_time_averaged_deficit_below_clean'),
              ('Rollback time-averaged deficit below clean','rollback_time_averaged_deficit_below_clean'),
              ('Never-corrected time-averaged deficit below clean','never_fixed_time_averaged_deficit_below_clean'),
              ('Rollback minus continuation in time-averaged deficit','rollback_minus_continue_time_averaged_deficit'),
              ('Final never-corrected minus clean addition accuracy','never_fixed_minus_clean_endpoint')]]+
            [['Final rollback minus continuation subtraction accuracy',f"{number(s['subtraction']['rollback_minus_continue_subtraction_endpoint'],'difference_pp'):+.3f}",
              ci_text(s['subtraction']['rollback_minus_continue_subtraction_endpoint'])]]),'',
        'The time-averaged deficit uses the fixed normalized trapezoid weights 1/6, 1/3, 1/3 and 1/6 at rounds 0, 10, 20 and 30. Negative values are retained. Its paired strategy contrast includes the immediate restoration effect. These secondary intervals are pointwise and do not carry a familywise significance claim or replace the primary endpoint.','',
        '![Time-averaged performance deficits](time_averaged_deficits.png)','',
        '## Measured incremental costs','',
        markdown_table(['Seed','Branch','Updates / 30 rounds','Training tokens','Generation + update, min','Recorded round time, min','Evaluation, min'],
            [[seed,LABELS[b],integer(s['costs'][seed,b],'optimizer_updates'),f"{integer(s['costs'][seed,b],'generated_tokens'):,}",
              f"{(number(s['costs'][seed,b],'generation_seconds')+number(s['costs'][seed,b],'update_seconds'))/60:.2f}",
              f"{number(s['costs'][seed,b],'elapsed_seconds')/60:.2f}",f"{number(s['costs'][seed,b],'evaluation_seconds')/60:.2f}"] for seed in SEEDS for b in BRANCHES]),'',
        'Generation and update time are shown together as one component summary. Recorded round time is an alternative summary and must not be added to those components. Evaluation is counted once per call. These totals omit setup, restore, export and the already incurred original history. Equal rollout rounds do not imply equal tokens, updates or elapsed time.','',
        '![Measured incremental resource use](measured_costs.png)','',
        '## Verification and interpretation limits','',
        'All twelve trajectories, 360 new rollout rounds, 23,040 training responses and 147,456 scheduled evaluation responses are represented in the passed receipts. Independent exact scoring recorded zero disagreements. These counts include repeated evaluations and are not counts of independent training repetitions.','',
        'The study uses one pinned small model, one numerical fault, three selected source histories and a fixed thirty-round repair budget. Full-state rollback jointly restores weights, optimizer, scheduler, random state and data position, retaining fewer training rounds. The experiment compares complete strategies and does not isolate a restored component. The original primary result and its failed discovery gate remain unchanged.','',
        f"Protocol source [commit {PROTOCOL_COMMIT[:7]}]({REPOSITORY}/commit/{PROTOCOL_COMMIT}). Preparation SHA-256 `{EXPECTED_FREEZE}`. The reporting program was added after launch and changes no frozen analysis. It reads the passed audit, completed analysis and complete fixed tables, with no new model calls or statistical resampling. Input and output hashes are recorded in `render_receipt.json`.",'',
        ('The underlying run files were also rehashed against the receipts during rendering.' if s['raw_files_reverified'] else
         'Rendering verified matching audit/analysis source hashes and table consistency. The underlying large raw files were not reread by this rendering invocation.'),'']
    (out/'FOLLOWUP_RESULTS.md').write_text('\n'.join(text))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--run',type=Path,help='Optional complete run directory for raw-byte re-verification')
    args=parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):raise ValueError('Use a new output directory; existing results are preserved')
    state=load_verified(args.analysis,args.audit,args.run)
    args.out.mkdir(parents=True,exist_ok=True);style()
    render_trajectories(state,args.out);render_endpoint(state,args.out)
    render_deficits(state,args.out);render_costs(state,args.out)
    render_aggregate_trajectory(state,args.out);render_recovery_timeline(state,args.out);result_report(state,args.out)
    for name,expected in state['source_hashes'].items():
        path=args.audit if name=='independent_audit.json' else args.analysis/name
        if digest(path)!=expected:raise RuntimeError('Source table or receipt changed during rendering')
    outputs={p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(args.out.iterdir()) if p.is_file()}
    receipt={'status':'rendered_from_completed_verified_analysis','protocol_commit':PROTOCOL_COMMIT,
        'freeze_sha256':EXPECTED_FREEZE,'reporting_source_sha256':digest(__file__),
        'scientific_inputs_unchanged':True,'input_sha256':state['source_hashes'],'outputs':outputs,
        'raw_files_reverified':state['raw_files_reverified'],'model_calls':0,'training_updates':0,
        'new_statistical_resampling':0,'new_or_selected_endpoints':0,
        'verification_scope':'Passed audit and completed analysis identities, exact scheduled table coverage, arithmetic consistency and rendering provenance; optional raw-byte readback.'}
    (args.out/'render_receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':receipt['status'],'out':str(args.out.resolve()),'files':list(outputs)},indent=2))


if __name__=='__main__':main()
