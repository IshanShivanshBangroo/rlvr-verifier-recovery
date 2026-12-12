"""Private dependency gate and bounded counter-arm execution. No background launch on import."""
from __future__ import annotations
import argparse,fcntl,json,os,shutil,subprocess,sys,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
from common import *
from snapshot import backup


def dependency_state(chain,pipeline):
    values=[]
    for path in (chain,pipeline):
        if not Path(path).exists():values.append(None);continue
        value=read(path);status=str(value.get('status',''))
        require(status and not any(word in status.lower() for word in ('failed','paused','error','cancelled','stopped')),'Dependency stopped: '+str(path)+' '+status)
        values.append(value)
    ready=all(values) and values[0].get('status')=='completed_both_audited' and values[1].get('status')=='completed_audited_analyzed'
    return bool(ready),values


def wait_dependencies(chain,pipeline,hours,status_path,poll_seconds=30):
    require(0<hours<=12,'Dependency wait must be positive and at most12hours')
    started=time.monotonic()
    while True:
        ready,values=dependency_state(chain,pipeline)
        atomic_json(status_path,{'status':'dependencies_ready' if ready else 'waiting_dependencies','checked_utc':datetime.now(timezone.utc).isoformat(),'dependency_statuses':[None if v is None else v['status'] for v in values]})
        if ready:return values[1]
        require(time.monotonic()-started<hours*3600,'Dependency gate reached its fixed12hour-or-shorter limit')
        time.sleep(min(poll_seconds,max(.01,hours*3600-(time.monotonic()-started))))


def freeze_plan(package,protocol,persistent):
    files={p.name:sha(p) for p in sorted(package.glob('*.py')) if not p.name.startswith('test_')}
    plan={'stage':'private_mechanism_extension_before_dependency_gate','code_sha256':files,'protocol_sha256':sha(protocol),
          'seeds':SEEDS,'branches':ARMS,'qualification_master':2026120402,'bootstrap_seeds':[2026120411,2026120412]}
    target=persistent/'PLAN_FREEZE.json'
    if target.exists():
        existing=read(target);require({k:v for k,v in existing.items() if k!='frozen_utc'}==plan,'Installed code/protocol changed after first queue attempt')
    else:atomic_json(target,{**plan,'frozen_utc':datetime.now(timezone.utc).isoformat()})
    return plan


def launch(args):
    package=Path(__file__).resolve().parent;work=args.work_root.resolve();persistent=args.backup_root.resolve();prepared=args.prepared.resolve()
    for p in (work,persistent,prepared):private_output(p)
    require(all(a!=b and a not in b.parents and b not in a.parents for a,b in ((work,persistent),(prepared,work),(prepared,persistent))),'Prepared, work and backup roots must be separate')
    require(0<args.max_hours<=6,'Extension budget must be positive and at most6hours')
    protected=[args.parent_prepared.resolve(),args.chain_status.resolve().parent,args.pipeline_status.resolve().parent]
    if args.source_run:protected.append(args.source_run.resolve())
    if args.comparator_run:protected.append(args.comparator_run.resolve())
    for p in (work,persistent,prepared):disjoint_output(p,protected)
    work.mkdir(parents=True,exist_ok=True);persistent.mkdir(parents=True,exist_ok=True)
    lock=(work/'.launcher.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=None;parent_locks=[];status=work/'launcher_status.json';logs=persistent/'logs';logs.mkdir(exist_ok=True)
    def save(value):atomic_json(status,value);atomic_json(persistent/'launcher_status.json',value)
    def step(label,command,deadline=None):
        log=logs/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+label+'.log')
        save({'status':'running','phase':label,'log':str(log),'freeze_sha256':sha(prepared/'FREEZE.json')})
        remaining=None if deadline is None else max(.001,deadline-time.monotonic())
        with log.open('xb') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=remaining,
                env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'})
        return log
    try:
        freeze_plan(package,args.protocol.resolve(),persistent)
        pipeline=wait_dependencies(args.chain_status,args.pipeline_status,args.wait_hours,status)
        comparator=Path(args.comparator_run or pipeline['repair_run']).resolve();source=Path(args.source_run or pipeline['source_run']).resolve()
        for p in (work,persistent,prepared):disjoint_output(p,[source,comparator,args.parent_prepared])
        require(str(comparator)==pipeline['repair_run'] and str(source)==pipeline['source_run'],'Explicit inputs disagree with completed pipeline')
        require(pipeline.get('repair_freeze_sha256')==sha(args.parent_prepared/'FREEZE.json'),'Completed pipeline repair freeze mismatch')
        require(pipeline.get('analysis_receipt_sha256')==sha(comparator/'analysis/analysis_receipt.json'),'Completed pipeline analysis receipt mismatch')
        # Hold parent write locks so an accidental simultaneous resume cannot mutate reused evidence.
        paths=[comparator.parents[1]/'.pipeline.lock',comparator.parent/'.launcher.lock',comparator/'.run.lock',*args.parent_lock]
        for path in dict.fromkeys(map(Path,paths)):
            require(path.exists(),'Expected parent lock is absent: '+str(path))
            handle=path.open('a+');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);parent_locks.append(handle)
        args.gpu_lock.parent.mkdir(parents=True,exist_ok=True);gpu_lock=args.gpu_lock.open('a+');fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not prepared.exists():
            from prepare import prepare
            prepare(args.parent_prepared,source,comparator,args.protocol,prepared,persistent/'PLAN_FREEZE.json')
        freeze_plan(package,args.protocol.resolve(),persistent)
        verify(prepared,source,comparator)
        parent=parent_module(prepared);parent_launch=parent_module(prepared,'launch_colab')
        run=work/'run';qualification=work/'qualification';snapshots=persistent/'snapshots'
        if not run.exists() and (snapshots/'LATEST.json').exists():parent_launch.restore(prepared,run,persistent)
        if not qualification.exists() and (persistent/'qualification').exists():parent_launch.restore_qualification(prepared,persistent/'qualification',qualification)
        code=prepared/'source_bundle';base=[sys.executable,'-B','-u',str(code/'runner.py')]
        common=['--prepared',str(prepared),'--source-run',str(source),'--comparator-run',str(comparator)]
        # A completed analysis is verified and exported without a second model call.
        complete=(run/'manifest.json').exists() and read(run/'manifest.json').get('status')=='completed'
        need_gpu=not complete or not (qualification/'qualification.json').exists()
        if need_gpu:
            result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
            require(not result.stdout.strip(),'Another GPU process is active; preserve queue and retry after it exits')
        deadline=time.monotonic()+args.max_hours*3600
        if (qualification/'qualification.json').exists():
            q=checked_qualification(prepared,qualification)
            # Match persistent full inventory; reject local tampering without invoking a model again.
            parent_launch.copied_qualification(qualification,persistent/'qualification')
        else:
            try:step('qualify_counter_states',base+['qualify',*common,'--out',str(qualification)],deadline)
            finally:
                if qualification.exists():parent_launch.copied_qualification(qualification,persistent/'qualification')
        checked_qualification(prepared,qualification)
        if not complete:
            remaining=(deadline-time.monotonic())/3600
            if remaining<=0:save({'status':'paused','phase':'after_qualification'});return
            step('run_counter_arms',base+['run',*common,'--out',str(run),'--qualification',str(qualification/'qualification.json'),'--backup-root',str(snapshots),'--max-hours',str(remaining)],deadline)
            if read(run/'manifest.json')['status']!='completed':save({'status':'paused','phase':'counter_run','resume':'Repeat this exact command with the same roots and freeze'});return
        code=run/'source_bundle'
        tensor_audit=run/'counter_tensor_audit.json'
        if not tensor_audit.exists():step('audit_initial_counter_tensors',[sys.executable,'-B',str(code/'audit_counter_tensors.py'),'--run',str(run),'--source-run',str(source),'--out',str(tensor_audit)])
        audit=run/'independent_audit.json';analysis=run/'analysis'
        if not audit.exists():
            external=work/'audits'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json');external.parent.mkdir(exist_ok=True)
            step('audit_counter_and_comparator',[sys.executable,'-B',str(code/'auditor.py'),'--run',str(run),'--source-run',str(source),'--comparator-run',str(comparator),'--out',str(external)])
            require(read(external).get('status')=='passed','Independent audit failed; retain external receipt')
            shutil.copyfile(external,audit)
        proof=read(audit);require(proof.get('status')=='passed' and proof.get('error_count')==0,'Independent audit did not pass')
        for filename,digest in proof['input_sha256'].items():require(sha(filename)==digest,'Audited scientific input changed')
        if not analysis.exists():step('analyze_nested_contrasts',[sys.executable,'-B',str(code/'analyzer.py'),'--counter-run',str(run),'--comparator-run',str(comparator),'--out',str(analysis),'--audit',str(audit),'--audit-source',str(code/'auditor.py')])
        receipt=read(analysis/'analysis_receipt.json');require(receipt.get('status')=='complete_recorded_score_analysis','Final analysis incomplete')
        require(receipt['independent_raw_scoring_audit']['sha256']==sha(audit) and receipt['analyzer_sha256']==sha(code/'analyzer.py'),'Final analysis is stale')
        for filename,digest in receipt['input_hashes'].items():require(sha(filename)==digest,'Analysis input changed')
        for filename,digest in receipt['outputs'].items():require(sha(analysis/safe_rel(filename))==digest,'Analysis output changed')
        snapshot=backup(run,snapshots)
        wanted=['FREEZE.json','protocol.md','manifest.json','resume.json','qualification.json','independent_audit.json','counter_tensor_audit.json','analysis/analysis_receipt.json','analysis/contrasts.csv','analysis/per_history_contrasts.csv','analysis/accuracy.csv']
        wanted+=list(read(run/'manifest.json')['checksums'])+[f'seed_{s}/{b}/{filename}' for s in SEEDS for b in ARMS for filename in ('final.pt','initial_counter.pt')]
        with zipfile.ZipFile(snapshots/snapshot['snapshot']) as archive:
            for name in wanted:
                require(archive.getinfo(name).file_size>0 and hashlib.sha256(archive.read(name)).hexdigest()==sha(run/name),'Final private snapshot differs: '+name)
        save({'status':'completed_audited_analyzed','run':str(run),'snapshot':snapshot,'freeze_sha256':sha(prepared/'FREEZE.json'),'new_independent_histories':0,'analysis_receipt_sha256':sha(analysis/'analysis_receipt.json')})
    except subprocess.TimeoutExpired as exc:
        save({'status':'paused_process_deadline','error':repr(exc),'note':'Restore last committed snapshot/log prefix; never claim completed evidence'});raise
    except BaseException as exc:
        save({'status':'failed','error':repr(exc)});raise
    finally:
        for handle in parent_locks:handle.close()
        if gpu_lock:gpu_lock.close()
        lock.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('chain-status','pipeline-status','parent-prepared','protocol','prepared','work-root','backup-root','gpu-lock'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--source-run',type=Path);p.add_argument('--comparator-run',type=Path);p.add_argument('--parent-lock',type=Path,action='append',default=[])
    p.add_argument('--wait-hours',type=float,default=12);p.add_argument('--max-hours',type=float,default=6)
    launch(p.parse_args())
