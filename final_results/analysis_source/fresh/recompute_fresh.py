"""Reproduce the separate endpoint on 8,192 questions after a completed audit."""
import csv, gzip, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import render_endpoint as ep
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from recompute import ADD, score, bootstrap
N=8192

def main():
    extract=json.loads((D/'independent_audit_extract.json').read_bytes())
    receipt=extract['record']
    assert extract['original_sha256']==json.loads((D/'FIGURE_RECEIPT.json').read_bytes())['fresh_audit_sha256']
    audit=json.loads(ep.bound(D/'AUDIT_COMPLETE.json',receipt['independent_analysis_receipt_sha256']))
    assert receipt['status']=='passed_completed_fresh_endpoint_independent_download_audit'
    assert audit['status']=='passed_fresh_endpoint_raw_rescore_and_bootstrap' and audit['error_count']==0
    assert audit['parent_final_commit_sha256']==ep.PARENT_ID and audit['freeze_sha256']==ep.FREEZE
    assert audit['fresh_records']==49152 and audit['bootstrap_seed']==2026121118 and audit['bootstrap_resamples']==19999
    assert receipt['archive_sha256']==json.loads((D/'FIGURE_RECEIPT.json').read_bytes())['fresh_archive_sha256']
    for name in ep.CSV_COUNTS:
        ep.bound(D/name,audit['outputs'][name]['sha256'])
    with (D/'question_deltas.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==N and len({row['task_id'] for row in rows})==N
    cells=[[None]*6 for _ in range(N)]
    operands={}
    with gzip.open(D/'responses.csv.gz','rt',encoding='utf8',newline='') as stream:
        for x in csv.DictReader(stream):
            i=int(x['index'])
            seed=int(x['seed'])
            assert 0<=i<N and rows[i]['task_id']==x['question']
            j=2*ep.SEEDS.index(seed)+ep.ARMS.index(x['branch'])
            assert cells[i][j] is None
            a,b=int(x['left_cents']),int(x['right_cents'])
            assert operands.setdefault(i,(a,b))==(a,b)
            observed=score(a,b,ADD,x['answer'],int(x['truncated']))
            assert observed==int(x['strict'])
            cells[i][j]=observed
    assert len({tuple(sorted(x)) for x in operands.values()})==N
    assert all(None not in v for v in cells)
    paired=np.array(cells)
    delta=(paired[:,1::2]-paired[:,::2]).mean(axis=1)
    np.testing.assert_allclose(delta,[float(row['mean_history_reset_minus_keep']) for row in rows],atol=1e-12,rtol=0)
    point,lo,hi=bootstrap(delta[:,None],2026121118,False)[0]
    radius=100*math.sqrt(2*math.log(40)/N)
    p=audit['primary']
    np.testing.assert_allclose([point,lo,hi,max(-100,point-radius),min(100,point+radius)],
        [p[k] for k in ('estimate_pp','bootstrap_lower95_pp','bootstrap_upper95_pp','hoeffding_lower95_pp','hoeffding_upper95_pp')],rtol=0,atol=1e-10)
    assert (lo>0)==p['criterion_lower_positive']
    result=ep.count_panel(cells,N,'Fresh follow-up',p['estimate_pp'],
                [p['bootstrap_lower95_pp'],p['bootstrap_upper95_pp']],[p['hoeffding_lower95_pp'],p['hoeffding_upper95_pp']])
    assert result['aggregate']['paired_predictions']==49152//2
    print(f'Checked 49,152 fresh records, 8,192 questions. Difference {point:+.3f} pp [{lo:+.3f}, {hi:+.3f}].')
    if '--draw' in sys.argv:
        ep.draw([ep.original(),result],D)
if __name__=='__main__':main()
