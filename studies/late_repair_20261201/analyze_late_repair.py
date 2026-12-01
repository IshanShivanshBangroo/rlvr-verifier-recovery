"""Frozen conditional analysis for the prospective late-correction experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

SEEDS = (1173, 1271, 1379)
BRANCHES = ("clean", "never_fixed", "continue", "rollback")
ADDITION = "decimal_addition"
SUBTRACTION = "decimal_subtraction"
SCHEDULE = {ADDITION: (0, 10, 20, 30), SUBTRACTION: (0, 30)}
WEIGHTS = np.array([1/6, 1/3, 1/3, 1/6])
BOOTSTRAP_SEED = 2026120101
RESAMPLES = 19999
EXPECTED_N = 2048
UNCERTAINTY = "Question sampling conditional on three fixed trained source histories; not training-seed population uncertainty"


def read_jsonl(path):
    with Path(path).open() as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen_run(run, active_dir=None):
    """Bind completed evidence and analysis code to the prospective preparation."""
    run=Path(run)
    active_dir=Path(active_dir) if active_dir is not None else Path(__file__).parent
    manifest=json.loads((run/'manifest.json').read_text())
    frozen=json.loads((run/'FREEZE.json').read_text())
    config=json.loads((run/'study_config.json').read_text())
    if manifest.get('status')!='completed':
        raise ValueError('Final analysis requires a completed run manifest')
    expected_branches={f'{s}/{b}' for s in SEEDS for b in BRANCHES}
    completed=manifest.get('completed_branches',[])
    if set(completed)!=expected_branches or len(completed)!=len(expected_branches):
        raise ValueError('Completed branch inventory differs from the fixed twelve branches')
    if manifest.get('freeze_sha256')!=sha256(run/'FREEZE.json'):
        raise ValueError('Run manifest is not bound to this FREEZE.json')
    expected_config={'seeds':list(SEEDS),'branches':list(BRANCHES),'rounds':30,
        'evaluation_rounds_addition':[0,10,20,30],'evaluation_rounds_subtraction':[0,30],
        'heldout_per_task':EXPECTED_N,'bootstrap_resamples':RESAMPLES,
        'bootstrap_seed':BOOTSTRAP_SEED,'subtraction_bootstrap_seed':BOOTSTRAP_SEED+1,
        'primary':'rollback_minus_continue_strict_addition_at_followup_round_30','discovery_deficit_pp':5.0}
    for key,value in expected_config.items():
        if config.get(key)!=value:
            raise ValueError(f'Frozen configuration differs from analysis specification: {key}')
    tracked=[]
    for name,key in [('study_config.json','config_sha256'),('holdout.json','holdout_sha256'),
                     ('excluded_operand_pairs.json','excluded_pairs_sha256')]:
        path=run/name
        if sha256(path)!=frozen.get(key):
            raise ValueError(f'Frozen input hash mismatch: {name}')
        tracked.append(path)
    sources=frozen.get('followup_source_hashes',{})
    if not {'analyze_late_repair.py','audit_late_repair.py','protocol.md'}.issubset(sources):
        raise ValueError('Freeze must include analysis, audit and protocol source hashes')
    for name,digest in sources.items():
        path=run/'source_bundle'/name
        if sha256(path)!=digest:
            raise ValueError(f'Frozen source bundle changed: {name}')
        tracked.append(path)
    for name in ('analyze_late_repair.py','audit_late_repair.py'):
        if sha256(active_dir/name)!=sources[name]:
            raise ValueError(f'Active analysis/audit source differs from freeze: {name}')
    if frozen.get('protocol_sha256')!=sources['protocol.md']:
        raise ValueError('Protocol hash fields disagree')
    if manifest.get('runner_sha256')!=sources.get('run_late_repair.py'):
        raise ValueError('Recorded execution runner differs from freeze')
    if frozen.get('preflight_sha256'):
        path=run/'preflight_before_freeze.json'
        if sha256(path)!=frozen['preflight_sha256']:
            raise ValueError('Frozen preflight record changed')
        tracked.append(path)
    holdout=json.loads((run/'holdout.json').read_text())
    if set(holdout)!={'addition','subtraction'}:
        raise ValueError('Frozen holdout has unexpected task sets')
    references={}; operand_pairs=set()
    for key,task in [('addition',ADDITION),('subtraction',SUBTRACTION)]:
        if len(holdout[key])!=EXPECTED_N:
            raise ValueError('Frozen holdout question count differs')
        for row in holdout[key]:
            qid=row['task_id'];pair=row['operands_cents']
            if not isinstance(qid,str) or not qid or qid in references or row['task']!=task:
                raise ValueError('Frozen holdout task identity is invalid')
            if len(pair)!=2 or any(type(x)is not int or not 100<=x<=9999 for x in pair):
                raise ValueError('Frozen operand pair is invalid')
            unordered=tuple(sorted(pair))
            if unordered in operand_pairs:
                raise ValueError('Frozen holdout reuses an operand pair')
            operand_pairs.add(unordered)
            cents=pair[0]+pair[1] if key=='addition' else pair[0]-pair[1]
            if Fraction(row['gold'])!=Fraction(cents,100):
                raise ValueError('Frozen reference answer is arithmetically wrong')
            references[qid]=row
    exclusions=json.loads((run/'excluded_operand_pairs.json').read_text())
    excluded={tuple(sorted(row['operands_cents'])) for row in exclusions}
    if operand_pairs & excluded:
        raise ValueError('Frozen holdout overlaps recorded prior questions')
    tracked.extend([run/'FREEZE.json',run/'manifest.json'])
    hashes={str(p.relative_to(run)):sha256(p) for p in tracked}
    return references, hashes


def check_question_identity(rows, references):
    for row in rows:
        reference=references.get(row.get('task_id'))
        if reference is None:
            raise ValueError('Response uses a question absent from frozen holdout')
        for field in ('task_id','task','prompt','gold','operands_cents'):
            if row.get(field)!=reference.get(field):
                raise ValueError(f'Response question content differs from frozen holdout: {field}')


def validate_evaluations(rows, expected_n=EXPECTED_N):
    """Require complete paired cells; never average a changing question set."""
    cells = defaultdict(dict)
    allowed = {(s, b, t, r) for s in SEEDS for b in BRANCHES
               for t, rounds in SCHEDULE.items() for r in rounds}
    for row in rows:
        identity = (row["seed"], row["branch"], row["task"], row["followup_round"])
        if identity not in allowed:
            raise ValueError(f"Unexpected evaluation cell: {identity}")
        qid = row["task_id"]
        if not isinstance(qid, str) or not qid:
            raise ValueError("Every response requires a nonempty string task_id")
        if qid in cells[identity]:
            raise ValueError(f"Duplicate response: {identity} {qid}")
        for field in ("strict_correct", "numeric_correct", "format_ok", "truncated"):
            if type(row.get(field)) is not bool:
                raise ValueError(f"Nonboolean or missing {field}: {identity} {qid}")
        if row["strict_correct"] and (not row["numeric_correct"] or not row["format_ok"] or row["truncated"]):
            raise ValueError("Strict correctness violates scoring invariants")
        if row["numeric_correct"] and row["truncated"]:
            raise ValueError("Truncated output cannot be numerically correct")
        cells[identity][qid] = row
    if set(cells) != allowed:
        raise ValueError(f"Missing evaluation cells: {sorted(allowed-set(cells))}")
    task_ids = {}
    for task in SCHEDULE:
        expected = set(cells[(SEEDS[0], BRANCHES[0], task, 0)])
        if len(expected) != expected_n:
            raise ValueError(f"Expected {expected_n} questions for {task}, got {len(expected)}")
        for identity, values in cells.items():
            if identity[2] == task and set(values) != expected:
                raise ValueError(f"Question coverage differs: {identity}")
        task_ids[task] = sorted(expected)
    if set(task_ids[ADDITION]) & set(task_ids[SUBTRACTION]):
        raise ValueError("Task IDs overlap across arithmetic tasks")
    for seed in SEEDS:
        for task in SCHEDULE:
            left = cells[(seed, "continue", task, 0)]
            right = cells[(seed, "never_fixed", task, 0)]
            for qid in task_ids[task]:
                for field in ("strict_correct", "numeric_correct", "format_ok", "truncated", "text", "response_ids"):
                    if left[qid].get(field) != right[qid].get(field):
                        raise ValueError(f"Shared faulty baseline differs: {seed} {task} {qid} {field}")
    return cells, task_ids


def arrays(cells, task_ids, task, metric="strict_correct"):
    return np.array([[[[cells[(s,b,task,r)][q][metric] for q in task_ids[task]]
                       for r in SCHEDULE[task]] for b in BRANCHES] for s in SEEDS], dtype=float)


def joint_bootstrap(contributions, seed=BOOTSTRAP_SEED, resamples=RESAMPLES):
    """Each row is one question; columns are joint contrasts, not seed replicates."""
    contributions = np.asarray(contributions, dtype=float)
    if contributions.ndim == 1:
        contributions = contributions[:, None]
    n, m = contributions.shape
    if n < 2 or not np.isfinite(contributions).all():
        raise ValueError("Invalid question contributions")
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = np.empty((resamples, m))
    probabilities = np.full(n, 1/n)
    for start in range(0, resamples, 128):
        count = min(128, resamples-start)
        weights = rng.multinomial(n, probabilities, size=count)
        samples[start:start+count] = weights @ contributions / n
    return np.quantile(samples, [0.025, 0.975], axis=0, method="linear")


def exact_mcnemar(left_only, right_only):
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    # Stable recurrence in log space, including very discordant outcomes.
    k = min(left_only, right_only)
    logs = [math.lgamma(discordant+1)-math.lgamma(i+1)-math.lgamma(discordant-i+1)
            -discordant*math.log(2) for i in range(k+1)]
    largest = max(logs)
    return min(1.0, 2*math.exp(largest)*sum(math.exp(x-largest) for x in logs))


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i:pvalues[i])
    out, previous = [None]*len(pvalues), 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(pvalues)-rank)*pvalues[index]))
        out[index] = previous
    return out


def contrast_table(matrix, names, roles, n, seed, resamples):
    ci = joint_bootstrap(matrix, seed, resamples)
    half = math.sqrt(2*math.log(40)/n)
    out = []
    for i, (name, role) in enumerate(zip(names, roles)):
        values = matrix[:, i]
        mean = float(values.mean())
        out.append({"contrast":name, "role":role, "difference_pp":100*mean,
                    "bootstrap_95_low_pp":100*float(ci[0,i]),
                    "bootstrap_95_high_pp":100*float(ci[1,i]),
                    "hoeffding_95_low_pp":100*(mean-half),
                    "hoeffding_95_high_pp":100*(mean+half),
                    "question_units":n, "fixed_training_seeds":len(SEEDS),
                    "bootstrap_seed":seed, "bootstrap_resamples":resamples,
                    "uncertainty_scope":UNCERTAINTY,
                    "zero_width_bootstrap":bool(ci[0,i]==ci[1,i])})
    return out


def analyze_evaluations(rows, expected_n=EXPECTED_N, resamples=RESAMPLES):
    cells, task_ids = validate_evaluations(rows, expected_n)
    a = arrays(cells, task_ids, ADDITION)
    clean, faulty, cont, back = [a[:,i] for i in range(4)]
    # Average fixed seeds inside each question before any resampling.
    columns = [(back[:,-1]-cont[:,-1]).mean(axis=0)]
    names, roles = ["rollback_minus_continue_endpoint"], ["primary"]
    deficits = {}
    for name, values in (("continue",cont),("rollback",back),("never_fixed",faulty)):
        deficits[name] = ((clean-values)*WEIGHTS[None,:,None]).sum(axis=1).mean(axis=0)
        columns.append(deficits[name]); names.append(f"{name}_time_averaged_deficit_below_clean"); roles.append("secondary")
    columns.extend([deficits["rollback"]-deficits["continue"], (faulty[:,-1]-clean[:,-1]).mean(axis=0),
                    (back[:,0]-cont[:,0]).mean(axis=0)])
    names.extend(["rollback_minus_continue_time_averaged_deficit", "never_fixed_minus_clean_endpoint",
                  "pre_fault_minus_faulty_at_fresh_baseline"])
    roles.extend(["secondary","secondary","secondary_baseline_diagnostic"])
    for b, values in (("continue",cont),("rollback",back),("never_fixed",faulty)):
        for j, r in enumerate(SCHEDULE[ADDITION]):
            columns.append((clean[:,j]-values[:,j]).mean(axis=0))
            names.append(f"clean_minus_{b}_round_{r}"); roles.append("secondary_pointwise_trajectory")
    addition = contrast_table(np.column_stack(columns), names, roles, expected_n, BOOTSTRAP_SEED, resamples)
    sub = arrays(cells, task_ids, SUBTRACTION)
    subtraction = contrast_table((sub[:,3,-1]-sub[:,2,-1]).mean(axis=0)[:,None],
        ["rollback_minus_continue_subtraction_endpoint"], ["secondary"], expected_n, BOOTSTRAP_SEED+1, resamples)
    per_seed = []
    for i, s in enumerate(SEEDS):
        left, right = back[i,-1].astype(bool), cont[i,-1].astype(bool)
        lo, ro = int((left & ~right).sum()), int((~left & right).sum())
        per_seed.append({"seed":s,"rollback_correct":int(left.sum()),"continue_correct":int(right.sum()),
            "questions":expected_n,"difference_pp":100*float((left.astype(float)-right).mean()),
            "rollback_only":lo,"continue_only":ro,"discordant":lo+ro,"exact_mcnemar_p":exact_mcnemar(lo,ro)})
    for row, adjusted in zip(per_seed, holm([r["exact_mcnemar_p"] for r in per_seed])):
        row["holm_adjusted_p_three_seed_family"] = adjusted
    discovery = (clean[:,0]-cont[:,0]).mean(axis=1)
    baseline_columns = np.column_stack([v for i in range(len(SEEDS))
        for v in (clean[i,0]-cont[i,0],back[i,0]-cont[i,0])])
    baseline_ci = joint_bootstrap(baseline_columns, BOOTSTRAP_SEED, resamples)
    baseline = []
    for i, s in enumerate(SEEDS):
        for j, name in enumerate(("clean_minus_faulty", "pre_fault_minus_faulty")):
            index=2*i+j
            baseline.append({"seed":s,"contrast":name,
                "difference_pp":100*float(baseline_columns[:,index].mean()),
                "bootstrap_95_low_pp":100*float(baseline_ci[0,index]),
                "bootstrap_95_high_pp":100*float(baseline_ci[1,index]),
                "question_units":expected_n,"role":"secondary_pointwise_baseline_diagnostic",
                "uncertainty_scope":"Question sampling conditional on this seed's saved policies"})
    gate = bool(np.all(discovery > 0.05))
    recovery = []
    for i, s in enumerate(SEEDS):
        for b, values in (("continue",cont),("rollback",back)):
            gaps = (clean[i]-values[i]).mean(axis=1)
            row = {"seed":s,"branch":b,"all_seed_discovery_gate":gate,
                "seed_discovery_deficit_pp":100*float(discovery[i]),
                "status":"not_assessed" if not gate else "right_censored",
                "first_qualifying_observed_round":None,"confirmation_round":None,
                "onset_lower_open":None,"onset_upper_closed":None,
                "censor_round":30 if gate else None,
                "reason":"Fresh discovery deficit must exceed five pp in every seed" if not gate else "No qualifying three-check sequence"}
            if gate:
                for start in range(2):
                    if np.all(gaps[start:start+3] <= 0.05):
                        first = SCHEDULE[ADDITION][start]
                        row.update(status="operationally_recovered",first_qualifying_observed_round=first,
                            confirmation_round=SCHEDULE[ADDITION][start+2],onset_lower_open=None if first==0 else 0,
                            onset_upper_closed=first,censor_round=None,
                            reason="Pointwise operational criterion; no simultaneous equivalence claim")
                        break
            recovery.append(row)
    counts = []
    for (s,b,t,r), values in sorted(cells.items()):
        result = {"seed":s,"branch":b,"task":t,"followup_round":r,"questions":len(values)}
        for metric in ("strict_correct","numeric_correct","format_ok","truncated"):
            total = sum(row[metric] for row in values.values())
            result[metric+"_count"] = total
            result[metric+"_rate"] = total/len(values)
        counts.append(result)
    return {"addition_contrasts":addition,"subtraction_contrasts":subtraction,"per_seed_tests":per_seed,
        "baseline_contrasts":baseline,
        "recovery":recovery,"counts":counts,"discovery_gate":gate,
        "question_id_hashes":{t:hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest() for t,ids in task_ids.items()}}


def cost_summary(training_rows, evaluation_rows):
    expected = {(s,b,r) for s in SEEDS for b in BRANCHES for r in range(1,31)}
    seen = set()
    costs = defaultdict(lambda:defaultdict(float))
    for row in training_rows:
        key = (row["seed"],row["branch"],row["followup_round"])
        if key not in expected or key in seen:
            raise ValueError(f"Invalid/duplicate training cost record {key}")
        seen.add(key)
        if type(row.get("optimizer_updated")) is not bool:
            raise ValueError("optimizer_updated must be boolean")
        totals = costs[key[:2]]
        totals["rollout_rounds"] += 1
        totals["optimizer_updates"] += row["optimizer_updated"]
        for field in ("generated_tokens","generation_seconds","update_seconds","elapsed_seconds"):
            value = row[field]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError(f"Invalid resource value {field}")
            totals[field] += value
    if seen != expected:
        raise ValueError(f"Missing training cost records: {len(expected-seen)}")
    expected_eval = {(s,b,r) for s in SEEDS for b in BRANCHES for r in (0,10,20,30)}
    seen = set()
    for row in evaluation_rows:
        key = (row["seed"],row["branch"],row["followup_round"])
        if key not in expected_eval or key in seen:
            raise ValueError(f"Invalid/duplicate evaluation cost record {key}")
        seen.add(key)
        value = row["evaluation_seconds"]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError("Invalid evaluation duration")
        costs[key[:2]]["evaluation_seconds"] += value
    if seen != expected_eval:
        raise ValueError("Missing evaluation duration records")
    return [{"seed":s,"branch":b,**dict(values)} for (s,b),values in sorted(costs.items())]


def write_csv(path, rows):
    with Path(path).open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    references, frozen_before=verify_frozen_run(args.run)
    inputs=[args.run/f"seed_{s}"/name for s in SEEDS for name in
            ("evaluations.jsonl","training_metrics.jsonl","evaluation_summary.jsonl")]
    before={str(p.relative_to(args.run)):sha256(p) for p in inputs}
    rows=[r for s in SEEDS for r in read_jsonl(args.run/f"seed_{s}"/"evaluations.jsonl")]
    check_question_identity(rows,references)
    result=analyze_evaluations(rows)
    resources=cost_summary(
        [r for s in SEEDS for r in read_jsonl(args.run/f"seed_{s}"/"training_metrics.jsonl")],
        [r for s in SEEDS for r in read_jsonl(args.run/f"seed_{s}"/"evaluation_summary.jsonl")])
    args.out.mkdir(parents=True,exist_ok=True)
    for key in ("addition_contrasts","subtraction_contrasts","per_seed_tests","baseline_contrasts","recovery","counts"):
        write_csv(args.out/(key+".csv"),result[key])
    write_csv(args.out/"incremental_costs.csv",resources)
    after={str(p.relative_to(args.run)):sha256(p) for p in inputs}
    if before != after:
        raise RuntimeError("Scientific inputs changed during analysis")
    _, frozen_after=verify_frozen_run(args.run)
    if frozen_before!=frozen_after:
        raise RuntimeError('Frozen preparation or manifest changed during analysis')
    receipt={"status":"complete","evaluation_records":len(rows),"expected_evaluation_records":147456,
        "source_sha256":sha256(__file__),"input_sha256_before":before,"input_sha256_after":after,
        "frozen_input_sha256_before":frozen_before,"frozen_input_sha256_after":frozen_after,
        "question_id_hashes":result["question_id_hashes"],"discovery_gate":result["discovery_gate"],
        "model_calls":0,"training_updates":0,"uncertainty_scope":UNCERTAINTY,
        "primary":result["addition_contrasts"][0]}
    (args.out/"analysis_receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps(receipt,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
