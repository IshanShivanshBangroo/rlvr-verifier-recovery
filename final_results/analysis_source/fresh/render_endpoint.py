#!/usr/bin/env python3
"""Compare two separately audited round-30 1.5B endpoint panels with no panel pooling."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
from zipfile import ZipFile

SEEDS = (21173, 21271, 21379)
ARMS = ("faulty_keep", "faulty_reset")
PARENT_ID = "0069ff6d976ab4960e7c277a8d95bc1dc474189295a77325ebe600d0aafdfd66"
PARENT_DATA = "7bc98757a684ec8083b1b7c0833016e02d37387907e382d7a68363bdec108cc5"
AUDITOR = "303e1c74bd5575ea6747185512ff6fc07371a485f617d9e197712b3685de9c68"
FREEZE = "eacdc50de92629746c7695872aafaf42cf6dcd0e7c8c7139255a359731524b7c"
PLAN = "b0a872807afea4c0ddea826e27c52e8d651f7799e0da06dfc220153ab98c0e3a"
QUESTION_PIN = "b5db58a80e9d5329a79df2522991d4ffc1e0ba320c43199dd66ec75bda784ddc"
PARENT_FILE = Path(__file__).absolute().with_name("parent_512.json")
CSV_COUNTS = {"contrast.csv":1, "policy_accuracy.csv":6, "per_history.csv":3, "question_deltas.csv":8192}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bound(path, pin):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked input {path}")
    data = path.read_bytes()
    require(digest(data) == pin, f"SHA-256 mismatch for {path}")
    return data


def close(x,y):
    return math.isfinite(float(x)) and math.isfinite(float(y)) and abs(float(x)-float(y)) <= 1e-12


def count_panel(vectors, n, name, estimate, bootstrap, hoeffding):
    """The column order is keep/reset for each of three histories."""
    require(len(vectors)==n and all(len(v)==6 and all(type(x) is int and x in (0,1) for x in v)
                                  for v in vectors), "Incorrect panel dimensions or indicators")
    by_history = []
    def make_row(seed,c):
        both=c[1,1]
        neither=c[0,0]
        gain=c[0,1]
        loss=c[1,0]
        denom=sum(c.values())
        return dict(panel=name,history=seed,question_units=n,paired_predictions=denom,
                    keep_correct=both+loss,reset_correct=both+gain,both_correct=both,neither_correct=neither,
                    reset_only_correct=gain,keep_only_correct=loss,net_correct=gain-loss,
                    effect_pp=100*(gain-loss)/denom,bootstrap_lower_pp="",bootstrap_upper_pp="",
                    hoeffding_lower_pp="",hoeffding_upper_pp="")
    total = Counter()
    for index,seed in enumerate(SEEDS):
        c=Counter((v[2*index],v[2*index+1]) for v in vectors)
        total.update(c)
        by_history.append(make_row(seed,c))
    aggregate=make_row("all_three",total)
    require(close(aggregate["effect_pp"],estimate), "Net correct differs from audited effect")
    require(all(math.isfinite(x) and -100<=x<=100 for x in (*bootstrap,*hoeffding))
            and bootstrap[0]<=bootstrap[1] and hoeffding[0]<=hoeffding[1], "Invalid intervals")
    aggregate.update(bootstrap_lower_pp=bootstrap[0],bootstrap_upper_pp=bootstrap[1],
                     hoeffding_lower_pp=hoeffding[0],hoeffding_upper_pp=hoeffding[1])
    net=[sum(v[1::2])-sum(v[::2]) for v in vectors]
    require(sum(net)==aggregate["net_correct"],"Question totals disagree")
    frequencies=Counter(net)
    offsetting=sum(d==0 and v[1::2]!=v[::2] for d,v in zip(net,vectors))
    return dict(name=name,n=n,histories=by_history,aggregate=aggregate,
                question_mass=[dict(panel=name,net_histories_correct=k,questions=frequencies[k])
                               for k in range(-3,4)],
                question_direction=dict(panel=name,reset_ahead=sum(x>0 for x in net),
                                         equal_correct_counts=frequencies[0],keep_ahead=sum(x<0 for x in net),
                                         equal_with_offsetting_changes=offsetting))


def original():
    d=json.loads(bound(PARENT_FILE,PARENT_DATA))
    require(tuple(d["seeds"])==SEEDS and tuple(d["arms"])==ARMS and d["parent_final_commit_sha256"]==PARENT_ID,
            "Original histories or arms differ")
    p=d["primary"]
    report=count_panel(d["strict_correct"],512,"Original primary",p["estimate_pp"],p["bootstrap_95_pp"],p["hoeffding_95_pp"])
    for row in report["histories"]:
        require(close(row["effect_pp"],d["history_effects_pp"][str(row["history"])]),"Original history effect differs")
    return report


def verified_inputs(audit_dir, audit_pin, archive, archive_pin):
    """First verify a completed independent download. Do not read a run in progress."""
    receipt=json.loads(bound(audit_dir/"INDEPENDENT_DOWNLOAD_AUDIT.json",audit_pin))
    checks=dict(status="passed_completed_fresh_endpoint_independent_download_audit",archive_sha256=archive_pin,
                portable_auditor_sha256=AUDITOR,freeze_sha256=FREEZE,operational_plan_sha256=PLAN,
                fresh_records=49152,question_units=8192,fixed_histories=3,policies=6,model_calls=0,
                tensor_deserializations=0,original_analysis_modified=False)
    for k,v in checks.items():
        require(type(receipt.get(k)) is type(v) and receipt[k]==v,"Missing or invalid portable audit field "+k)
    require(receipt["dependency_bindings"]["parent_final_commit_sha256"]==PARENT_ID,
            "Parent checkpoint set differs")
    require(set(receipt["csv_comparisons"])==set(CSV_COUNTS) and receipt["comparison_absolute_tolerance"]==1e-12,
            "Incomplete portable table audit")
    for stat in (receipt["receipt_comparison"],*receipt["csv_comparisons"].values()):
        require(stat["numeric_values_compared"]>0 and 0<=stat["largest_numeric_difference"]<=1e-12,
                "Independent recomputation differs from export")
    path=audit_dir/"independent_analysis"
    audited=json.loads(bound(path/"AUDIT_COMPLETE.json",receipt["independent_analysis_receipt_sha256"]))
    checks=dict(status="passed_fresh_endpoint_raw_rescore_and_bootstrap",error_count=0,freeze_sha256=FREEZE,
                parent_final_commit_sha256=PARENT_ID,question_sha256=QUESTION_PIN,fresh_records=49152,
                chunks=384,question_units=8192,fixed_histories=3,policies=6,bootstrap_resamples=19999,
                bootstrap_seed=2026121118,bootstrap_engine="NumPy PCG64",bootstrap_quantile_method="linear",
                training_updates=0,old_panel_combined=False,new_independent_training_histories=0)
    for k,v in checks.items():
        require(type(audited.get(k)) is type(v) and audited[k]==v,"Incomplete or mismatched analysis field "+k)
    require(audited["fully_qualified_attempts"]>=1 and audited["qualification_responses"]>=192*audited["fully_qualified_attempts"],
            "Replay evidence absent")
    for k in ("primary","per_history","inference_cost"):
        require(audited[k]==receipt[k],"Independent receipt differs for "+k)
    require(set(audited["outputs"])==set(CSV_COUNTS),"Missing independent CSV")
    tables={}
    for name,n in CSV_COUNTS.items():
        record=audited["outputs"][name]
        raw=bound(path/name,record["sha256"])
        tables[name]=list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        require(len(raw)==record["bytes"] and len(tables[name])==n,"Incorrect output size or coverage")
    require(archive.stat().st_size==receipt["archive_bytes"]<=64*1024**2,"Wrong archive size")
    data=bound(archive,archive_pin)
    return receipt,audited,tables,data


def followup(audit_dir, audit_pin, archive, archive_pin):
    receipt,audited,tables,data=verified_inputs(audit_dir,audit_pin,archive,archive_pin)
    p=audited["primary"]
    require(p["task"]=="decimal_addition" and p["contrast"]=="fresh_endpoint_faulty_reset_minus_keep"
            and p["question_count"]==8192 and p["fixed_histories"]==3
            and p["criterion_lower_positive"] is (p["bootstrap_lower95_pp"]>0),"Wrong contrast definition")
    with ZipFile(io.BytesIO(data)) as z:
        require(len(z.namelist())==len(set(z.namelist())), "Duplicate archive paths")
        def member(name,pin):
            b=z.read(name)
            require(digest(b)==pin,"Changed archive member "+name)
            return b
        member("analysis/AUDIT_COMPLETE.json",receipt["original_analysis_receipt_sha256"])
        state=json.loads(member("run/resume.json",audited["resume_sha256"]))
        panel=json.loads(member("prepared/questions.json",QUESTION_PIN))
        ids=[q["task_id"] for q in panel]
        require(len(ids)==len(set(ids))==8192 and state["status"]=="completed_inference" and
                state["fresh_records"]==49152 and len(state["chunks"])==384,"Fresh panel incomplete")
        vectors=[[None]*6 for _ in ids]
        for chunk in state["chunks"]:
            s,b,start=chunk["seed"],chunk["branch"],chunk["start"]
            require(s in SEEDS and b in ARMS and start in range(0,8192,128),"Wrong chunk identity")
            col=2*SEEDS.index(s)+ARMS.index(b)
            lines=member("run/"+chunk["path"],chunk["sha256"]).splitlines()
            require(len(lines)==128,"Fresh chunk incomplete")
            for i,line in enumerate(lines,start):
                row=json.loads(line)
                require((row["seed"],row["branch"],row["phase"],row["followup_round"],row["task_id"],row["question_index"])
                        == (s,b,"fresh",30,ids[i],i) and vectors[i][col] is None
                        and type(row["strict_correct"]) is bool,"Missing, duplicate or misaligned fresh outcome")
                vectors[i][col]=int(row["strict_correct"])
    report=count_panel(vectors,8192,"Fresh follow-up",p["estimate_pp"],
                       [p["bootstrap_lower95_pp"],p["bootstrap_upper95_pp"]],
                       [p["hoeffding_lower95_pp"],p["hoeffding_upper95_pp"]])
    for row,qid,v in zip(tables["question_deltas.csv"],ids,vectors):
        require(row["task_id"]==qid and close(row["mean_history_reset_minus_keep"],(sum(v[1::2])-sum(v[::2]))/3),
                "Fresh paired vector differs from independent audit")
    require(8192-report["question_direction"]["equal_correct_counts"]==audited["question_delta_nonzero"],
            "Question-level nonzero count differs from audit")
    require(len(audited["per_history"])==3 and len(audited["policy_accuracy"])==6,"Incomplete history coverage")
    for row,a in zip(report["histories"],audited["per_history"]):
        require((a["seed"],a["questions"],a["keep_correct"],a["reset_correct"])
                == (row["history"],8192,row["keep_correct"],row["reset_correct"])
                and close(a["reset_minus_keep_pp"],row["effect_pp"]),"Fresh history summary differs")
        for b,key in zip(ARMS,("keep_correct","reset_correct")):
            [policy]=[pol for pol in audited["policy_accuracy"] if pol["seed"]==a["seed"] and pol["branch"]==b]
            require(policy["strict_correct"]==row[key] and close(policy["strict_accuracy"],row[key]/8192),
                    "Fresh policy score differs")
    return report,audited


def signed(v,precision=3):
    return ("+" if v>0 else "−" if v<0 else "")+f"{abs(v):.{precision}f}"


def draw_panel(ax,panel,left,right,show_ticks):
    import matplotlib.ticker as ticker
    labels=["21173","21271","21379","All three"]
    colors=["#0072B2","#C25400","#008365","#172A3A"]
    rows=panel["histories"]+[panel["aggregate"]]
    ax.set_xlim(left,right)
    ax.set_ylim(-.49,3.49)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    ax.tick_params(axis="x",length=0,pad=3,labelbottom=show_ticks,labelsize=8,colors="#455560")
    ax.spines[:].set_visible(False)
    ax.axvline(0,ls="--",color="#536070",lw=.9,zorder=1)
    ax.grid(axis="x",color="#DFE5E9",lw=.6)
    trans=ax.get_yaxis_transform()
    text=ax.text
    for j,(label,row) in enumerate(zip(labels,rows)):
        y=3-j
        mean=j==3
        weight="bold" if mean else "normal"
        if mean:
            ax.hlines(y,row["bootstrap_lower_pp"],row["bootstrap_upper_pp"],lw=1.6,color=colors[j],zorder=2)
            ax.plot([row["bootstrap_lower_pp"],row["bootstrap_upper_pp"]],[y,y],"|",ms=6,color=colors[j])
        ax.plot(row["effect_pp"],y,marker=("o","^","v","D")[j],color=colors[j],
                markeredgecolor="white",markeredgewidth=.45,ms=6,ls="",zorder=3)
        text(-.31,y,label,transform=trans,va="center",fontsize=8.5,weight=weight,color="#172A3A")
        values=[f'{row["reset_only_correct"]:,}',f'{row["keep_only_correct"]:,}',
                signed(row["net_correct"],0),signed(row["effect_pp"])]
        for x,value in zip((1.26,1.54,1.78,2.08),values):
            text(x,y,value,transform=trans,ha="right",va="center",fontsize=8.5,weight=weight,color="#172A3A")


def layout(indexed_panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8.5,"axes.unicode_minus":True})
    fig=plt.figure(figsize=(6.5,4.65),dpi=150,facecolor="white")
    dark="#172A3A"
    muted="#465F70"
    def label(x,y,txt,size=8.5,weight="normal",color=dark,align="left"):
        return fig.text(x,y,txt,ha=align,va="center",fontsize=size,weight=weight,color=color)
    label(.018,.963,"Full Adam reset versus retention at round 30",12,"bold")
    label(.018,.919,"1.5B model   ·   Strict addition accuracy after verifier correction   ·   Same six final policies",8.1,color=muted)
    x0=.144
    width=.405
    for x,h in zip((1.26,1.54,1.78,2.08),("Reset only","Keep only","Net","Δ (pp)")):
        label(x0+width*x,.86,h,8,"bold",align="right")
    label(.018,.86,"History",8,"bold")
    label(x0+width/2,.86,"Reset − keep (percentage points)",8,"bold",align="center")
    values=[0.]
    for _,p in indexed_panels:
        values.extend(x["effect_pp"] for x in p["histories"])
        values.extend(p["aggregate"][x] for x in ("effect_pp","bootstrap_lower_pp","bootstrap_upper_pp"))
    lo,hi=min(values),max(values)
    pad=(hi-lo)*.085
    for j,p in indexed_panels:
        base=(.552,.19)[j]
        height=.192
        y=base+height+.046
        fig.add_artist(Rectangle((.012,y-.029),.975,.058,facecolor="#E7EFF4",lw=0,zorder=-5))
        label(.018,y,p["name"]+f'   ·   {p["n"]:,} questions',8.5,"bold")
        a=p["aggregate"]
        label(.986,y,f'Mean {signed(a["effect_pp"])} pp    95% CI [{signed(a["bootstrap_lower_pp"])}, {signed(a["bootstrap_upper_pp"])}]',8.2,"bold",align="right")
        ax=fig.add_axes([x0,base,width,height])
        draw_panel(ax,p,lo-pad,hi+pad,j==1)
        d=p["question_direction"]
        label(.018,base-(.077 if j else .034),
              f'Questions by number of histories correct     Reset ahead  {d["reset_ahead"]:,}     Tied  {d["equal_correct_counts"]:,}     Keep ahead  {d["keep_ahead"]:,}',
              8,color=muted)
    label(.018,.062,"Only one policy was correct in each pair counted under “Reset only” or “Keep only”. Net is their difference.",7.7)
    label(.018,.027,"Diamonds show means with 95% paired-question bootstrap intervals conditional on the three fixed histories.",7.7)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[]
    for item in fig.findobj(match=matplotlib.text.Text):
        if item.get_visible() and item.get_text() and item.get_alpha()!=0:
            box=item.get_window_extent(renderer)
            require(box.x0>=-.5 and box.y0>=-.5 and box.x1<=fig.bbox.width+.5 and box.y1<=fig.bbox.height+.5,
                    "Label exceeds page: "+item.get_text())
            for other,tag in boxes:
                require(not box.overlaps(other),f"Overlapping labels {item.get_text()} and {tag}")
            boxes.append((box,item.get_text()))
    return fig


def draw(reports,folder):
    require([x["n"] for x in reports]==[512,8192],"Both complete panels in original order required")
    fig=layout(list(enumerate(reports)))
    from matplotlib import pyplot as plt
    fig.savefig(folder/"endpoint_panels.pdf")
    fig.savefig(folder/"endpoint_panels.png",dpi=300)
    fig.savefig(folder/"readability.png",dpi=96)
    plt.close(fig)


def write_csv(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("audit-dir","archive","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    for n in ("expected-audit-sha256","expected-archive-sha256"):
        parser.add_argument("--"+n,required=True)
    args=parser.parse_args()
    out=args.out.resolve()
    require(not out.exists() and not out.is_relative_to(args.audit_dir.resolve()),"Choose a new, separate figure directory")
    inputs=(args.audit_dir,args.expected_audit_sha256,args.archive,args.expected_archive_sha256)
    fresh,audit=followup(*inputs)
    reports=[original(),fresh]
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder=Path(tmp)/"validated"
        folder.mkdir()
        draw(reports,folder)
        write_csv(folder/"paired_endpoint.csv",[r for p in reports for r in p["histories"]+[p["aggregate"]]])
        write_csv(folder/"question_directions.csv",[p["question_direction"] for p in reports])
        write_csv(folder/"net_histories_per_question.csv",[r for p in reports for r in p["question_mass"]])
        write_csv(folder/"fresh_policy_accuracy.csv",audit["policy_accuracy"])
        verified_inputs(*inputs)
        bound(PARENT_FILE,PARENT_DATA)
        receipt=dict(status="rendered_verified_original_and_fresh_endpoints",created_utc=datetime.now(timezone.utc).isoformat(),
            source_sha256=digest(Path(__file__).read_bytes()),parent_input_sha256=PARENT_DATA,
            fresh_audit_sha256=args.expected_audit_sha256,fresh_archive_sha256=args.expected_archive_sha256,
            inference_cost=audit["inference_cost"],qualification_responses=audit["qualification_responses"],
            fresh_primary=audit["primary"],original_primary=reports[0]["aggregate"],new_tests=0,
            panels_pooled=False,independent_training_histories_added=0,
            layout_inches=[6.5,4.65],dpi=300,all_labels_visible_and_nonoverlapping=True,
            outputs={p.name:digest(p.read_bytes()) for p in sorted(folder.iterdir())})
        (folder/"FIGURE_RECEIPT.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
        require(not out.exists(),"Output has appeared; preserve existing files")
        folder.rename(out)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
