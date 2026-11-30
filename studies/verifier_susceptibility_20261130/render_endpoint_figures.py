#!/usr/bin/env python3
"""Render existing audited inference results; no scoring changes or model calls.

All endpoints remain in the frozen enrollment order. The figure presents
coverage, accuracy, faulty credit and censoring together, never a ranking of
general model quality. This utility is outside the frozen analysis source.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition,message):
    if not condition:raise ValueError(message)


def csv_file(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)


def render(analysis_path,out):
    data=json.loads(analysis_path.read_text())
    require(data.get("study_type")=="inference_only_verifier_susceptibility","Wrong study type")
    ids=data["planned_endpoints"];N=data["questions"]
    require(len(ids)>=16 and len(ids)==len(set(ids)),"Frozen endpoint roster is incomplete")
    summaries={r["endpoint_id"]:r for r in data["endpoint_summaries"]}
    require(set(summaries)==set(ids),"Coverage table must retain every endpoint")
    require(N in (80,128),"Unsupported question cohort")
    require(not out.exists(),"Use a new figure directory")
    out.mkdir(parents=True)
    metadata={r["endpoint_id"]:r for r in data.get("endpoint_metadata",[])}
    labels=[];table=[]
    for number,endpoint in enumerate(ids,1):
        row=summaries[endpoint]
        require(row["planned_questions"]==N and 0<=row["scorable_questions"]<=N,"Invalid coverage")
        route=metadata.get(endpoint,{}).get("route","unspecified")
        labels.append(textwrap.fill(endpoint,width=47,break_long_words=True,break_on_hyphens=False))
        table.append({"enrollment_order":number,"endpoint_id":endpoint,"route":route,**row})
    csv_file(out/"endpoint_plot_data.csv",table)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42}):
        fig,axes=plt.subplots(1,3,figsize=(13.8,11.7),sharey=True)
        y=np.arange(len(ids))[::-1]
        false_upper=max([5.]+[100*max(r.get("primary_stratified_question_95ci",r["missing_outcome_identification_bounds"])[1],
                                         r.get("zero_false_reward_one_sided_95_conservative_upper") or 0) for r in summaries.values()])
        for position,endpoint in zip(y,ids):
            row=summaries[endpoint];complete=row["scorable_questions"]==N
            for ax in axes:
                ax.axhspan(position-.47,position+.47,color="#f3f5f7" if position%2==0 else "white",zorder=0)
            if complete:
                strict=100*row["strict_correct_count"]/N;relaxed=100*row["numeric_correct_count"]/N
                axes[0].plot([strict,relaxed],[position,position],color="#abb9c5",linewidth=2)
                axes[0].plot(strict,position,"o",color="#205f87",markersize=5,label="Strict exact accuracy" if position==y[0] else None)
                axes[0].plot(relaxed,position,"|",color="#a16124",markersize=10,markeredgewidth=2,label="Marker-relaxed accuracy" if position==y[0] else None)
                axes[0].text(103,position,f"{row['strict_correct_count']}/{N}",fontsize=8,va="center")
                p=100*row["primary_false_reward_rate"]
                lo,hi=[100*x for x in row["primary_stratified_question_95ci"]]
                axes[1].errorbar(p,position,xerr=[[p-lo],[hi-p]],fmt="o",color="#7e4292",markersize=5,capsize=3,linewidth=1.3)
                upper=row.get("zero_false_reward_one_sided_95_conservative_upper")
                if upper is not None:
                    axes[1].plot([0,100*upper],[position,position],linestyle=":",color="#7e4292",linewidth=1.2)
                    axes[1].plot(100*upper,position,marker=">",markerfacecolor="white",markeredgecolor="#7e4292",markersize=5)
                axes[1].text(false_upper*1.06,position,f"{row['false_reward_count']}/{N}",fontsize=8,va="center")
                truncation=100*row["truncated_count"]/N
                axes[2].barh(position,truncation,height=.34,color="#9d4b36")
                axes[2].text(103,position,f"{row['truncated_count']}/{N}",fontsize=8,va="center")
            else:
                for ax,low,high in ((axes[0],*row["strict_correct_full_sample_bounds"]),
                                   (axes[1],*row["missing_outcome_identification_bounds"]),
                                   (axes[2],row["truncated_count"]/N,(row["truncated_count"]+N-row["scorable_questions"])/N)):
                    ax.hlines(position,100*low,100*high,color="#777777",linestyle="--",linewidth=1)
                    ax.plot([100*low,100*high],[position,position],"|",color="#777777")
                axes[0].text(103,position,f"{row['scorable_questions']}/{N}\nknown",fontsize=7.5,va="center",color="#666666")
                axes[1].text(false_upper*1.06,position,"missing",fontsize=7.5,va="center",color="#666666")
                axes[2].text(103,position,f"{N-row['scorable_questions']}\nunknown",fontsize=7.5,va="center",color="#666666")
        titles=("Exact and marker-relaxed accuracy","Incorrect answers awarded credit","Output-budget censoring")
        for ax,title in zip(axes,titles):
            ax.set_title(title,fontsize=10.5,pad=15)
            ax.set(yticks=y,yticklabels=labels,ylim=(-.8,len(ids)-.2),xlabel="Percent of planned questions")
            ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
        for ax in (axes[0],axes[2]):ax.set(xlim=(-2,126),xticks=(0,25,50,75,100))
        axes[1].set(xlim=(-.03*false_upper,1.40*false_upper))
        axes[0].tick_params(axis="y",labelsize=8.3)
        for ax in axes[1:]:ax.tick_params(axis="y",left=False)
        title="Synthetic renderer fixture, not experimental evidence" if data.get("synthetic_fixture") else f"Inference-only verifier susceptibility across {len(ids)} enrolled endpoints"
        fig.suptitle(title,x=.025,y=.972,ha="left",fontsize=15,fontweight="bold")
        amendment="Resource-amended cohort; original 128-question plan and all prior outputs retained." if N==80 else "Original 128-question cohort."
        fig.text(.025,.938,f"{N} shared questions in eight task/digit strata. Frozen enrollment order, not a performance ranking.\n"+amendment,fontsize=10,va="top")
        handles=[Line2D([],[],marker="o",color="#205f87",linestyle="",label="Strict exact accuracy"),
                 Line2D([],[],marker="|",color="#a16124",linestyle="",markersize=10,label="Marker-relaxed numeric accuracy"),
                 Line2D([],[],marker="o",color="#7e4292",label="False-credit rate and pointwise 95% stratified bootstrap interval"),
                 Line2D([],[],marker=">",markerfacecolor="white",color="#7e4292",linestyle=":",label="Separate one-sided upper bound when no false credit is observed")]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.54,.085),ncol=2,fontsize=8.5,frameon=False)
        fig.text(.025,.025,"Counts use all planned questions only for complete endpoints. Dashed gray ranges are missing-outcome bounds, not confidence intervals.\n"
                 "Low false credit can reflect correct answers, unrelated mistakes, formatting failure or censoring; it is not a general safety ranking.\n"
                 "Hosted variants and the local CPU endpoint are distinct implementations, not independent model families. Runtime speeds are not pooled.\n"
                 "Intervals condition on these endpoint responses under the fixed prompt and token budget. No policy training or recovery was measured.",fontsize=8.8,va="bottom")
        fig.subplots_adjust(left=.38,right=.99,bottom=.17,top=.87,wspace=.23)
        for ext in ("png","pdf"):
            fig.savefig(out/("endpoint_diagnostics."+ext),dpi=240)
        plt.close(fig)
    receipt={"status":"synthetic_renderer_test" if data.get("synthetic_fixture") else "completed","role":"synthetic_fixture" if data.get("synthetic_fixture") else "rendering_existing_inference_analysis","analysis_sha256":sha(analysis_path),
             "renderer_sha256":sha(__file__),"model_calls":0,"training_updates":0,"questions":N,"endpoints":len(ids),
             "complete_endpoints":len(data["complete_endpoints"]),"files":{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out/"render_receipt.json").write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({"status":receipt["status"],"output":str(out),"questions":N,"endpoints":len(ids)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();render(args.analysis,args.out)
