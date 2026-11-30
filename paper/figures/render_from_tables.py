"""Redraw the paper's training figures from their hash-verified source tables.
This utility does not rerun numerical audits or generate model responses.
"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import argparse, csv, hashlib, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def draw(out):
    base=Path(__file__).resolve().parent
    provenance=json.loads((base/"figure_provenance.json").read_text())
    for name in ("interim_absolute_accuracy.csv","interim_paired_gaps.csv"):
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==provenance["files"][name]
    with (base/"interim_absolute_accuracy.csv").open() as handle:
        accuracy=list(csv.DictReader(handle))
    with (base/"interim_paired_gaps.csv").open() as handle:
        gaps=list(csv.DictReader(handle))
    for row in accuracy:
        row["seed"]=int(row["seed"])
        if row["status"]=="observed":
            row["correct"]=int(row["correct"]);row["questions"]=int(row["questions"])
            row["accuracy_percent"]=float(row["accuracy_percent"])
    for row in gaps:
        row["seed"]=int(row["seed"])
        for key in ("difference_pp","lower_95_pp","upper_95_pp"):row[key]=float(row[key])
    out.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.6), sharey=True)
        colors = ["#687680", "#277757", "#a44735", "#9b7228"]
        names = ["Before fault\nround 5", "Clean verifier\nround 35", "Systematic fault\nround 35", "Random fault\nround 35"]
        for ax, seed in zip(axes, (173, 271, 1173)):
            rs = [r for r in accuracy if r["seed"] == seed]
            for y, row, color in zip((3, 2, 1, 0), rs, colors):
                if row["status"] == "observed":
                    value = row["accuracy_percent"]
                    ax.barh(y, value, height=.62, color=color)
                    label = (Decimal(100) * Decimal(row["correct"]) / Decimal(row["questions"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    ax.text(value-3, y, f"{label}%\n{row['correct']}/{row['questions']}", ha="right", va="center", color="white", fontsize=8.5)
                else:
                    ax.text(4, y, "Not observed\nin saved snapshot", ha="left", va="center", fontsize=8.5, color="#555555")
            ax.set(xlim=(0,100), xticks=(0,50,100), yticks=(3,2,1,0), yticklabels=names, ylim=(-.6,3.6), xlabel="Accuracy (%)")
            ax.grid(axis="x", alpha=.16)
            ax.set_axisbelow(True)
            ax.set_title(f"Seed {seed}\n" + ("Fresh 2,048 questions" if seed == 1173 else "Development 256 questions"), fontsize=9.5, pad=12)
        fig.suptitle("Saved addition accuracy before and after fault exposure", x=.02, y=.97, ha="left", fontsize=11, fontweight="bold")
        fig.text(.02,.08,"The two development seeds share their test set. The fresh seed uses a separate test set.\nNo pooled estimate or completed recovery endpoint is shown. Missing results are not zeros.", fontsize=8.3, va="bottom")
        fig.subplots_adjust(left=.18,right=.97,bottom=.23,top=.76,wspace=.14)
        for ext in ("png","pdf"):
            fig.savefig(out / ("interim_absolute_accuracy."+ext), dpi=300)
        plt.close(fig)

        fig, axes = plt.subplots(1,2,figsize=(7.2,4.8),sharey=True)
        for ax, contrast, title in zip(axes,("clean_minus_faulty","pre_fault_minus_faulty"),
                                      ("A  Clean minus faulty at round 35", "B  Pre-fault minus faulty")):
            for y, seed in zip((2,1,0),(173,271,1173)):
                row = next(r for r in gaps if r["seed"]==seed and r["contrast"]==contrast)
                m,lo,hi = (row[k] for k in ("difference_pp","lower_95_pp","upper_95_pp"))
                color = "#70478b" if seed==1173 else "#226486"
                ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt="D" if seed==1173 else "o",color=color,
                            capsize=4,markersize=5,linewidth=1.7)
                ax.text((lo+hi)/2,y+.18,f"{m:.2f} [{lo:.2f}, {hi:.2f}]",ha="center",fontsize=8.2,color=color)
            ax.axvline(0,color="#707070",linewidth=.8)
            if contrast=="clean_minus_faulty":
                ax.axvline(5,color="#b07b21",linestyle="--",linewidth=1)
                ax.text(5,2.56,"5 pp point gate",ha="center",fontsize=8,color="#855a15")
            ax.axhline(.5,color="#cccccc",linewidth=.7)
            ax.set(xlim=(-2,17),ylim=(-.45,2.8),xticks=(0,5,10,15),yticks=(2,1,0),
                   yticklabels=("Development 173\nn = 256","Development 271\nn = 256","Fresh 1173\nn = 2,048"),xlabel="Difference (percentage points)")
            ax.set_title(title,fontsize=9.4,pad=13)
            ax.grid(axis="x",alpha=.12)
        fig.suptitle("Discovery deficit and loss from pre-fault performance differ",x=.02,y=.97,ha="left",fontsize=11,fontweight="bold")
        fig.text(.02,.035,"Points and 95% paired-question bootstrap intervals condition on each fixed policy pair.\nDevelopment intervals are descriptive; fresh-seed intervals are post-launch exploratory.\nThe five-point discovery gate uses the observed difference in A, not the interval bounds.\nNo uncertainty over future training seeds is estimated; there is no pooled result.",fontsize=8.2,va="bottom")
        fig.subplots_adjust(left=.20,right=.99,bottom=.28,top=.78,wspace=.23)
        for ext in ("png","pdf"):
            fig.savefig(out / ("interim_discovery_gaps."+ext),dpi=300)
        plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    draw(parser.parse_args().out)
