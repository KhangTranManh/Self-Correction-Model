"""Pair-level chart of group and individual B31 effects."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase24.prepare import read, verify_sums
from .senses import ROOT


def draw():
    verify_sums(ROOT)
    with (ROOT/"pair-effects.csv").open() as f:
        data=list(csv.DictReader(f))
    labels=[r["pair"] for r in data[:16]]
    report=read(ROOT/"report.json")
    ink,gray="#172e43","#516579"
    colors=("#00776b","#ab5123")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":ink,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.spines.bottom":False,"axes.titleweight":"bold","axes.titlecolor":ink})
    fig=plt.figure(figsize=(13.0,8.3),facecolor="white")
    fig.text(.05,.944,"B31 neuron groups across two uses of the same words",fontsize=18,weight="bold")
    fig.text(.05,.896,"Pythia 6.9B   /   Step 143,000   /   64 held-out sentences   /   Two opposing cues per use",color=gray)
    for j,(dose,title) in enumerate(zip(("margin","unit"),("A    Matched initial score","B    Matched edit length"))):
        ax=fig.add_axes([.17+j*.43,.19,.36,.60])
        y=np.arange(16)
        rows=data[16*j:16*(j+1)]
        assert [r["pair"] for r in rows]==labels
        for k in range(1,16,2):
            ax.axhspan(k-.5,k+.5,color="#f2f6fa",zorder=0)
        vals=np.array([[float(r[key]) for r in rows] for key in ("group_other","group_own")])
        ax.axvline(0,color=gray,lw=1)
        ax.hlines(y,vals[0],vals[1],color="#9caec1",lw=2)
        for i,mark in enumerate(("x","o")):
            ax.scatter(vals[i],y,marker=mark,color=colors[1-i],s=45,zorder=5-i,
                       label=("Other use","Same use")[i])
        ax.set_ylim(15.6,-.6)
        ax.set_yticks(y,labels if j==0 else [])
        ax.tick_params(length=0,pad=7)
        ax.set_title(title,loc="left",pad=14,fontsize=12)
        ax.grid(axis="x",color="#d2dde4",lw=.65)
        ax.set_xlabel("Attenuation removed by restoring 32 neurons (logits)",labelpad=10)
        result=report["results"][dose]["group_advantage"]
        lo,hi=result["ci"]
        fig.text(.17+j*.43,.082,f"Mean difference {result['mean']:+.4f}    95% interval [{lo:+.4f}, {hi:+.4f}]",fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc="upper right",bbox_to_anchor=(.977,.892),frameon=False)
    fig.text(.05,.024,"Each point averages both uses and both cue polarities. Groups were selected before scoring these sentences. The panels have separate scales.",fontsize=9.4,color=gray)
    fig.savefig(Path(__file__).with_name("figures")/"b31-senses.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    draw()
