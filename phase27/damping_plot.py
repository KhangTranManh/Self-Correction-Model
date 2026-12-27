"""Draw a compact dose and token-pair figure from verified T1-T6 results."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from .damping import ROOT,MULTIPLIERS
from phase24.prepare import verify_sums,read


def draw():
    verify_sums(ROOT)
    report=read(ROOT/"report.json")
    with (ROOT/"pair-summary.csv").open(newline="",encoding="utf8") as f:
        pairs=list(csv.DictReader(f))
    ink,teal,red,gray="#152e45","#00796e","#b54229","#617287"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":gray,"ytick.color":gray,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
                         "axes.titlecolor":ink,"axes.axisbelow":True})
    fig=plt.figure(figsize=(13.4,8.5),facecolor="white")
    fig.text(.065,.938,"B18H21   /   How later blocks respond to a change in answer strength",
             fontsize=17,weight="bold")
    fig.text(.065,.895,"Pythia 6.9B   ·   Step 143,000   ·   32 word pairs, four contexts per pair   ·   Changes in candidate logit margin",color=gray)
    a=fig.add_axes([.07,.54,.38,.25])
    b=fig.add_axes([.085,.145,.365,.235])
    c=fig.add_axes([.62,.115,.34,.68])
    def clean(ax,grid):
        ax.grid(axis=grid,color="#e5ebef",linewidth=.75)
        ax.tick_params(length=0,pad=6)
    def title(ax,t):
        ax.set_title(t,loc="left",pad=16,fontsize=12)
    clean(a,"y")
    title(a,"A    Dose response on 24 new pairs")
    doses=[0,*MULTIPLIERS]
    for field,color,label in (("fixed",ink,"Later writes fixed"),("free",teal,"Later writes free")):
        ys=[0]+[report["summary"]["new"][f"{m}_{field}"]["mean"] for m in MULTIPLIERS]
        a.plot(doses,ys,color=color,marker="o",ms=5,lw=2,label=label)
    a.set_xlabel("Multiple of the original order effect",labelpad=7)
    a.set_ylabel("Half-gap between signs",labelpad=5)
    a.set_xticks([0,.5,1,2,3,4])
    a.yaxis.set_major_locator(MaxNLocator(5))
    a.legend(frameon=False,loc="upper left",fontsize=9)
    clean(b,"x")
    title(b,"B    Attenuation lost when MLPs are fixed")
    b.axvline(0,color=gray,lw=.9)
    labels=["29","30","31","32","joint"]
    for i,l in enumerate(labels):
        cell=report["summary"]["new"]["clamp_"+l]
        lo,hi=cell["ci"]
        b.plot([lo,hi],[i,i],lw=2,color=ink if l=="joint" else teal)
        b.scatter(cell["mean"],i,s=40,color=ink if l=="joint" else teal,zorder=4)
    b.set_yticks(range(5),["B29","B30","B31","B32","All four"])
    b.set_ylim(4.6,-.6)
    b.xaxis.set_major_locator(MaxNLocator(5))
    b.set_xlabel("Mean and 95% pair bootstrap interval",labelpad=7)
    clean(c,"x")
    title(c,"C    Attenuation at a matched ±0.25 target")
    pairs.sort(key=lambda x:float(x["margin_attenuation"]),reverse=True)
    c.axvline(0,color=gray,lw=.9)
    for i,x in enumerate(pairs):
        v=float(x["margin_attenuation"])
        color=red if int(x["index"])<8 else teal
        c.plot([0,v],[i,i],lw=1.55,color=color)
        c.scatter(v,i,s=17,color=color,zorder=3)
    c.set_yticks(np.arange(len(pairs)),[x["pair"] for x in pairs],fontsize=8.7)
    c.set_ylim(len(pairs)-.3,-.8)
    c.xaxis.set_major_locator(MaxNLocator(6))
    c.set_xlabel("Positive values mean a narrower gap",labelpad=7)
    fig.text(.620,.852,"Original 8 pairs",color=red,fontsize=9)
    fig.text(.732,.852,"New 24 pairs",color=teal,fontsize=9)
    fig.text(.065,.032,"B and C use the predicted target before rounding and final normalization. Panel B uses the 24 new pairs. Individual clamp effects can interact.",fontsize=9,color=gray)
    out=Path(__file__).parent/"figures"/"damping.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    draw()

