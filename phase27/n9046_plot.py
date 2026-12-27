"""Per-scenario clamp effects, direct head screen and isolated validation."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from phase24.prepare import read,verify_sums
from .n9046 import ROOT


def draw():
    verify_sums(ROOT)
    report=read(ROOT/"report.json")
    with (ROOT/"scenario-effects.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (ROOT/"direct.csv").open() as f:
        scan={r["source"]:float(r["discovery"]) for r in csv.DictReader(f)}
    table=np.array([[scan[f"B{i}H{j}"] for j in range(32)] for i in range(1,31)])
    ink,teal,rust,gray="#152e45","#00796e","#b54229","#53677c"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":gray,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.spines.bottom":False,"axes.titleweight":"bold","axes.titlecolor":ink})
    fig=plt.figure(figsize=(14,8.5),facecolor="white")
    fig.text(.058,.936,"Which heads change the effect of B31 neuron 9046?",fontsize=18,weight="bold")
    fig.text(.058,.895,"Pythia 6.9B    /    Step 143,000    /    Same answer words (hot and cold) across physical and social settings",color=gray)
    a=fig.add_axes([.076,.56,.375,.24])
    b=fig.add_axes([.076,.15,.375,.24])
    c=fig.add_axes([.58,.15,.365,.65])
    for ax in (a,b,c):
        ax.tick_params(length=0,pad=6)
    a.set_title("A    Restoring 9046 in 32 scenarios",loc="left",pad=16)
    for x,key,color in ((0,"physical",teal),(1,"social",rust)):
        y=np.array([float(r[key])*1e3 for r in rows])
        a.scatter(x+.18*np.random.default_rng(46).uniform(-1,1,len(y)),y,s=18,color=color,alpha=.55)
        val=report["replication"]["all"]["effect"][key]
        a.plot([x-.24,x+.24],[val["mean"]*1e3]*2,lw=2,color=ink)
        a.plot([x,x],np.array(val["ci"])*1e3,lw=1.8,color=ink)
    a.set_xlim(-.5,1.5)
    a.set_xticks([0,1],["Temperature","Social reaction"])
    a.set_ylabel("Attenuation removed\n(1/1,000 logit)")
    a.axhline(0,color=gray,ls=":",lw=1)
    b.set_title("B    Isolated paths on 16 new scenarios",loc="left",pad=16)
    labels=[]
    b.axvline(0,color=gray,ls=":",lw=1)
    for i,k in enumerate(("first","second","third","control","joint","mlp")):
        r=report["results"][k]
        labels.append("Top three" if k=="joint" else r["source"]+(" *" if k=="control" else ""))
        v=r["isolated"]
        color=teal if r.get("modulates") else gray
        b.plot(np.array(v["ci"])*1e3,[5-i]*2,color=color,lw=2)
        b.scatter(v["mean"]*1e3,5-i,color=color,s=33,zorder=3)
    b.set_yticks(np.arange(5,-1,-1),labels)
    b.set_ylim(-.65,5.65)
    b.set_xlabel("Reduction of the context gap via 9046 (1/1,000 logit)",labelpad=7)
    c.set_title("C    Discovery screen of 960 heads",loc="left",pad=16)
    limit=abs(table).max()
    mesh=c.imshow(table*1e3,vmin=-limit*1e3,vmax=limit*1e3,cmap="RdBu_r",aspect="auto")
    c.set_xticks(list(range(0,32,4))+[31])
    c.set_yticks([0,4,9,14,19,24,29],[1,5,10,15,20,25,30])
    c.set_ylabel("Block")
    c.set_xlabel("Head index (zero-based)")
    for ix in read(ROOT/"raw/selection.json")["joint"]:
        c.add_patch(plt.Rectangle((ix%32-.5,ix//32-.5),1,1,fill=False,lw=1.7,color=ink))
    cb=fig.colorbar(mesh,cax=fig.add_axes([.61,.073,.305,.013]),orientation="horizontal")
    cb.ax.tick_params(length=0,labelsize=8)
    fig.text(.55,.017,"Direct reduction of the local gap (1/1,000 logit). Outlines mark selected heads.",color=gray,fontsize=9)
    fig.text(.052,.042,"A   Each dot averages two cues. Bars show the mean and 97.5% interval.",color=gray,fontsize=9)
    fig.text(.052,.017,"B   Intervals are 95%. The asterisk marks the comparison head.",color=gray,fontsize=9)
    fig.savefig(Path(__file__).with_name("figures")/"n9046-trace.png",dpi=132)
    plt.close(fig)


if __name__=="__main__":
    draw()
