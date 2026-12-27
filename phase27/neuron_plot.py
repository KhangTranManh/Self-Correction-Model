"""Plot validation results from Phase 27 B31 group patches."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from .b31_neurons import ROOT,PAIRS
from phase24.prepare import verify_sums,read


def plot():
    verify_sums(ROOT)
    report=read(ROOT/"report.json")
    lock=read(ROOT/"raw/neuron-lock.json")
    with np.load(ROOT/"raw/neurons.npz",allow_pickle=False) as data:
        acts=data["activations"].astype(np.float32)
        w=data["coefficients"]
    score=((acts[:,2]-acts[:,1])*w*.5).reshape(88,4,-1).mean(1)
    top=lock["groups"]["top16"]
    with (ROOT/"pair-effects.csv").open(encoding="utf8") as stream:
        old=list(csv.DictReader(stream))[:32]
    navy,teal,orange,grey="#15334a","#007b72","#bd4a29","#526a7b"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":navy,
                         "axes.labelcolor":navy,"axes.titlecolor":navy,"xtick.color":grey,
                         "ytick.color":grey,"axes.spines.top":False,"axes.spines.left":False,
                         "axes.spines.right":False,"axes.spines.bottom":False,"axes.axisbelow":True})
    fig=plt.figure(figsize=(14.8,9.5))
    fig.text(.045,.944,"B31 MLP    /    Which neurons reduce the effect of the B18H21 edit?",weight="bold",fontsize=18)
    fig.text(.045,.901,"Frozen Pythia 6.9B    ·    Final query    ·    Two opposite edits targeting ±0.25 logit    ·    All sets selected before validation",color=grey,fontsize=11)
    left=fig.add_axes([.165,.525,.34,.278])
    right=fig.add_axes([.626,.155,.35,.648])
    low=fig.add_axes([.09,.128,.413,.252])
    for ax in (left,right,low):
        ax.tick_params(length=0,pad=6)
    def heading(ax,label):
        ax.set_title(label,loc="left",fontsize=12,weight="bold",pad=15)
    heading(left,"A    Clamps on 24 unseen word pairs")
    left.axvline(0,color=grey,lw=.8)
    left.grid(axis="x",color="#e4ebee")
    keys=["random_mean","clamp_matched64","clamp_top16","clamp_top64","clamp_top256","clamp_top1024",
          "clamp_opposing64","clamp_union128","clamp_whole"]
    for i,k in enumerate(keys):
        value=report["results"]["fresh"][k]
        color=teal if 2<=i<=5 else orange if i==6 else navy
        left.plot(value["ci"],[i,i],lw=2,color=color)
        left.scatter(value["mean"],i,color=color,s=30,zorder=3)
    left.set_yticks(range(len(keys)),["Random 64","Activation-matched 64","Top 16","Top 64","Top 256","Top 1,024",
                                      "Opposing 64","Top + opposing","Whole B31 MLP"])
    left.set_ylim(len(keys)-.5,-.5)
    left.xaxis.set_major_locator(MaxNLocator(5))
    left.set_xlabel("Attenuation lost (logits), with 95% pair intervals",labelpad=8)
    heading(low,"B    Top 16 neurons on the same unseen words")
    v=score[64:,top].T
    lim=max(1e-9,np.max(abs(v)))
    im=low.imshow(v,vmin=-lim,vmax=lim,aspect="auto",cmap="BrBG",interpolation="nearest")
    low.set_yticks(range(16),[str(x) for x in top],fontsize=7.7)
    low.set_xticks(range(24),[p[0] for p in PAIRS[32:]],rotation=58,ha="right",fontsize=8)
    low.set_ylabel("Neuron ID",labelpad=7)
    fig.colorbar(im,cax=fig.add_axes([.512,.128,.008,.252])).ax.tick_params(labelsize=7)
    heading(right,"C    Which set works on familiar words?")
    old.sort(key=lambda r:float(r["local64"]),reverse=True)
    right.grid(axis="x",color="#e4ebee")
    right.axvline(0,color=grey,lw=.8)
    for j,z in enumerate(old):
        a,b=float(z["local64"]),float(z["rotated64"])
        right.plot([a,b],[j,j],color="#bdd0d5",lw=1.2)
        right.scatter(b,j,color=orange,s=20,zorder=3)
        right.scatter(a,j,color=teal,s=23,zorder=4)
    right.set_yticks(range(len(old)),[r["pair"] for r in old],fontsize=9)
    right.set_ylim(len(old)-.25,-.8)
    right.xaxis.set_major_locator(MaxNLocator(5))
    right.set_xlabel("Attenuation lost when 64 neurons are fixed (logits)",labelpad=8)
    fig.text(.626,.857,"Current pair",color=teal,weight="bold")
    fig.text(.746,.857,"Different pair",color=orange,weight="bold")
    fig.text(.045,.02,"A and C show interventions. B shows projected contributions for each pair, labeled by its first word. Green indicates attenuation and brown indicates amplification.",fontsize=9,color=grey)
    fig.savefig(Path(__file__).parent/"figures"/"b31-neurons.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    plot()
