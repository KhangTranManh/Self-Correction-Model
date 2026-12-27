"""Plot aligned virtual readouts alongside predictions for real table queries."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from phase24.prepare import read, verify_sums
from .semantic_transfer import ROOT


def draw():
    verify_sums(ROOT)
    data = read(ROOT/"report.json")["metrics"]
    fit = read(ROOT/"transfer.json")["loss"]
    with (ROOT/"transfer.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    ink, teal, red, gray = "#172e43", "#007c76", "#bd512c", "#53677c"
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "text.color":ink,
                         "axes.labelcolor":ink, "xtick.color":gray, "ytick.color":gray,
                         "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                         "axes.spines.bottom":False, "axes.titleweight":"bold", "axes.titlecolor":ink,
                         "axes.axisbelow":True})
    fig = plt.figure(figsize=(13.2,5.7), facecolor="white")
    fig.text(.055,.91,"How much does answer-vector alignment tell us?", fontsize=18, weight="bold")
    fig.text(.055,.85,"Frozen Pythia 6.9B    /    Step 143,000    /    Opposite edits at B18H21, final query",color=gray)
    a = fig.add_axes([.07,.22,.36,.48])
    b = fig.add_axes([.655,.22,.31,.48])
    for ax in (a,b):
        ax.grid(color="#e4ebef",lw=.8)
        ax.tick_params(length=0,pad=6)
    a.set_title("A    Actual answer scores on table lookups",loc="left",pad=16,fontsize=12)
    for subset, name, color, marker in ((pairs[:32],"32 familiar",teal,"o"),(pairs[32:],"24 fresh",red,"^")):
        x,y = (np.array([float(r[k]) for r in subset]) for k in ("fraction","loss"))
        a.scatter(x,y,color=color,marker=marker,s=33,alpha=.85,
                  label=f"{name}    rₛ = {spearmanr(x,y).statistic:.2f}")
    xx = np.array([.18,.65])
    a.plot(xx,fit["intercept"]+fit["slope"]*xx,lw=1.4,color=teal,alpha=.8)
    a.axhline(0,color=gray,lw=.7)
    a.set_xlabel("Fraction of answer-vector length in B18H21 space",labelpad=8)
    a.set_ylabel("Target minus observed half-gap (logits)",labelpad=7)
    a.legend(loc="upper left",frameon=False,fontsize=9)
    b.set_title("B    Controlled changes on 64 sentences",loc="left",pad=16,fontsize=12)
    b.axvline(0,color=gray,lw=.9)
    labels = []
    for i,(key,field,label) in enumerate((("loss","geometry","Alignment"),("loss","context","Context"),
                                         ("recovery","geometry","B31 / alignment"),("recovery","context","B31 / context"))):
        m = data[key][field]
        labels.append(label)
        color = teal if field=="geometry" else red
        b.plot(m["ci95"],[3-i]*2,lw=2.3,color=color)
        b.scatter([m["mean"]],[3-i],color=color,s=43,zorder=5)
    b.set_yticks([3,2,1,0],labels)
    b.set_ylim(-.6,3.6)
    b.set_xlabel("Change in attenuation (logits) with 95% interval",labelpad=8)
    fig.text(.055,.055,"A   The line uses only the familiar pairs.     B   Virtual alignment 0.50 minus 0.22 and relevant minus unrelated context. B31 shows the clamp effect.",color=gray,fontsize=9.3)
    fig.savefig(Path(__file__).with_name("figures")/"semantic-axis.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    draw()
