"""Render the descriptive R23-0c and R23-0d closeout."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .diagnostics import OUT, TRACE, read, digest, write_csv


def main():
    report=read(TRACE/"report.json")
    with (TRACE/"paired.csv").open() as f:
        pairs=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    results=[]
    for ax,key,title in zip(axes,["margin","old"],["Correct answer vs fixed alternative","Proposal vs all other answers"]):
        ax.axhline(0,color="#64748b",lw=.8)
        ax.axvspan(18,20,color="#e2e8f0")
        ax.axvspan(30,32,color="#fef3c7")
        for status,color,label in (("wrong","#007a72","Wrong proposal"),("right","#ab4139","Correct proposal")):
            sub=[r for r in pairs if r["contrast"]=="Q-P" and r["status"]==status]
            m=np.array([float(r[key]) for r in sub]).reshape(-1,33)
            x,y=m[:,18],m[:,20]
            results.append(dict(readout=key,proposal=status,n=len(x),increased=int(sum(y>x)),
                                neg_to_pos=int(sum((x<0)&(y>0))),pos_to_neg=int(sum((x>0)&(y<0))),
                                originals_increasing=int(sum((y-x).reshape(8,-1).mean(1)>0))))
            ax.plot(range(33),m.mean(0),lw=2.2,color=color,label=label)
            ax.scatter([18,20,31,32],m.mean(0)[[18,20,31,32]],s=22,color=color)
        ax.set(title=title,xlim=(0,32),ylim=(-.105,.06),xlabel="Residual state",xticks=[0,4,8,12,16,18,20,24,28,32])
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Mean margin change (logits)")
    axes[1].legend(frameon=False,loc="upper left")
    fig.suptitle("Challenge minus endorsement across 32 blocks",fontweight="bold",fontsize=15)
    fig.text(.5,.02,"Frozen final-layer readout  •  8 pilot originals  •  96 wrong and 32 correct proposals  •  Shaded regions show B18–20 and B30–32",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.98))
    fig.savefig(Path(__file__).parents[1]/"feedback-trace.png",dpi=160)
    write_csv("transitions.csv",results,TRACE)
    for root in (OUT,TRACE):
        paths=sorted(p for p in root.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
        (root/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(root).as_posix()}\n" for p in paths))


if __name__=="__main__":
    main()
