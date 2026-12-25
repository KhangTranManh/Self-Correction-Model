"""Plot native S32 recipient-clamp effects by adjacent edge and branch."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run_edges import ROOT
from .prepare import read

STAGES=(("p22/conflict","Conflict rule"),("p22/agreement","Reverse agreement"),
        ("p23/wrong","Challenge wrong proposal"),("p23/wrong_reverse","Reverse wrong proposal"))
BRANCHES=(("attention","attention"),("attention","mlp"),("mlp","attention"),("mlp","mlp"))


def main():
    rows=read(ROOT/"report.json")["routes"]
    values={(r["cohort"],r["sender"],r["sender_branch"],r["receiver_branch"]):r["final_k"]["mean"]
            for r in rows if r["adjacent"]}
    matrices=[np.array([[values[key,s,a,b] for a,b in BRANCHES] for s in range(28,32)]) for key,_ in STAGES]
    lim=max(abs(m).max() for m in matrices)
    fig,axes=plt.subplots(2,2,figsize=(12,7.2))
    for ax,(_,title),matrix in zip(axes.flat,STAGES,matrices):
        im=ax.imshow(matrix,cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(4),[f"{a.capitalize()}\n→ {b.capitalize()}" for a,b in BRANCHES],fontsize=8)
        ax.set_yticks(range(4),[f"B{s} → B{s+1}" for s in range(28,32)],fontsize=9)
        for i,row in enumerate(matrix):
            for j,v in enumerate(row):
                ax.text(j,i,f"{v:+.4f}",ha="center",va="center",fontsize=9,
                        color="white" if abs(v)>.65*lim else "#17202a")
    fig.colorbar(im,cax=fig.add_axes([.91,.20,.015,.60]),label="Change in native S32 margin (logit)")
    fig.suptitle("R24-2 | Effect of holding one receiving branch fixed",fontsize=17,fontweight="bold")
    fig.text(.5,.025,"Sender replacement first. Recipient clamp effect relative to natural recomputation. 24 originals per panel.",
             ha="center",fontsize=9)
    fig.subplots_adjust(left=.09,right=.87,bottom=.12,top=.87,wspace=.38,hspace=.46)
    fig.savefig(ROOT/"edge-atlas.png",dpi=160)


if __name__=="__main__":
    main()
