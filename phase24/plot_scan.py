"""Render the R24-1 trajectories and consecutive margin changes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run_scan import OUT, read


def main():
    data=read(OUT/"report.json")["contrasts"]
    keys=list(data)
    labels={"conflict":"conflict","agreement":"reverse agreement","Q":"challenge","P":"endorse",
            "upstream":"B18H21 swap","full_s19":"full S19","answer_axis":"direct S19",
            "orthogonal_remainder":"remainder S19"}
    rows=[" · ".join(labels.get(x,x) for x in key.split("/")[1:]) for key in keys]
    fig,axes=plt.subplots(1,2,figsize=(13.5,6.5),gridspec_kw={"width_ratios":[6,5]})
    for ax,column,title,steps in zip(axes,("states","block_delta"),
                                    ("Margin difference by residual state","Change in margin difference by block"),
                                    ([f"S{x}" for x in range(27,33)],[f"B{x}" for x in range(28,33)])):
        values=np.array([data[k][column] for k in keys])
        limit=max(.001,abs(values).max())
        image=ax.imshow(values,aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
        ax.set_xticks(range(len(steps)),steps)
        ax.set_yticks(range(len(rows)),rows if ax==axes[0] else [""]*len(rows))
        ax.set_title(title,pad=14)
        ax.axhline(7.5,lw=2,color="white")
        for i,row in enumerate(values):
            for j,v in enumerate(row):
                ax.text(j,i,f"{v:+.3f}",ha="center",va="center",fontsize=8,
                        color="white" if abs(v)>.66*limit else "#17202a")
        fig.colorbar(image,ax=ax,shrink=.72,label="logit")
    fig.suptitle("Phase 24 | S27–S32 paired trajectories",fontsize=18,fontweight="bold")
    fig.text(.5,.02,"Top eight rows use Phase 22 interventions. Bottom four use Phase 23 feedback. S32 uses native logits.",
             ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.95))
    fig.savefig(OUT/"trajectory-atlas.png",dpi=160)


if __name__=="__main__":
    main()
