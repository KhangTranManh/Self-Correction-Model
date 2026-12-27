"""An algebraic check of the change in sign at the GELU, without another model run."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase24.edges_report import archive,write_csv
from phase24.prepare import check,verify_sums,digest
from phase25.prepare import freeze
from .n9046 import ROOT


def gelu(x):
    return x*ndtr(x)


def response(center,delta):
    return .5*(gelu(center+delta)-gelu(center-delta))


def analyze():
    origin=verify_sums(ROOT)
    plan,_,raw=archive(ROOT)
    cases=[g["cases"][key] for g in raw[plan["parity_groups"]:] for key in ("p0","s0","p1","s1")]
    z,a=[np.array([[arm[k] for arm in r["arms"]] for r in cases]) for k in ("z","a")]
    center=z.mean(axis=1)
    dz=(z[:,0]-z[:,1])/2
    da=(a[:,0]-a[:,1])/2
    check((dz>0).all() and all(r["coef"]<0 for r in cases),"common orientation")
    root=brentq(lambda v: ndtr(v)+v*np.exp(-.5*v*v)/np.sqrt(2*np.pi),-2.,0.)
    def change(x):
        return int((x[::2]*x[1::2]<0).sum())
    def reverse(x):
        return x.reshape(-1,2)[:,::-1].reshape(-1)
    estimate=response(center,dz)
    center_only=response(reverse(center),dz)
    size_only=response(center,reverse(dz))
    same_delta=response(center,dz.mean())
    shared_center=response(.5*(center+reverse(center)),dz)
    out=dict(parent=origin,turn=root,observed_opposite=change(da),sign_matches=int((estimate*da>0).sum()),
             same_delta_opposite=change(same_delta),shared_center_opposite=change(shared_center),
             swapped_center_sign_changes=int((da*center_only<0).sum()),swapped_size_sign_changes=int((da*size_only<0).sum()),
             physical_negative=int((da[::2]<0).sum()),social_negative=int((da[1::2]<0).sum()))
    freeze(ROOT/"gelu.json",out)
    rows=[dict(scenario=i//4,expected=("hot","cold")[i//2%2],use=("temperature","social")[i%2],
               midpoint=center[i],input_half_change=dz[i],observed=da[i],fp64=estimate[i],
               swap_midpoint=center_only[i],swap_size=size_only[i],same_size=same_delta[i],
               same_midpoint=shared_center[i]) for i in range(len(cases))]
    write_csv(ROOT/"gelu.csv",rows)
    (ROOT/"gelu.sha256").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in ("SHA256SUMS","gelu.json","gelu.csv")),encoding="ascii")
    print(out)
    ink,teal,rust,gray="#172e43","#00776b","#bb4c2a","#53677c"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":gray,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.spines.bottom":False,"axes.titleweight":"bold","axes.titlecolor":ink})
    fig=plt.figure(figsize=(13.2,5.8),facecolor="white")
    fig.text(.06,.915,"Where the response of neuron 9046 changes sign",fontsize=18,weight="bold")
    fig.text(.06,.85,"128 prompts    /    B18H21 edited toward hot or cold    /    Both contexts receive the same edit direction",color=gray)
    x=np.linspace(-4,3.5,800)
    for j in range(2):
        ax=fig.add_axes([.074+.49*j,.225,.39,.46])
        ax.grid(color="#e9eff3",lw=.8)
        ax.tick_params(length=0,pad=7)
        ax.axvline(root,ls="--",lw=1.3,color=gray)
        ax.axhline(0,lw=1,color=gray)
        if j==0:
            ax.plot(x,gelu(x),color=ink,lw=2.2)
            ax.set_ylim(-.42,2.65)
            ax.set_xlim(-4,2.6)
            ax.annotate("Minimum at -0.752",xy=(root,gelu(root)),xytext=(-3.7,.85),
                        arrowprops=dict(arrowstyle="->",color=gray),fontsize=10)
            ax.set_title("A    GELU changes the direction of small edits",loc="left",pad=18)
            ax.set_ylabel("Activation after GELU")
        else:
            ax.plot(x,ndtr(x)+x*np.exp(-.5*x*x)/np.sqrt(2*np.pi),color=ink,lw=1.2,label="GELU derivative")
            for i,col,label in [(0,teal,"Temperature"),(1,rust,"Social reaction")]:
                ax.scatter(center[i::2],(da/dz)[i::2],color=col,alpha=.8,s=28,label=label,zorder=3)
            ax.set_xlim(-4,3.5)
            ax.set_title("B    Measured response to the two edits",loc="left",pad=18)
            ax.set_ylabel("Change in activation / change in input")
            ax.legend(frameon=False,loc="upper left",fontsize=9)
        ax.set_xlabel("Input to neuron 9046 before GELU",labelpad=8)
    fig.text(.06,.052,"The gradient is negative left of the dashed line. Each dot on the right represents one sentence. Dots overlap when values are similar.",color=gray)
    fig.savefig(Path(__file__).with_name("figures")/"n9046-gelu.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    analyze()
