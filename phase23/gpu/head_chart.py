"""Plot the complete head scan and save a checksum record."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .heads import OUT,digest


def main():
    with (OUT/"heads.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (Path(__file__).parents[1]/"head-scan.csv").open("w",newline="") as f:
        with (OUT/"sources.csv").open() as src:
            role={(int(r["block"]),int(r["head"]),r["role"]):r for r in csv.DictReader(src) if r["status"]=="all"}
        effects=np.load(OUT/"effects.npz")
        writer=csv.writer(f)
        writer.writerow(["block","head","QP_all","QP_wrong","QP_right","PN","QN","QP_gold","negative_sets",
                         "negative_originals","routing","content","scale","rounding","mean_abs",
                         "proposal_mass_P","proposal_mass_Q","feedback_mass_P","feedback_mass_Q"])
        for b in (18,19,20):
            for h in range(32):
                subset={r["status"]:r for r in rows if int(r["block"])==b and int(r["head"])==h}
                r=subset["all"]
                writer.writerow([b,h,r["QP"],subset["wrong"]["QP"],subset["right"]["QP"],r["PN"],r["QN"],
                                 r["QP_gold"],int((effects["QP"][:,b-18,h]<0).sum()),r["negative_originals"],
                                 *[r[k] for k in ("routing","content","scale","rounding","mean_abs")],
                                 *[role[b,h,s][k] for s in ("p","feedback") for k in ("P_mass","Q_mass")]])
    arrays=[]
    for status in ("all","wrong","right"):
        m=np.full((3,32),np.nan)
        for r in rows:
            if r["status"]==status:
                m[int(r["block"])-18,int(r["head"])]=float(r["QP"])
        assert np.isfinite(m).all()
        arrays.append(m)
    fig,axes=plt.subplots(3,1,figsize=(13,6.6))
    bound=np.max(np.abs(arrays))
    for ax,m,title in zip(axes,arrays,("All proposals  ·  128 sets","Wrong proposal  ·  96 sets","Correct proposal  ·  32 sets")):
        im=ax.imshow(m,aspect="auto",cmap="RdBu_r",vmin=-bound,vmax=bound)
        ax.set_xticks(range(32))
        ax.set_yticks(range(3),["B18","B19","B20"])
        ax.set_xticks(np.arange(-.5,32,1),minor=True)
        ax.set_yticks(np.arange(-.5,3,1),minor=True)
        ax.grid(which="minor",color="white",linewidth=.8)
        ax.tick_params(which="both",length=0,labelsize=9)
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        for i,h in enumerate(np.argmax(abs(m),axis=1)):
            ax.text(h,i,str(h),ha="center",va="center",fontsize=9,fontweight="bold",
                    color="white" if abs(m[i,h])>bound*.55 else "#202c39")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(hspace=.8,top=.83,bottom=.11,left=.06,right=.91)
    fig.text(.06,.94,"How each head changes the proposal’s lead",fontsize=17,fontweight="bold")
    fig.text(.06,.895,"Challenge minus endorsement   /   Blue lowers the proposal’s lead. Red raises it. Numbers mark the largest absolute mean in each row.",fontsize=10)
    fig.colorbar(im,cax=fig.add_axes([.93,.11,.012,.72])).ax.tick_params(labelsize=8)
    fig.text(.06,.028,"Head indices 0–31   •   Mean projected logit contribution versus the other three colors   •   Eight pilot originals",fontsize=10)
    fig.savefig(Path(__file__).parents[1]/"head-scan.png",dpi=160)
    paths=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(OUT).as_posix()}\n" for p in paths))


if __name__=="__main__":
    main()
