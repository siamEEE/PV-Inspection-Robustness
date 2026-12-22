"""Recompute final metrics and plots from archived held-out predictions (CPU only)."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 42, 123)
CLASSES = ("cell_crack", "soiling_shading", "bypass_diode", "offline_fault")
REPS = ("R0_raw3", "R1_norm3", "R2_norm_sobel_norm", "R3_sobel3", "R4_norm_norm_sobel")
METHODS = ("source_only", "coral", "dann", "target_trained_reference")
DIRS = ("mono->poly", "poly->mono")
def read_zip(z, name):
    return pd.read_csv(io.BytesIO(z.read(name)))
def macro(y, p, binary=True):
    return f1_score(y, p, average="macro", labels=[0,1] if binary else list(range(4)), zero_division=0)
def ece(y,p):
    ids = np.minimum((10*np.asarray(p)).astype(int),9)
    return sum(np.mean(ids==j)*abs(np.mean(p[ids==j])-np.mean(y[ids==j])) for j in range(10) if np.any(ids==j))
def binary_metrics(d):
    y=d.y_true.to_numpy(); p=d.y_prob.to_numpy()
    return {"macro_f1":macro(y,p>=.5),"roc_auc":roc_auc_score(y,p),"binary_ece":ece(y,p),
            "positive_prediction_rate":float(np.mean(p>=.5))}
def cv_analysis():
    rows=[]; oof={}
    with ZipFile(ROOT/"results/el_cv/predictions.zip") as z:
        for protocol in ("ordinary","grouped"):
            for seed in SEEDS:
                parts=[read_zip(z,f"predictions/EL_CV_{protocol.upper()}_F{f}_S{seed}__test.csv") for f in range(5)]
                d=pd.concat(parts).sort_values("sample_index").reset_index(drop=True)
                assert len(d)==2624 and d.sample_index.is_unique
                oof[protocol,seed]=d
                rows.append(dict(protocol=protocol,seed=seed,**binary_metrics(d)))
    return pd.DataFrame(rows),oof
def domain_analysis():
    rows=[]
    with ZipFile(ROOT/"results/el_domain/predictions.zip") as z:
        for direction in DIRS:
            s,t=direction.split("->")
            for seed in SEEDS:
                base=None
                for m in METHODS:
                    prefix= (f"SOURCE_{s}" if m=="source_only" else f"SOURCE_{t}" if m=="target_trained_reference" else f"{m.upper()}_{s}2{t}")
                    d=read_zip(z,f"predictions/EL_CORRECTED_{prefix}_S{seed}__eval_{t}.csv").sort_values("sample_index")
                    if base is None: base=d
                    else:
                        assert np.array_equal(d.sample_index,base.sample_index) and np.array_equal(d.y_true,base.y_true)
                    rows.append(dict(direction=direction,method=m,seed=seed,**binary_metrics(d)))
    return pd.DataFrame(rows)
def ir_analysis():
    rows=[]; matrices=[]
    with ZipFile(ROOT/"results/ir/predictions.zip") as z:
        base=None
        for rep in REPS:
            for seed in SEEDS:
                d=read_zip(z,f"predictions/IRCLS_{rep}_S{seed}.csv").sort_values("sample_index")
                assert len(d)==1500 and d.sample_index.is_unique
                if base is None: base=d
                else: assert np.array_equal(d.sample_index,base.sample_index) and np.array_equal(d.y_true,base.y_true)
                y=d.y_true.to_numpy(); p=d[[f"prob_{c}" for c in CLASSES]].to_numpy().argmax(1)
                rows.append(dict(representation=rep,seed=seed,macro_f1=macro(y,p,False)))
                if rep==REPS[0]: matrices.append(confusion_matrix(y,p,labels=range(4),normalize="true"))
    return pd.DataFrame(rows), np.mean(matrices,axis=0)
def cv_bootstrap(oof, n=2000):
    # Group resampling: same sampled groups across ordinary/grouped and all seeds.
    with ZipFile(ROOT/"results/el_cv/training_records.zip") as z:
        manifest=read_zip(z,"manifests/elpv_cv_manifest_v1.csv")
    groups=manifest.candidate_group.to_numpy()
    u=np.unique(groups); rng=np.random.default_rng(2026)
    positions={g:np.flatnonzero(groups==g) for g in u}
    y=oof["ordinary",SEEDS[0]].y_true.to_numpy()
    preds={k:d.y_prob.to_numpy()>=.5 for k,d in oof.items()}
    for d in oof.values(): assert np.array_equal(d.sample_index,np.arange(len(groups))) and np.array_equal(d.y_true,y)
    def fast_f1(y,p):
        tn,fp,fn,tp=np.bincount(2*y+p.astype(int),minlength=4)
        return .5*(2*tn/max(2*tn+fn+fp,1)+2*tp/max(2*tp+fn+fp,1))
    deltas=[]
    for _ in range(n):
        pos=np.concatenate([positions[g] for g in rng.choice(u,len(u),replace=True)])
        deltas.append(np.mean([fast_f1(y[pos],preds["ordinary",s][pos])-fast_f1(y[pos],preds["grouped",s][pos]) for s in SEEDS]))
    observed=np.mean([fast_f1(y,preds["ordinary",s])-fast_f1(y,preds["grouped",s]) for s in SEEDS])
    return pd.DataFrame([dict(comparison="ordinary minus grouped",groups=len(u),n_boot=n,observed_delta=observed,bootstrap_mean=np.mean(deltas),ci_low=np.quantile(deltas,.025),ci_high=np.quantile(deltas,.975))])
def verify(df, reference, keys, ref_score="macro_f1"):
    merged=df.merge(reference[keys+[ref_score]],on=keys,suffixes=("_computed","_saved"),validate="one_to_one")
    assert len(merged)==len(df)==len(reference)
    # IR archives probabilities were rounded during persistence. Argmax should remain unchanged.
    a=merged["macro_f1_computed"] if ref_score=="macro_f1" else merged["macro_f1"]
    b=merged["macro_f1_saved"] if ref_score=="macro_f1" else merged[ref_score]
    np.testing.assert_allclose(a,b,atol=1e-6,rtol=0)
def chart(out,name,labels,values,colors):
    fig,ax=plt.subplots(figsize=(6.2,4.3))
    bars=ax.bar(labels,values,color=colors,width=.64)
    ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=10)
    ax.set_ylim(0,1.08);ax.set_ylabel("Macro-F1");ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True);fig.tight_layout()
    fig.savefig(out/name,dpi=240,facecolor="white");plt.close(fig)
def plot(out,cv,domain,ir,cm):
    chart(out,"el_protocol.png",["Ordinary CV","Grouped sensitivity"],cv.groupby("protocol").macro_f1.mean().reindex(["ordinary","grouped"]),["#28799b","#d18c4a"])
    fig,ax=plt.subplots(figsize=(7.2,4.5));x=np.arange(2); width=.19
    for i,(m,label,c) in enumerate(zip(METHODS,["Source only","CORAL","DANN","Target trained"],["#267b9b","#dd9c51","#3b9a78","#535b91"])):
        v=domain[domain.method==m].groupby("direction").macro_f1.mean().reindex(DIRS)
        bars=ax.bar(x+(i-1.5)*width,v,width,label=label,color=c);ax.bar_label(bars,fmt="%.3f",fontsize=8,padding=3)
    ax.set_xticks(x,["Mono → Poly","Poly → Mono"]);ax.set_ylim(0,1.08);ax.set_ylabel("Macro-F1")
    ax.legend(ncol=2,loc="upper center",frameon=False);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True);ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(out/"el_transfer.png",dpi=240);plt.close(fig)
    chart(out,"ir_ablation.png",["Raw","Normalized","Sobel\n(ch. 2)","Sobel only","Sobel\n(ch. 3)"],ir.groupby("representation").macro_f1.mean().reindex(REPS),["#267b9b"]*5)
    order=[0,2,1,3]; cm=cm[np.ix_(order,order)]*100
    labels=["Cell/crack","Bypass diode","Soiling/shading","Offline fault"]
    fig,ax=plt.subplots(figsize=(5,4.5));ax.imshow(cm,cmap="Blues",vmin=0,vmax=100)
    for i in range(4):
        for j in range(4):ax.text(j,i,f"{cm[i,j]:.1f}",ha="center",va="center",color="white" if cm[i,j]>55 else "#143d66")
    ax.set_xticks(range(4),labels,rotation=25,ha="right");ax.set_yticks(range(4),labels)
    ax.set_xlabel("Predicted label");ax.set_ylabel("True label")
    fig.tight_layout();fig.savefig(out/"ir_confusion.png",dpi=240);plt.close(fig)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--out",type=Path,default=ROOT/"outputs/analysis");args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv,oof=cv_analysis(); domain=domain_analysis(); ir,cm=ir_analysis()
    verify(cv,pd.read_csv(ROOT/"results/el_cv/table_EL_protocol_sensitivity_per_seed.csv"),["protocol","seed"])
    verify(domain,pd.read_csv(ROOT/"results/el_domain/table_EL_adaptation_corrected_per_seed.csv"),["direction","method","seed"])
    verify(ir,pd.read_csv(ROOT/"results/ir/all_runs.csv"),["representation","seed"],"test_macro_f1")
    for name,d,keys in [("el_cv",cv,["protocol"]),("el_domain",domain,["direction","method"]),("ir",ir,["representation"])]:
        d.to_csv(args.out/f"{name}_per_seed.csv",index=False)
        print(d.groupby(keys).macro_f1.agg(["mean","std"]).round(4).to_string())
    boot=cv_bootstrap(oof); boot.to_csv(args.out/"cv_group_bootstrap.csv",index=False); print(boot.to_string(index=False))
    plot(args.out,cv,domain,ir,cm)
    print("PASS: reproduced all 45 per-seed/condition macro-F1 scores (6 CV + 24 domain + 15 IR).")
if __name__=="__main__":main()
