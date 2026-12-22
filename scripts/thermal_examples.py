"""Generate Sobel-composition examples using native InfraredSolarModules data."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
def components(path):
    G=np.asarray(Image.open(path).convert("L"),np.float32)/255.0
    Gn=(G-G.min())/(G.max()-G.min()+1e-6)
    gx=cv2.Sobel(Gn,cv2.CV_32F,1,0,ksize=3,borderType=cv2.BORDER_REFLECT)
    gy=cv2.Sobel(Gn,cv2.CV_32F,0,1,ksize=3,borderType=cv2.BORDER_REFLECT)
    S=np.hypot(gx,gy); S/=S.max()+1e-6
    return G,Gn,S
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path,help="Extracted dataset parent containing module_metadata.json")
    p.add_argument("--out",type=Path,default=Path("outputs/sobel_examples.png"))
    a=p.parse_args()
    matches=list(a.dataset.rglob("module_metadata.json")); assert len(matches)==1,"Point to a single dataset release"
    m=matches[0]; data=json.loads(m.read_text())
    fig,axes=plt.subplots(2,4,figsize=(7,5.7))
    for i,(label,sid) in enumerate([("Cracking","7071"),("Diode-Multi","889")]):
        rec=data[sid]; assert rec["anomaly_class"]==label
        f=m.parent/rec["image_filepath"]
        if not f.is_file():
            files=list(a.dataset.rglob(Path(rec["image_filepath"]).name)); assert len(files)==1
            f=files[0]
        G,Gn,S=components(f)
        for j,(im,cmap,title) in enumerate(zip([G,Gn,S,np.stack([Gn,S,Gn],-1)],["gray","gray","inferno",None],["Raw","Normalized","Sobel","Composite"])):
            ax=axes[i,j]; ax.imshow(im,cmap=cmap,vmin=0,vmax=1,interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i==1: ax.set_xlabel(title)
            if j==0: ax.set_ylabel(label)
    fig.tight_layout();a.out.parent.mkdir(parents=True,exist_ok=True); fig.savefig(a.out,dpi=300); print(a.out)
if __name__=="__main__": main()
