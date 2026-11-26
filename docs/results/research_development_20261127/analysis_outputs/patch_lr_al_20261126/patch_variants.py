from lab import *
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from PIL import Image
sys.path.insert(0,str(BASE))
from patch_sets import extract,load_model

def normalize(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

def descriptors(ds,model,ids):
    cache=HERE/f"patch_descriptors_{ds}.npz"
    if cache.exists():return dict(np.load(cache))
    geom={v["id"]:v for v in read(BASE/"runs/features"/ds/"geometry.json")}
    chunks=sorted((PREV/("tokens_"+ds)).glob("*.npz"),key=lambda p:int(p.stem))
    old=np.concatenate([np.load(p)["sets"] for p in chunks])
    raw=[];soft=[]
    max_error=0.
    for i,key in enumerate(ids):
        with Image.open(PREV/("render_"+ds)/(key+".png")) as im:
            pix=torch.from_numpy(np.array(im)).permute(2,0,1).contiguous()
        tensor=(pix.float()/255-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        g=geom[key]
        with torch.inference_mode():
            tokens=model(pixel_values=tensor[None].cuda()).last_hidden_state[0,1:]
            _,res,chosen=extract(tokens,g)
            a=F.normalize(tokens[chosen],dim=1).cpu().numpy()
        max_error=max(max_error,float(np.max(abs(res-old[i]))))
        # If r=unit(a-b) for unit a,b, then b=a-2<a,r>r. This preserves the
        # original ring directions and varies only the strength of subtraction.
        length=2*(a*res).sum(1,keepdims=True)
        softened=normalize(.5*a+.5*length*res)
        raw.append(a);soft.append(softened)
    assert max_error<1e-4
    np.savez(cache,raw=raw,soft=soft,full=old,max_error=max_error)
    return dict(np.load(cache))

def sliced(vec,directions):
    return np.sort(vec@directions,axis=1).reshape(len(vec),-1)

def ff(d,ids,r0):
    pos={k:i for i,k in enumerate(ids)}
    init=[pos[k] for k in r0]
    near=d[:,init].min(1)
    near[init]=-np.inf
    out=[]
    for _ in range(10):
        i=np.flatnonzero(near>=near.max()-1e-12)[0]
        out.append(ids[i])
        near=np.minimum(near,d[:,i]); near[i]=-np.inf
    return out

def main():
    torch.set_num_threads(2)
    model=load_model()
    directions=np.linalg.qr(np.random.default_rng(26).normal(size=(384,64)))[0].astype(np.float32)
    for ds in DS:
        target=HERE/f"variants_{ds}.json"
        if target.exists():continue
        fd=BASE/"runs/features"/ds
        ids=read(fd/"ids.json");z=np.load(fd/"features.npy")
        v=descriptors(ds,model,ids)
        global_dist=cdist(z,z)
        upper=np.triu_indices(len(ids),1)
        global_dist/=np.median(global_dist[upper])
        rec={str(s):{} for s in (1,2)}
        diag={}
        pairs=np.random.default_rng(73).integers(len(ids),size=(300,2))
        for key in ("raw","soft","full"):
            projected=sliced(v[key],directions)
            dist=cdist(projected,projected)
            dist/=np.median(dist[upper])
            name={"raw":"Raw_set","soft":"Soft_set","full":"Full_set"}[key]
            for s in (1,2):
                r0=selections(ds,s,"SHARED_R0",0)["cumulative_ids"]
                rec[str(s)][name]=ff(dist,ids,r0)
                if key=="soft":rec[str(s)]["CLS_metric_patch"]=ff(.5*(global_dist+dist),ids,r0)
            exact=[]
            for i,j in pairs:
                cost=cdist(v[key][i],v[key][j],"sqeuclidean")
                a,b=linear_sum_assignment(cost)
                exact.append(np.sqrt(cost[a,b].mean()))
            diag[name]=float(spearmanr(exact,dist[pairs[:,0],pairs[:,1]]).statistic)
        save(target,dict(sets=rec,projection="64 fixed orthogonal directions, sorted 8 projections per direction; Euclidean distance",
                         correction=[0,.5,1],scale="median over all distinct unordered Train pairs",
                         projected_vs_exact_assignment_rho=diag,residual_max_abs_replay=float(v["max_error"])))
        print(ds,"variants",diag,flush=True)
if __name__=="__main__":main()
