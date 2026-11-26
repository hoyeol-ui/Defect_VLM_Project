from common import *
import sys
import numpy as np
import torch
import torch.nn.functional as F
from functools import lru_cache
sys.path[:0]=[str(BASE),str(OUT.parent/"codex_followup_method_20261126")]
from feature_functions import render, load_model
from cpu_patch_probe import separated_top

@lru_cache(maxsize=16)
def rings(bounds):
    y0,y1,x0,x1=bounds
    y,x=np.mgrid[y0:y1,x0:x1]
    ids=(37*y+x).ravel()
    offset=np.maximum(abs(y.reshape(-1,1)-y.ravel()),abs(x.reshape(-1,1)-x.ravel()))
    out=[]
    eligible=np.ones(len(ids),bool)
    for radius in (2,4):
        mask=offset==radius
        counts=mask.sum(1)
        eligible&=counts>=8
        batches=[]
        for n in np.unique(counts[counts>=8]):
            indexes=np.flatnonzero(counts==n)
            neighbors=np.where(mask[indexes])[1].reshape(-1,n)
            batches.append((torch.as_tensor(indexes,device="cuda"),torch.as_tensor(neighbors,device="cuda")))
        out.append(batches)
    return ids,eligible,out

def extract(tokens,g):
    bounds=((g["top"]+13)//14,(g["top"]+g["resized_height"])//14,
            (g["left"]+13)//14,(g["left"]+g["resized_width"])//14)
    ids,eligible,ranges=rings(bounds)
    grid=F.normalize(tokens[ids],dim=1)
    centers=[]
    for batches in ranges:
        center=torch.zeros_like(grid)
        for index,neighbors in batches:
            # The coordinate median averages the two central values for even support.
            values=grid[neighbors].transpose(1,2).contiguous().sort(dim=-1).values
            n=values.shape[-1]
            center[index]=(values[:,:,(n-1)//2]+values[:,:,n//2])*.5
        centers.append(F.normalize(center,dim=1))
    dis=torch.stack([1-(grid*c).sum(1) for c in centers])[:,eligible].double().cpu().numpy()
    median=np.median(dis,axis=1,keepdims=True)
    mad=np.median(abs(dis-median),axis=1,keepdims=True)
    score=((dis-median)/np.maximum(1.4826*mad,1e-6)).min(0)
    indexes=ids[eligible]
    chosen=separated_top(indexes,np.lexsort((indexes,-score)))
    at=np.searchsorted(ids,chosen)
    raw=grid[at]
    residual=raw-F.normalize(centers[0][at]+centers[1][at],dim=1)
    residual=torch.where(residual.norm(dim=1,keepdim=True)>0,F.normalize(residual,dim=1),raw)
    return F.normalize(grid.mean(0),dim=0).cpu().numpy(),residual.cpu().numpy(),chosen

def set_distance(patches,ref):
    # float64 on CPU, batched over references to keep peak memory bounded.
    similarity=(patches.reshape(-1,384) @ patches[ref].reshape(-1,384).T)
    sim=similarity.reshape(len(patches),8,len(ref),8)
    return 1-.5*(sim.max(3).mean(1)+sim.max(1).mean(2))

def run_select(ds,ids,means,sets):
    # Compute each pair once; all archived R0s can share this symmetric matrix.
    n=len(ids)
    distance=np.empty((n,n))
    for start in range(0,n,12):
        block=np.arange(start,min(n,start+12))
        distance[:,block]=set_distance(sets,block)
    assert np.max(abs(distance-distance.T))<2e-6
    pos={x:i for i,x in enumerate(ids)}
    out={}
    for seed in range(1,6):
        r0=[pos[x] for x in selections(ds,seed,"SHARED_R0",0)["cumulative_ids"]]
        out[str(seed)]={}
        for name,d in (("SimplePatch",1-means@means.T),("PatchFF",distance)):
            curr=d[:,r0].min(1)
            curr[r0]=-np.inf
            batch=[]
            for _ in range(10):
                i=np.flatnonzero(curr>=curr.max()-1e-12)[0]
                batch.append(ids[i])
                curr=np.minimum(curr,d[:,i])
                curr[i]=-np.inf
            out[str(seed)][name]=batch
    return out

def main():
    torch.set_num_threads(2)
    model=load_model()
    historic=read(OUT.parent/"codex_followup_method_20261126/patch_probe_sealed_rankings.json")
    known={r["id"]:r["candidate_top8"] for r in historic["rows"]}
    for ds in DS:
        if (OUT/f"patch_{ds}.json").exists(): continue
        path=BASE/"runs/features"/ds
        ids=read(path/"ids.json")
        geometry={r["id"]:r for r in read(path/"geometry.json")}
        z=np.load(path/"features.npy")
        mapping={r["id"]:r for r in read(BASE/"data"/ds/"index.json")["train"]}
        shards=OUT/("tokens_"+ds)
        shards.mkdir(exist_ok=True)
        means=[]; sets=[]; maxerr=0.; parity=[]
        for start in range(0,len(ids),32):
            shard=shards/f"{start}.npz"
            if not shard.exists():
                a=[]; b=[]; err=[]; checks=[]
                for i in range(start,min(start+32,len(ids))):
                    key=ids[i]
                    from PIL import Image
                    import time
                    image=OUT/("render_"+ds)/(key+".png")
                    for attempt in range(120):
                        if image.exists(): break
                        time.sleep(1)
                    g=geometry[key]
                    with Image.open(image) as im:
                        pix=torch.from_numpy(np.array(im)).permute(2,0,1).contiguous()
                    tensor=(pix.float()/255-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
                    assert hashlib.sha256(tensor.numpy().tobytes()).hexdigest()==g["tensor_sha"]
                    assert g["tensor_sha"]==geometry[key]["tensor_sha"]
                    with torch.inference_mode():
                        tokens=model(pixel_values=tensor[None].cuda()).last_hidden_state[0]
                        mean,res,chosen=extract(tokens[1:],g)
                        err.append(float(np.max(abs(z[i]-F.normalize(tokens[0],dim=0).cpu().numpy()))))
                    a.append(mean); b.append(res)
                    if key in known: checks.append((key,chosen==known[key]))
                np.savez(shard,means=a,sets=b,error=err,checks=json.dumps(checks))
            with np.load(shard) as data:
                means.extend(data["means"]); sets.extend(data["sets"])
                maxerr=max(maxerr,float(data["error"].max()))
                parity.extend(json.loads(str(data["checks"])))
            if start%320==0: print(ds,start,maxerr,flush=True)
        assert maxerr<2e-4 and len(parity)==30
        result=run_select(ds,ids,np.asarray(means,dtype=float),np.asarray(sets,dtype=float))
        save(OUT/f"patch_{ds}.json",dict(sets=result,parity=parity,max_cls_abs_diff=maxerr))

if __name__=="__main__": main()
