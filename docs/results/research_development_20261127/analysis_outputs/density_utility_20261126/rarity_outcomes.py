from common import *
from ref_features import tensor_and_geometry, FrozenDino, read_weights, unit, torch
from retrospective import measure,predictions
import numpy as np

def main():
    torch.set_num_threads(3)
    model=FrozenDino(read_weights(BASE/"assets/dinov2-small/model.safetensors"))
    spec=read(BASE/"config/FEATURE_SPEC.json")
    report={}
    for ds in DS:
        _,ev=subsets(ds)
        z=np.load(BASE/"runs/features"/ds/"features.npy").astype(float)
        cache=OUT/f"eval_{ds}.npy"
        if not cache.exists():
            vectors=[]
            for r in ev:
                x,_=tensor_and_geometry(BASE/r["image"],r,spec)
                vectors.append(unit(model(x)[0]))
            np.save(cache,vectors)
        dist=1-np.load(cache)@z.T
        rarity=np.partition(dist,9,axis=1)[:,:10].mean(1)
        group=np.searchsorted(np.quantile(rarity,[.2,.4,.6,.8]),rarity,side="right")
        pairs={}
        for s in range(1,6):
            methods={}
            for m in ("SHARED_R0",*METHODS):
                records,_=measure(ev,predictions(ds,m,s))
                methods[m]=[dict(gt=int(sum(group[i]==q for i,c,size,hit in records)),
                                 miss=int(sum(group[i]==q and not hit for i,c,size,hit in records)))
                            for q in range(5)]
            pairs[s]=methods
        report[ds]=dict(geometry="Evaluation image to ten nearest Train images; quintiles formed among evaluation images",
                       images=[dict(id=r["id"],rarity=float(x),quintile=int(g+1)) for r,x,g in zip(ev,rarity,group,strict=True)],
                       by_seed=pairs)
    save(OUT/"rarity_outcomes.json",report)
if __name__=="__main__": main()
