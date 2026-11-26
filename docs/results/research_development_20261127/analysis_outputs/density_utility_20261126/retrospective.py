from common import *
from collections import defaultdict
from itertools import combinations
import numpy as np

def predictions(ds,m,s):
    r=int(m!="SHARED_R0")
    return read(OUT/f"predictions/{ds}_{m}_pair{s}_R{r}.json")["predictions"]

def measure(rows,pred):
    records=[]
    fp=0
    for i,r in enumerate(rows):
        label=BASE/r["label"]
        assert sha(label)==r["label_sha"]
        gt=np.array([list(map(float,line.split())) for line in label.read_text().splitlines() if line.strip()]).reshape(-1,5)
        wh=np.array([r["width"],r["height"]])
        lo=(gt[:,1:3]-gt[:,3:5]/2)*wh
        hi=(gt[:,1:3]+gt[:,3:5]/2)*wh
        area=np.prod(hi-lo,axis=1)
        matched=np.zeros(len(gt),bool)
        for x1,y1,x2,y2,conf,c in sorted(pred[r["id"]],key=lambda b:-b[4]):
            assert conf>=.25-1e-7
            inter=np.maximum(np.minimum(hi,[x2,y2])-np.maximum(lo,[x1,y1]),0).prod(1)
            iou=inter/np.maximum(area+(x2-x1)*(y2-y1)-inter,1e-12)
            possible=np.flatnonzero((gt[:,0]==c)&~matched&(iou>=.5))
            if len(possible):
                matched[possible[np.argmax(iou[possible])]]=True
            else: fp+=1
        for target,hit in zip(gt,matched,strict=True):
            size=target[3]*target[4]
            records.append((i,int(target[0]),int(np.searchsorted([.10,.30],size,side="right")),bool(hit)))
    return records,fp

def main():
    scores={}; outcomes={}; density_ref={}
    density=read(OUT/"density.json")
    for ds in DS:
        featdir=BASE/"runs/features"/ds
        ids=read(featdir/"ids.json")
        pos={x:i for i,x in enumerate(ids)}
        z=np.load(featdir/"features.npy").astype(float)
        distances=1-np.load(OUT/f"ref_{ds}.npy")@z.T
        groups=np.array_split(np.argsort(np.partition(distances,9,axis=1)[:,:10].mean(1)),5)
        ref,_=subsets(ds)
        for s in range(1,6):
            key=f"{ds}_{s}"
            r0=[pos[x] for x in selections(ds,s,"SHARED_R0",0)["cumulative_ids"]]
            nearest=distances[:,r0].min(1)
            rec,_=measure(ref,predictions(ds,"SHARED_R0",s))
            strata=defaultdict(lambda:[[],[]])
            for i,c,size,hit in rec: strata[c,size][int(hit)].append(i)
            matched=[(miss,hit,min(len(miss),len(hit))) for miss,hit in strata.values() if miss and hit]
            misses=[i for i,c,size,hit in rec if not hit]
            density_ref[key]=[[sum(not hit for i,c,size,hit in rec if i in g),sum(i in g for i,c,size,hit in rec)] for g in groups]
            scores[key]={}
            for m in METHODS:
                new=[pos[x] for x in selections(ds,s,m,1)["selected_ids"]]
                gain=np.maximum(nearest-distances[:,new].min(1),0)
                contrast=np.average([gain[a].mean()-gain[b].mean() for a,b,n in matched],weights=[n for a,b,n in matched])
                scores[key][m]=dict(pool=density[key][m]["r1_mean_gain"], error=float(gain[misses].mean()),
                                    matched_error=float(contrast),n_miss=len(misses),matched_mass=sum(n for a,b,n in matched))
    dest=OUT/"r1_scores_sealed.json"
    if dest.exists(): assert read(dest)==scores
    else: save(dest,scores)
    concord={}
    for ds in DS:
        _,ev=subsets(ds)
        for s in range(1,6):
            key=f"{ds}_{s}"
            outcomes[key]={}
            for m in ("SHARED_R0",*METHODS):
                rec,fp=measure(ev,predictions(ds,m,s))
                outcomes[key][m]=dict(images=len(ev),gt=len(rec),miss=sum(not e[-1] for e in rec),fp=fp)
            concord[key]={}
            for signal in ("pool","error","matched_error"):
                pairs=[]
                for a,b in combinations(METHODS,2):
                    delta=(scores[key][a][signal]-scores[key][b][signal])*(outcomes[key][b]["miss"]-outcomes[key][a]["miss"])
                    pairs.append(.5+.5*np.sign(delta))
                concord[key][signal]=float(np.mean(pairs))
    save(OUT/"r1_analysis.json",dict(score_sha256=sha(dest),outcomes=outcomes,concordance=concord,ref_rarity_miss_total=density_ref))
    for ds in DS:
        print(ds,{k:np.mean([concord[f"{ds}_{s}"][k] for s in range(1,6)]) for k in ("pool","error","matched_error")})
if __name__=="__main__": main()
