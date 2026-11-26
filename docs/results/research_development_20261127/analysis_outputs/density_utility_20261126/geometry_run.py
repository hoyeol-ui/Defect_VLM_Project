from common import *
import numpy as np

def facility(dist, r0, candidates, weights, count):
    d = dist[np.ix_(candidates,candidates)]
    current = dist[np.ix_(candidates,r0)].min(axis=1)
    available = np.ones(len(candidates),bool)
    chosen = []
    for step in range(count):
        gains = np.maximum(current[:,None]-d,0).T @ weights
        gains[~available] = -np.inf
        best = np.flatnonzero(gains>=np.max(gains)-1e-12)[0]
        available[best] = False
        chosen.append(int(candidates[best]))
        current = np.minimum(current,d[:,best])
    return chosen

def main():
    import sys
    sys.path.insert(0,str(BASE))
    from selection_functions import random_query, farthest
    summaries = {}
    all_sets = {}
    for code,ds in enumerate(DS,1):
        path=BASE/"runs/features"/ds
        complete=read(path/"COMPLETE.json")
        assert sha(path/"ids.json")==complete["ids_sha"] and sha(path/"features.npy")==complete["feature_sha"]
        ids=read(path/"ids.json")
        feat=np.load(path/"features.npy").astype(float)
        d=1-feat@feat.T
        np.fill_diagonal(d,0)
        pos={key:i for i,key in enumerate(ids)}
        temp=d.copy()
        np.fill_diagonal(temp,np.inf)
        rarity=np.partition(temp,9,axis=1)[:,:10].mean(1)
        groups=np.empty(len(ids),int)
        for g,idx in enumerate(np.array_split(np.argsort(rarity,kind="stable"),5)):
            groups[idx]=g
        for seed in range(1,6):
            key=f"{ds}_{seed}"
            initial=selections(ds,seed,"SHARED_R0",0)["cumulative_ids"]
            r0=[pos[x] for x in initial]
            u=np.setdiff1d(np.arange(len(ids)),r0)
            archive={m:selections(ds,seed,m,1)["selected_ids"] for m in METHODS}
            ranks=read(BASE/f"runs/acquisitions/{ds}_pair{seed}_R1/ranking.json")
            silence={r["id"]:int(r["detections"]==0) for r in ranks}
            assert set(silence)=={ids[i] for i in u}
            assert archive[ENT]==[r["id"] for r in ranks[:len(archive[ENT])]]
            neighbors=np.argsort(temp[np.ix_(u,u)],axis=1,kind="stable")[:,:10]
            p=np.array([silence[ids[i]] for i in u])[neighbors].mean(1)
            weights=.5+.5*p/p.mean() if p.mean()>0 else np.ones_like(p)
            # Both facility objectives use only the unlabeled pool to measure coverage.
            candidate_sets={name:[ids[i] for i in facility(d,r0,u,w,10)]
                           for name,w in (("Representative",np.ones_like(p)),("NeighborhoodSilence",weights))}
            for budget in (5,10):
                selections_small={m:v[:budget] for m,v in candidate_sets.items()}
                selections_small["Random"]=random_query([ids[i] for i in u],budget,code,2026102400+seed,1,1)
                selections_small[FF]=farthest(ids,feat,initial,budget)
                assert selections_small[FF]==archive[FF][:budget]
                selections_small[ENT]=archive[ENT][:budget]
                assert all(len(set(v))==budget and set(v).isdisjoint(initial) for v in selections_small.values())
                all_sets[f"{key}_{budget}"]=selections_small
            summaries[key]={}
            base_dist=d[:,r0].min(1)
            for m in METHODS:
                r5=[pos[x] for x in selections(ds,seed,m,5)["cumulative_ids"]]
                new=[pos[x] for x in archive[m]]
                gain=np.maximum(base_dist-d[:,new].min(1),0)
                summaries[key][m]=dict(r5_extreme=[float(np.isin(np.where(groups==g)[0],r5).mean()) for g in (0,4)],
                                       r1_mean_gain=float(gain.mean()),r1_mean_rarity=float(rarity[new].mean()))
            summaries[key]["silence_fraction"]=float(np.mean(list(silence.values())))
    save(OUT/"small_selection_ids.json",all_sets)
    save(OUT/"density.json",summaries)
if __name__=="__main__": main()
