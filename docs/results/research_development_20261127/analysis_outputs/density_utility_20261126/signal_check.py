from common import *
from retrospective import measure,predictions
import numpy as np
from collections import defaultdict

def main():
    results={}
    for ds in DS:
        fd=BASE/"runs/features"/ds
        z=np.load(fd/"features.npy").astype(float)
        ids=read(fd/"ids.json")
        pos={v:i for i,v in enumerate(ids)}
        d=1-z@z.T
        np.fill_diagonal(d,np.inf)
        rarity=np.partition(d,9,axis=1)[:,:10].mean(1)
        quintile=np.searchsorted(np.quantile(rarity,[.2,.4,.6,.8]),rarity,side="right")
        ref,_=subsets(ds)
        ref_dist=1-np.load(OUT/f"ref_{ds}.npy")@z.T
        data={}
        for s in range(1,6):
            ranks=read(BASE/f"runs/acquisitions/{ds}_pair{s}_R1/ranking.json")
            u=np.array([pos[r["id"]] for r in ranks])
            order=np.argsort(u)
            u=u[order]
            silent=np.array([r["detections"]==0 for r in ranks])[order]
            knn=np.argsort(ref_dist[:,u],axis=1,kind="stable")[:,:10]
            prob=silent[knn].mean(1)
            rec,_=measure(ref,predictions(ds,"SHARED_R0",s))
            ref_boxes={str(count):[sum(not hit for i,c,sz,hit in rec if mask[i]),
                                   sum(bool(mask[i]) for i,c,sz,hit in rec)]
                       for count,mask in (("no_silent_neighbor",prob==0),("some_silent_neighbor",prob>0))}
            old={}
            for m in METHODS:
                r5=selections(ds,s,m,5)["cumulative_ids"]
                sel=np.isin(ids,r5)
                old[m]=[float(sel[quintile==q].mean()) for q in range(5)]
            strata=defaultdict(lambda:[[],[]])
            for i,c,sz,hit in rec:
                strata[c,sz][int(prob[i]>0)].append(int(not hit))
            both=[(a,b,min(len(a),len(b))) for a,b in strata.values() if a and b]
            difference=np.average([np.mean(b)-np.mean(a) for a,b,n in both],weights=[n for a,b,n in both])
            data[s]=dict(ref_error=ref_boxes,archive_quintiles=old,
                         matched_error_gap=float(difference),matched_mass=sum(n for a,b,n in both))
        results[ds]=data
    save(OUT/"signal_check_stratified.json",results)
if __name__=="__main__": main()
