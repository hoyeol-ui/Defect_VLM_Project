from lab import *
import numpy as np
import cv2

def detector_errors(run,index):
    from ultralytics import YOLO
    from retrospective import measure
    dest=Path(run["path"]).parent/"errors.json"
    if dest.exists():return read(dest)
    rows=index["dev"]
    model=YOLO(str(Path(run["path"])/"weights/last.pt"))
    pred={}
    for i in range(0,len(rows),4):
        items=rows[i:i+4]
        images=[cv2.imread(str(BASE/r["image"])) for r in items]
        results=model.predict(images,imgsz=640,device=0,rect=False,conf=.25,iou=.7,max_det=300,verbose=False)
        for r,out in zip(items,results,strict=True):
            pred[r["id"]]=out.boxes.data.cpu().tolist()
    matches,fp=measure(rows,pred)
    classes={}
    for c,name in enumerate(index["names"]):
        obs=[hit for i,cl,size,hit in matches if cl==c]
        count=sum(int(b[5])==c for boxes in pred.values() for b in boxes)
        classes[name]=dict(gt=len(obs),miss=len(obs)-sum(obs),fp=count-sum(obs))
    assert sum(v["fp"] for v in classes.values())==fp
    identities=[(rows[i]["id"],c) for i,c,size,hit in matches]
    import hashlib
    record=dict(images=len(rows),boxes=len(matches),fp=fp,miss=sum(not hit for i,c,size,hit in matches),classes=classes,
                ordered_gt_sha=hashlib.sha256(json.dumps(identities).encode()).hexdigest(),
                hit_indices=[j for j,(_,_,_,hit) in enumerate(matches) if hit])
    save(dest,record)
    return record

def track_b():
    for ds in DS:
        acquisition=read(HERE/"response"/ds/"second5.json")
        index=read(BASE/"data"/ds/"index.json")
        for m in ("LR_AL","U_Rep","Rep","Uncertainty"):
            ids=acquisition["first"]+acquisition["second"][m]
            # Identical training sets share exactly one physical run.
            root=HERE/"runs/B15"/ds/"seed1"
            equivalent=next((r for p in root.glob("*/result.json") if (r:=read(p))["method"]!=m
                             and set(r["selected"])==set(ids)),None)
            if equivalent is not None and not (root/m/"result.json").exists():
                directory=root/m
                directory.mkdir(parents=True,exist_ok=True)
                copy={**equivalent,"method":m,"selected":ids,"shared_physical_run":equivalent["method"]}
                save(directory/"result.json",copy)
                detector_errors(equivalent,index)
            else:
                run=fit("B15",ds,1,m,ids,15)
                detector_errors(run,index)

def directional_followup():
    gaps={}
    for ds in DS:
        runs=HERE/"runs/B15"/ds/"seed1"
        gaps[ds]=read(runs/"LR_AL/result.json")["final_ap"]-read(runs/"U_Rep/result.json")["final_ap"]
    ds=min(gaps,key=gaps.get)
    candidates=[ds] if gaps[ds]<=0 else []
    for other in DS:
        trial=read(HERE/"response"/other/"second5.json")["second"]
        if set(trial["LR_AL"])==set(trial["U_Rep"]) and other not in candidates:
            candidates.append(other)
    for dataset in candidates:fit_directional(dataset,gaps)

def fit_directional(ds,gaps):
    from lral import rank
    root=HERE/"response"/ds
    selection=read(root/"second5.json")
    schedule=read(root/"schedule.json")
    scores=read(root/"scores.json")
    ids=read(BASE/"runs/features"/ds/"ids.json")
    z=np.load(BASE/"runs/features"/ds/"features.npy").astype(float)
    pos={k:i for i,k in enumerate(ids)}
    pool=[pos[x["id"]] for x in scores]
    init=[pos[k] for k in schedule["r0"]+schedule["first"]]
    d=np.maximum(1-z@z.T,0)
    np.fill_diagonal(d,0)
    u=np.array([v["smoothed_uncertainty_rank"] for v in scores])
    # The sign is defined by flip stability relative to the no-new-label branch.
    # Smooth locally; an unstable image can be near consistent responding peers.
    signed=np.array([v["response"]*(v["flip_disagreement"][1]-v["flip_disagreement"][2]) for v in scores])
    block=d[np.ix_(pool,pool)]
    neighbors=block.copy()
    np.fill_diagonal(neighbors,np.inf)
    near10=np.argsort(neighbors,axis=1,kind="stable")[:,:10]
    local=rank(.5*signed+.5*signed[near10].mean(1))
    current=d[np.ix_(pool,init)].min(1)
    group=np.array([v["group"] for v in scores])
    seen={selection["groups"][k] for k in schedule["first"]}
    at=[]; trace=[]
    for j in range(5):
        gains=np.maximum(current[:,None]-block,0)
        allowed=np.ones(len(pool),bool)
        allowed[at]=False
        if j<2:
            # Two slots explicitly represent the most responsive quarter.
            target=local>=np.quantile(local,.75)
            values=gains[target].T@(.25+.75*u[target])
        elif j<4:values=gains.T@(.25+.75*u)
        else:
            values=gains.sum(0)
            outside=~np.isin(group,list(seen)+group[at].tolist())
            if (allowed&outside).any():allowed&=outside
        values[~allowed]=-np.inf
        i=int(np.argmax(values))
        at.append(i);trace.append(dict(group=int(group[i]),gain=float(values[i]),local_rank=float(local[i])))
        current=np.minimum(current,block[:,i])
    chosen=schedule["first"]+[ids[pool[i]] for i in at]
    target=root/"directional.json"
    if not target.exists():save(target,dict(gaps=gaps,selected=chosen,traces=trace,design="flip stability improvement vs control, 10NN, 2 targeted slots"))
    runs=HERE/"runs/B15"/ds/"seed1"
    equivalent=next((r for p in runs.glob("*/result.json") if (r:=read(p))["method"]!="LR_Directional"
                     and set(r["selected"])==set(chosen)),None)
    if equivalent is not None:
        target=runs/"LR_Directional/result.json"
        target.parent.mkdir(exist_ok=True)
        if not target.exists():save(target,{**equivalent,"method":"LR_Directional","selected":chosen,"shared_physical_run":equivalent["method"]})
        run=equivalent
    else:run=fit("B15",ds,1,"LR_Directional",chosen,15)
    detector_errors(run,read(BASE/"data"/ds/"index.json"))

def late(run):
    return float(np.mean([run["curve"][str(i)] for i in (20,25,30)]))

def complementarity(ds,index):
    by_seed={}
    for s in (1,2):
        root=HERE/"runs/A30"/ds/f"seed{s}"
        errors=[detector_errors(read(root/m/"result.json"),index) for m in (FF,"PatchFF","Hybrid")]
        assert len({e["ordered_gt_sha"] for e in errors})==1
        cls,patch,hybrid=[set(e["hit_indices"]) for e in errors]
        univ=set(range(errors[0]["boxes"]))
        by_seed[s]={key:dict(total=len(region),hybrid_hits=len(region&hybrid))
                    for key,region in (("CLS_only",cls-patch),("Patch_only",patch-cls),("both",cls&patch),
                                       ("neither",univ-(cls|patch)))}
        by_seed[s]["false_positives"]={m:v["fp"] for m,v in zip((FF,"PatchFF","Hybrid"),errors,strict=True)}
    target=HERE/f"complementarity_{ds}.json"
    if not target.exists():save(target,by_seed)

def extension():
    comparisons={"distance":("PatchFF","Full_set"),"half_vs_full":("Full_set","Soft_set"),
                 "half_vs_raw":("Raw_set","Soft_set"),"add_CLS":("Soft_set","Hybrid")}
    effects={key:{} for key in comparisons}
    def f1(row):
        tp=row["gt"]-row["miss"]
        return 2*tp/max(1,2*tp+row["fp"]+row["miss"])
    for ds in DS:
        index=read(BASE/"data"/ds/"index.json")
        runs={m:fit("A30",ds,1,m,ten(ds,1,m),30) for m in ("PatchFF","Full_set","Raw_set","Soft_set","Hybrid")}
        fit("A30",ds,2,"Hybrid",ten(ds,2,"Hybrid"),30)
        complementarity(ds,index)
        errors={m:detector_errors(v,index)["classes"] for m,v in runs.items()}
        for key,(before,after) in comparisons.items():
            delta={c:100*(f1(errors[after][c])-f1(e)) for c,e in errors[before].items()}
            effects[key][ds]=dict(shared=len(set(runs[before]["selected"])&set(runs[after]["selected"])),
                                  late_map_delta=late(runs[after])-late(runs[before]),
                                  class_f1_delta=delta,mean_swing=float(np.mean(np.abs(list(delta.values())))),
                                  macro_delta=float(np.mean(list(delta.values()))))
    # Prefer a cross-domain sign reversal, then the largest difference between
    # domain responses. No score depends on beating Random.
    def domain_contrast(key):
        x,y=[effects[key][d]["macro_delta"] for d in DS]
        return (x*y<0,abs(x-y))
    component=max(comparisons,key=domain_contrast)
    ds=max(DS,key=lambda d:effects[component][d]["mean_swing"])
    reference,m=comparisons[component]
    index=read(BASE/"data"/ds/"index.json")
    verification={}
    for name in (reference,m):
        trial=fit("A30",ds,2,name,ten(ds,2,name),30)
        verification[name]=dict(late=late(trial),final_ap=trial["final_ap"],classes=detector_errors(trial,index)["classes"])
    selected=HERE/"extension_choice.json"
    if not selected.exists():
        save(selected,dict(component=component,comparisons=comparisons,effects=effects,additional_seed=verification,
                           dataset=ds,method=m,reference=reference,epochs=150,
                           note="Paired mechanism check, regardless of sign. 640 FP32 SGD cos_lr nbs64 local batch8; archive batch32."))
    for name in (m,reference):
        run=fit("A150",ds,1,name,ten(ds,1,name),150)
        detector_errors(run,read(BASE/"data"/ds/"index.json"))

if __name__=="__main__":
    start("followup")
    track_b()
    directional_followup()
    extension()
