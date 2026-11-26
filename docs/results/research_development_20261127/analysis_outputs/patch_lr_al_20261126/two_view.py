from lab import *
import numpy as np
from scipy.spatial.distance import cdist

def select(ds,seed):
    # Same DINO view definitions and random projection as the component experiment.
    from patch_variants import sliced
    dest=HERE/f"two_view_{ds}_{seed}.json"
    if dest.exists():return read(dest)
    f=BASE/"runs/features"/ds
    ids=read(f/"ids.json");pos={k:i for i,k in enumerate(ids)}
    z=np.load(f/"features.npy")
    with np.load(HERE/f"patch_descriptors_{ds}.npz") as cache:patch=cache["raw"]
    directions=np.linalg.qr(np.random.default_rng(26).normal(size=(384,64)))[0].astype(np.float32)
    feat=sliced(patch,directions)
    first=read(PREV/"small_selection_ids.json")[f"{ds}_{seed}_5"]["Representative"]
    r0=selections(ds,seed,"SHARED_R0",0)["cumulative_ids"]
    labeled=[pos[k] for k in r0+first]
    u=np.setdiff1d(np.arange(len(ids)),labeled)
    ref={};dist={};scales={}
    for name,v in (("cls",z),("patch",feat)):
        nearest=cdist(v[u],v[labeled]).min(1)
        scale=float(np.median(nearest))
        assert scale>0
        scales[name]=scale;ref[name]=nearest/scale;dist[name]=cdist(v[u],v[u])/scale
    choices={};steps={}
    for m in ("ViewMean","ViewMax"):
        a,b=ref["cls"].copy(),ref["patch"].copy()
        chosen=[];trace=[]
        for _ in range(5):
            A=np.minimum(a[:,None],dist["cls"]);B=np.minimum(b[:,None],dist["patch"])
            before=(a+b)/2 if m=="ViewMean" else np.maximum(a,b)
            after=(A+B)/2 if m=="ViewMean" else np.maximum(A,B)
            gain=(before[:,None]-after).sum(0)
            gain[chosen]=-np.inf
            i=int(np.flatnonzero(gain>=gain.max()-1e-12)[0])
            trace.append(dict(global_gap_drop=float(np.mean(a-A[:,i])),patch_gap_drop=float(np.mean(b-B[:,i])),
                              worst_gap_drop=float(np.mean(np.maximum(a,b)-np.maximum(A[:,i],B[:,i]))),
                              selected_id=ids[u[i]]))
            chosen.append(i);a,b=A[:,i],B[:,i]
        choices[m]=[ids[u[i]] for i in chosen];steps[m]=trace
    assert all(len(set(v))==5 and not set(v)&set(r0+first) for v in choices.values())
    record=dict(dataset=ds,seed=seed,first=first,second=choices,scales=scales,trace=steps)
    save(dest,record)
    return record

def train():
    from advance import detector_errors
    start("two_view")
    body=[];summary={}
    for ds in DS:
        rec=select(ds,1)
        index=read(BASE/"data"/ds/"index.json")
        result={}
        for m,q in rec["second"].items():
            ids=rec["first"]+q
            # Check existing matched-budget trials before using more GPU time.
            candidates=list((HERE/"runs/B15"/ds/"seed1").glob("*/result.json"))+list((HERE/"runs/C15"/ds/"seed1").glob("*/result.json"))
            same=next((r for f in candidates if set((r:=read(f))["selected"])==set(ids)),None)
            run=same if same is not None else fit("C15",ds,1,m,ids,15)
            err=detector_errors(run,index)
            result[m]=dict(method=m,trained_as=run["method"],path=run["path"],selected=ids,final_ap=run["final_ap"],
                           errors=err,curve=run["curve"])
            body.append(f'<tr><td>{ds}</td><td>{m}</td><td>{run["final_ap"]:.2f}</td><td>{err["miss"]}</td><td>{err["fp"]}</td></tr>')
        summary[ds]=result
    target=HERE/"two_view_results.json"
    if not target.exists():save(target,summary)
    page=HERE/"결과보고서.html"
    if page.exists():
        doc=page.read_text(encoding="utf-8")
        if 'id="two-view"' not in doc:
            section='<section id="two-view"><h2>두 특징 공간의 부족분을 이용한 두 번째 5장 선택</h2><p>같은 첫 5장에서 남은 후보마다 CLS 공간과 원패치 집합 공간의 최근접 라벨 거리를 계산했다. 각 공간은 시작 시점 중앙값으로 정규화했다. ViewMean은 두 거리 평균의 감소, ViewMax는 두 거리 중 큰 값의 감소를 전체 후보에 합산해 다음 이미지를 고른다. 동일한 15 epoch 재학습 결과이며, 앞선 보완성 분석 이후 설계한 탐색이다.</p><table><tr><th>데이터셋</th><th>선택 규칙</th><th>mAP50–95 (%)</th><th>누락</th><th>오탐</th></tr>'+''.join(body)+'</table><p><a href="two_view_results.json">선택 목록·결함별 결과</a></p></section>'
            page.write_text(doc.replace("</main>",section+"</main>"),encoding="utf-8")

if __name__=="__main__":
    if sys.argv[1]=="select":
        for ds in DS:
            for s in (1,2):select(ds,s)
    else:train()
