from lab import *
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

def compare(a,b):
    a,b=(np.asarray(v,float).reshape(-1,6) for v in (a,b))
    n,m=len(a),len(b)
    if n+m==0:return dict(change=0.,presence=0.,shift=0.,conf=0.,delta_count=0,delta_conf=0.)
    paired=[]
    if n and m:
        size=np.maximum(np.minimum(a[:,None,2:4],b[None,:,2:4])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(2)
        area=lambda x: np.prod(x[:,2:4]-x[:,:2],axis=1)
        iou=size/np.maximum(area(a)[:,None]+area(b)[None,:]-size,1e-12)
        eligible=(a[:,None,5]==b[None,:,5])&(iou>=.1)
        # Maximize number of same-class matches first, then total overlap.
        row,col=linear_sum_assignment(np.where(eligible,100+iou,0),maximize=True)
        paired=[(i,j) for i,j in zip(row,col) if eligible[i,j]]
    presence=1-2*len(paired)/(n+m)
    shift=sum(1-iou[i,j] for i,j in paired)/max(n,m)
    conf=sum(abs(a[i,4]-b[j,4]) for i,j in paired)/max(n,m)
    delta_conf=(b[:,4].max() if m else 0.)-(a[:,4].max() if n else 0.)
    return dict(change=float((presence+shift+conf+abs(m-n)/max(n,m))/4),
                presence=float(presence),shift=float(shift),conf=float(conf),delta_count=m-n,delta_conf=float(delta_conf))

def rank(x):
    return (rankdata(x)-.5)/len(x)

def facility(d,indices,initial,weights,groups,seen,explore):
    block=d[np.ix_(indices,indices)]
    current=d[np.ix_(indices,initial)].min(1)
    chosen=[]
    log=[]
    for j in range(5):
        gains=np.maximum(current[:,None]-block,0).T@weights
        available=np.ones(len(indices),bool)
        available[chosen]=False
        exploration=False
        if explore and j==4:
            eligible=available & ~np.isin(groups[indices],list(seen)+groups[indices[chosen]].tolist())
            if eligible.any():
                available=eligible
                # Last slot represents remaining pool mass independent of response.
                gains=np.maximum(current[:,None]-block,0).sum(0)
                exploration=True
        gains[~available]=-np.inf
        idx=int(np.flatnonzero(gains>=gains.max()-1e-12)[0])
        chosen.append(idx)
        log.append(dict(group=int(groups[indices[idx]]),gain=float(gains[idx]),exploration=exploration))
        current=np.minimum(current,block[:,idx])
    return indices[chosen].tolist(),log

def select(ds):
    root=HERE/"response"/ds
    predictions=[read(root/f"{v}_predictions.json") for v in ("r0","control","treated")]
    schedule=read(root/"schedule.json")
    f=BASE/"runs/features"/ds
    ids=read(f/"ids.json"); pos={k:i for i,k in enumerate(ids)}
    z=np.load(f/"features.npy").astype(float)
    with threadpool_limits(limits=3):
        groups=KMeans(n_clusters=round(np.sqrt(len(ids))),n_init=10,random_state=26).fit_predict(z)
    d=np.maximum(1-z@z.T,0)
    np.fill_diagonal(d,0)
    first=schedule["first"]
    init=[pos[k] for k in schedule["r0"]+first]
    pool=np.setdiff1d(np.arange(len(ids)),init)
    assert all(set(v)=={ids[i] for i in pool} for v in predictions)
    rows=[]
    for i in pool:
        key=ids[i]
        base,control,treated=[v[key]["original"] for v in predictions]
        tc=compare(control,treated); bc=compare(base,control); bt=compare(base,treated)
        consistency=[compare(v[key]["original"],v[key]["flip"])["change"] for v in predictions]
        conf=max([b[4] for b in treated],default=0)
        entropy=0. if not 0<conf<1 else float(-(conf*np.log2(conf)+(1-conf)*np.log2(1-conf)))
        uncertainty=.5*(entropy+consistency[-1])
        response=.5*(tc["change"]+max(0.,bt["change"]-bc["change"]))
        rows.append(dict(id=key,group=int(groups[i]),count=[len(base),len(control),len(treated)],
                         r0_control=bc,r0_treated=bt,control_treated=tc,flip_disagreement=consistency,
                         residual_uncertainty=uncertainty,response=response))
    group=groups[pool]
    def smooth(field):
        val=np.array([r[field] for r in rows])
        return .5*val+.5*np.array([val[group==g].mean() for g in group])
    u=rank(smooth("residual_uncertainty")); r=rank(smooth("response"))
    weights={"Rep":np.ones(len(pool)), "U_Rep":.25+.75*u, "LR_AL":.25+.75*u*(.5+r)}
    selected={}; traces={}
    for method,w in weights.items():
        indexes,trace=facility(d,pool,init,w,groups,set(groups[[pos[k] for k in first]]),method!="Rep")
        selected[method]=[ids[i] for i in indexes];traces[method]=trace
    selected["Uncertainty"]=[ids[pool[i]] for i in np.argsort([-v["residual_uncertainty"] for v in rows],kind="stable")[:5]]
    for j,row in enumerate(rows):
        row["smoothed_uncertainty_rank"]=float(u[j]);row["smoothed_response_rank"]=float(r[j])
    assert all(len(set(v))==5 and not set(v)&set(schedule["r0"]+first) for v in selected.values())
    assert selected["Rep"]==ten(ds,1,"Representative")[5:10]
    save(root/"scores.json",rows)
    save(root/"second5.json",dict(first=first,second=selected,traces=traces,
                                   score_sha256=sha(root/"scores.json"),groups=dict(zip(ids,groups.tolist()))))

if __name__=="__main__":
    for ds in DS:
        if not (HERE/"response"/ds/"second5.json").exists():select(ds)
