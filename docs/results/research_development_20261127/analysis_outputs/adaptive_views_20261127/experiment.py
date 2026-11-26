from pathlib import Path
import sys
import hashlib
import json
import time
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

WORK=Path(__file__).resolve().parent
OLDER=WORK.parent/'patch_lr_al_20261126'
sys.path.insert(0,str(OLDER))
import lab
from lab import BASE,DS,PREV,read,save,sha,data_for
from response_probe import schedule,paired_update,infer
from lral import compare,rank

def prepare(ds):
    root=WORK/'response'/ds
    root.mkdir(parents=True,exist_ok=True)
    index,lookup,r0=data_for(ds,1)
    first=read(PREV/'small_selection_ids.json')[f'{ds}_1_5']['Representative']
    # Hold out whole known similarity components from both response branches.
    groups={lookup[k]['component_id'] for k in r0}
    groups-={lookup[k]['component_id'] for k in first}
    ordered=sorted(groups,key=lambda g:hashlib.sha256(('adaptive-views-v1'+g).encode()).hexdigest())
    held_groups=set(ordered[:max(1,round(.25*len(groups)))])
    held=[k for k in r0 if lookup[k]['component_id'] in held_groups]
    allowed=[k for k in r0 if k not in held]
    steps=schedule(allowed,first)
    used={k for s in steps for k in s['common']+[s['control'],s['new']]}
    assert not used&set(held)
    pool=sorted(set(lookup)-set(r0)-set(first))
    pt=BASE/'runs/models'/f'{ds}_SHARED_R0_pair1_R0/train/weights/best.pt'
    assert sha(pt)==read(pt.parents[2]/'COMPLETE.json')['best_sha']
    target=root/'schedule.json'
    rec=dict(r0=r0,first=first,heldout=held,update_r0=allowed,steps=steps,source_sha=sha(pt),pool=pool)
    if target.exists():assert read(target)==rec
    else:save(target,rec)
    for which in ('control','treated'):paired_update(ds,which,steps,root,pt,lookup)
    for which in ('r0','control','treated'):infer(ds,which,pool+held,root,pt,lookup)

def calibration(ds,held,pred,lookup):
    from retrospective import measure
    records=[]
    for key in held:
        row=lookup[key]
        stats={}
        for m in ('r0','control','treated'):
            boxes=[]
            for b in pred[m][key]['original']:
                if b[4]>=.25:boxes.append([b[0]*row['width'],b[1]*row['height'],b[2]*row['width'],b[3]*row['height'],*b[4:]])
            match,fp=measure([row],{key:boxes})
            stats[m]=dict(tp=sum(hit for _,_,_,hit in match),fp=fp,gt=len(match),miss=sum(not hit for _,_,_,hit in match))
        a,b=stats['control'],stats['treated']
        utility=((b['tp']-a['tp'])-(b['fp']-a['fp']))/max(1,a['gt'])
        records.append(dict(id=key,utility=utility,counts=stats))
    return records

def matrices(ds):
    fd=BASE/'runs/features'/ds
    ids=read(fd/'ids.json');z=np.load(fd/'features.npy')
    cache=WORK/f'distances_{ds}.npz'
    if cache.exists():
        with np.load(cache) as v:return ids,{k:v[k] for k in ('global','local')}
    sys.path.insert(0,str(PREV))
    from patch_sets import set_distance
    chunks=sorted((PREV/('tokens_'+ds)).glob('*.npz'),key=lambda p:int(p.stem))
    descriptors=np.concatenate([np.load(p)['sets'] for p in chunks]).astype(float)
    local=np.empty((len(ids),len(ids)))
    for start in range(0,len(ids),12):
        ix=np.arange(start,min(start+12,len(ids)))
        local[:,ix]=set_distance(descriptors,ix)
    views={'global':cdist(z,z),'local':np.maximum(local,0)}
    for v in views.values():np.fill_diagonal(v,0)
    np.savez(cache,**views)
    return ids,views

def representative(views,pool,initial,w,count=5,importance=None):
    blocks={k:v[np.ix_(pool,pool)] for k,v in views.items()}
    near={k:v[np.ix_(pool,initial)].min(1) for k,v in views.items()}
    scales={k:float(np.median(v)) for k,v in near.items()}
    near={k:v/scales[k] for k,v in near.items()}
    blocks={k:v/scales[k] for k,v in blocks.items()}
    importance=np.ones(len(pool)) if importance is None else importance
    selected=[];trace=[]
    for step in range(count):
        gains={k:np.maximum(near[k][:,None]-blocks[k],0).T@importance for k in views}
        total=w*gains['global']+(1-w)*gains['local']
        total[selected]=-np.inf
        i=int(np.flatnonzero(total>=total.max()-1e-12)[0])
        selected.append(i)
        trace.append(dict(global_gain=float(gains['global'][i]),local_gain=float(gains['local'][i]),global_weight=float(w)))
        near={k:np.minimum(v,blocks[k][:,i]) for k,v in near.items()}
    return pool[selected].tolist(),trace

def choose(ds):
    root=WORK/'response'/ds
    if (root/'selection.json').exists():return
    index,lookup,r0=data_for(ds,1)
    plan=read(root/'schedule.json')
    pred={m:read(root/f'{m}_predictions.json') for m in ('r0','control','treated')}
    held=plan['heldout'];first=plan['first'];keys=plan['pool']
    ids,views=matrices(ds);pos={k:i for i,k in enumerate(ids)}
    pool=np.array([pos[k] for k in keys]);initial=[pos[k] for k in r0+first]
    rows=calibration(ds,held,pred,lookup)
    y=np.array([r['utility'] for r in rows])
    corrected=np.maximum(np.abs(y)-.05,0)*np.sign(y)
    summary={};estimates=[];response_rows=[]
    for k in keys:
        p=[pred[m][k] for m in ('r0','control','treated')]
        changes=[compare(a['original'],b['original'])['change'] for a,b in ((p[0],p[1]),(p[0],p[2]),(p[1],p[2]))]
        residual=compare(p[2]['original'],p[2]['flip'])['change']
        confidence=max((b[4] for b in p[2]['original']),default=0.)
        entropy=-(confidence*np.log2(confidence)+(1-confidence)*np.log2(1-confidence)) if 0<confidence<1 else 0.
        response_rows.append(dict(id=k,response=.5*(changes[2]+max(0.,changes[1]-changes[0])),uncertainty=.5*(entropy+residual),changes=changes))
    response=np.array([r['response'] for r in response_rows])
    hidx=[pos[k] for k in held];sidx=[pos[k] for k in first]
    for name,dist in views.items():
        delta=dist[np.ix_(hidx,sidx)].min(1)
        bandwidth=max(float(np.median(delta)),1e-8)
        kernel=np.exp(-delta/bandwidth)
        estimate=float(kernel@corrected/(kernel.sum()+5))
        estimates.append(estimate)
        neighbors=np.unique(np.argsort(dist[np.ix_(sidx,pool)],axis=1,kind='stable')[:,:10])
        # The candidate response is label-free and describes propagation only.
        summary[name]=dict(calibration_weights=kernel.tolist(),bandwidth=bandwidth,utility=estimate,
                           mean_neighbor_response=float(response[neighbors].mean()),neighbors=[keys[i] for i in neighbors])
    w=float(np.clip(softmax(np.array(estimates)/.15)[0],.15,.85))
    second={};trace={}
    for m,weight in (('Global',1.),('Local',0.),('Fixed',.5),('Adaptive',w)):
        ix,t=representative(views,pool,initial,weight)
        second[m]=[ids[i] for i in ix];trace[m]=t
    # Reuse LR-AL's control-corrected response and uncertainty with its existing
    # k-means neighborhoods, coverage objective and final exploration slot.
    from lral import facility
    old=read(OLDER/'response'/ds/'second5.json')
    groups=np.array([old['groups'][k] for k in ids])
    group=groups[pool]
    def smoothed(field):
        val=np.array([r[field] for r in response_rows])
        return rank(.5*val+.5*np.array([val[group==g].mean() for g in group]))
    weights=.25+.75*smoothed('uncertainty')*(.5+smoothed('response'))
    z=np.load(BASE/'runs/features'/ds/'features.npy').astype(float)
    ix,t=facility(np.maximum(1-z@z.T,0),pool,initial,weights,groups,set(groups[sidx]),True)
    second['LR_AL']=[ids[i] for i in ix];trace['LR_AL']=t
    assert all(len(set(v))==5 and not set(v)&set(r0+first) for v in second.values())
    save(root/'calibration.json',rows)
    save(root/'response_scores.json',response_rows)
    save(root/'selection.json',dict(first=first,second=second,global_weight=w,space_utilities=summary,
                                   estimates=estimates,trace=trace,calibration_sha=sha(root/'calibration.json')))
    print('SELECTED',ds,'weight',w,'utilities',estimates,flush=True)

def train_all():
    from advance import detector_errors
    lab.HERE=WORK
    for ds in DS:
        rec=read(WORK/'response'/ds/'selection.json')
        index=read(BASE/'data'/ds/'index.json')
        for m,chosen in rec['second'].items():
            all_ids=rec['first']+chosen
            existing=list((WORK/'runs/I15'/ds/'seed1').glob('*/result.json'))
            same=next((r for p in existing if set((r:=read(p))['selected'])==set(all_ids)),None)
            if same is None:r=lab.fit('I15',ds,1,m,all_ids,15)
            else:
                directory=WORK/'runs/I15'/ds/'seed1'/m
                directory.mkdir(parents=True,exist_ok=True)
                r={**same,'method':m,'selected':all_ids,'shared_physical_run':same['method']}
                if not (directory/'result.json').exists():save(directory/'result.json',r)
            detector_errors(r,index)

def main():
    lab.HERE=WORK
    lab.start('integration')
    for ds in DS:prepare(ds);choose(ds)
    train_all()

if __name__=='__main__':main()
