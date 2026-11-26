from experiment import *
from scipy.special import expit

def run():
    from advance import detector_errors
    lab.HERE=WORK
    for ds in DS:
        root=WORK/'response'/ds
        plan=read(root/'schedule.json');base=read(root/'selection.json');cal=read(root/'calibration.json')
        ids,views=matrices(ds);pos={k:i for i,k in enumerate(ids)}
        pool=np.array([pos[k] for k in plan['pool']]);held=[pos[c['id']] for c in cal]
        y=np.array([c['utility'] for c in cal]);estimates=[]
        for name,dist in views.items():
            distances=dist[np.ix_(pool,held)]
            near=np.argsort(distances,axis=1,kind='stable')[:,:5]
            d=np.take_along_axis(distances,near,axis=1)
            kernel=np.exp(-d/np.maximum(np.median(d,axis=1,keepdims=True),1e-8))
            estimates.append((kernel*y[near]).sum(1)/(kernel.sum(1)+2))
        weights=np.clip(expit((estimates[0]-estimates[1])/.15),.15,.85)
        initial=[pos[k] for k in plan['r0']+plan['first']]
        near={n:v[np.ix_(pool,initial)].min(1) for n,v in views.items()}
        scales={n:float(np.median(v)) for n,v in near.items()}
        block={n:v[np.ix_(pool,pool)]/scales[n] for n,v in views.items()}
        near={n:v/scales[n] for n,v in near.items()};chosen=[]
        for _ in range(5):
            delta={n:np.maximum(near[n][:,None]-block[n],0) for n in views}
            gain=(weights[:,None]*delta['global']+(1-weights[:,None])*delta['local']).sum(0)
            gain[chosen]=-np.inf
            i=int(np.flatnonzero(gain>=gain.max()-1e-12)[0]);chosen.append(i)
            near={n:np.minimum(v,block[n][:,i]) for n,v in near.items()}
        rec=dict(first=plan['first'],second=[ids[pool[i]] for i in chosen],
                 weight_percentiles=np.quantile(weights,[0,.1,.5,.9,1]).tolist(),
                 shared_fixed=len(set(ids[pool[i]] for i in chosen)&set(base['second']['Fixed'])))
        if not (root/'local_selection.json').exists():save(root/'local_selection.json',rec)
        wanted=rec['first']+rec['second'];folder=WORK/'runs/I15'/ds/'seed1'
        same=next((r for file in folder.glob('*/result.json') if (r:=read(file))['method']!='AdaptiveLocal' and set(r['selected'])==set(wanted)),None)
        if same:
            out={**same,'method':'AdaptiveLocal','selected':wanted,'shared_physical_run':same['method']}
            directory=folder/'AdaptiveLocal';directory.mkdir(exist_ok=True)
            if not (directory/'result.json').exists():save(directory/'result.json',out)
            trial=same
        else:trial=lab.fit('I15',ds,1,'AdaptiveLocal',wanted,15)
        detector_errors(trial,read(BASE/'data'/ds/'index.json'))
        print('LOCAL',ds,rec['weight_percentiles'],rec['shared_fixed'],trial['final_ap'],flush=True)

if __name__=='__main__':
    lab.HERE=WORK
    lab.start('local')
    run()
