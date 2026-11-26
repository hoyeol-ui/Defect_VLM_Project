from experiment import *
from scipy.stats import spearmanr

def run():
    results={}
    for ds in DS:
        root=WORK/'response'/ds
        rows=read(root/'calibration.json');ids,views=matrices(ds)
        _,lookup,_=data_for(ds,1)
        pos={k:i for i,k in enumerate(ids)}
        ix=[pos[r['id']] for r in rows]
        y=np.array([r['utility'] for r in rows]);group=np.array([lookup[r['id']]['component_id'] for r in rows])
        baseline=[];pred={k:[] for k in views}
        for i in range(len(rows)):
            available=np.flatnonzero(group!=group[i])
            assert len(available)>=5
            baseline.append(float(y[available].mean()))
            for name,dist in views.items():
                near=available[np.argsort(dist[ix[i],np.array(ix)[available]],kind='stable')[:5]]
                d=dist[ix[i],np.array(ix)[near]]
                k=np.exp(-d/max(float(np.median(d)),1e-8))
                pred[name].append(float(k@y[near]/(k.sum()+2)))
        baseline=np.array(baseline)
        results[ds]=dict(nonzero_utility=int(np.sum(y!=0)),n=len(rows),mean=float(y.mean()),
                        constant_group_loo_mse=float(np.mean((baseline-y)**2)),
                        spaces={n:dict(group_loo_mse=float(np.mean((np.array(v)-y)**2)),
                                       mse_vs_constant=float(np.mean((np.array(v)-y)**2)-np.mean((baseline-y)**2)),
                                       rho=float(spearmanr(v,y).statistic)) for n,v in pred.items()})
    target=WORK/'utility_diagnostics.json'
    if not target.exists():save(target,results)
    print(json.dumps(results,ensure_ascii=False,indent=1))

if __name__=='__main__':run()
