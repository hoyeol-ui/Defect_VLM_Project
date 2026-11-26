"""Class selection gap attributable arithmetically to density-bin composition.
The outcome is R1-R5 acquisition among candidates left after the shared R0.
Standardize within each seed, dataset, method, then contrast FF vs Random.
"""
from audit import BASE,FF,read,save
import numpy as np
from collections import defaultdict
output=[]
for ds in ['GC10-DET','NEU-DET']:
    index=read(BASE/'data'/ds/'index.json'); refs={x['id']:x for x in index['train']}
    fp=BASE/'runs/features'/ds; ids=read(fp/'ids.json');z=np.load(fp/'features.npy').astype(float)
    d=1-z@z.T;np.fill_diagonal(d,np.inf); density=np.partition(d,9,axis=1)[:,:10].mean(1);bins=np.searchsorted(np.quantile(density,[.2,.4,.6,.8]),density,side='right')
    classes=[{int(s.split()[0]) for s in (BASE/refs[x]['label']).read_text().splitlines() if s.strip()} for x in ids]
    for pair in range(1,6):
        path=BASE/'state/selections'/ds/str(pair);r0=set(read(path/'SHARED_R0/R0.json')['cumulative_ids'])
        eligible=np.array([x not in r0 for x in ids]);contrast=np.zeros(len(ids)); rates=[]
        for m,sign in [(FF,1),('Random',-1)]:
            selected=set(read(path/m/'R5.json')['cumulative_ids'])-r0
            contrast+=sign*np.array([x in selected for x in ids],int)
        for bin_id in range(5):rates.append(contrast[(bins==bin_id)&eligible].mean())
        for c,n in enumerate(index['names']):
            mask=np.array([c in gt for gt in classes])&eligible
            obs=float(contrast[mask].sum())
            explained=float(sum(rates[b]*np.sum(mask&(bins==b)) for b in range(5)))
            output.append(dict(dataset=ds,category=n,pair=pair,observed=obs,bin_expected=explained,within_bin_residual=obs-explained))
save('density_standardization.json',output)
for n in ['crease','waist_folding','scratches','rolled-in_scale','crazing']:
    print(n,np.mean([[x['observed'],x['bin_expected'],x['within_bin_residual']] for x in output if x['category']==n],axis=0))

