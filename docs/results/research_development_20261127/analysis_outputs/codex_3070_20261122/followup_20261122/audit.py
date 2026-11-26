"""Independent October snapshot audit and frozen train sample design."""
import json, csv, hashlib, itertools, os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
LOCAL=ROOT/'research_extensions/runpod_local_final_20261027_01'
BASE=LOCAL/'server_snapshot/runpod_200e_5seed_blackwell_entropy04'
FF='DINOv2_S14_F518_FF'
def read(p): return json.loads(p.read_bytes())
def save(name,o): (OUT/name).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ranks(a):
 a=np.around(np.array(a),9)
 return [(np.sum(a<v)+(np.sum(a==v)+1)/2) for v in a]
def audit():
 metric={}; sample=[]; collected={}
 for p in (LOCAL/'test_execution/models').glob('*/metrics.json'):
  c=read(p);m=c['model']; metric[m['dataset'],m['pair'],m['method'],m['round']]=c
 assert len(metric)==170
 for ds,wanted in [('GC10-DET',['punching_hole','crease','waist_folding']),('NEU-DET',['scratches','rolled-in_scale','crazing'])]:
  idx=read(BASE/'data'/ds/'index.json');pool={x['id']:x for x in idx['train']}; fp=BASE/'runs/features'/ds
  ids=read(fp/'ids.json'); z=np.load(fp/'features.npy').astype('d'); done=read(fp/'COMPLETE.json')
  assert set(ids)==set(pool) and digest(fp/'features.npy')==done['feature_sha'] and digest(fp/'ids.json')==done['ids_sha']
  loc={x:i for i,x in enumerate(ids)}; names=idx['names']
  gt=np.zeros((len(ids),len(names)),int)
  for i,id in enumerate(ids):
   p=BASE/pool[id]['label']; assert digest(p)==pool[id]['label_sha']
   for line in p.read_text().splitlines():
    if line.strip(): gt[i,int(line.split()[0])]+=1
  dist=1-z@z.T;np.fill_diagonal(dist,np.inf)
  order=np.sort(dist,axis=1);nn=dist.argmin(axis=1)
  sel={};steps=0;nauc=[];daps=[];classauc=[];rcount=[];fcount=[];boxdelta=[]
  def get(m,p,r):return read(BASE/'state/selections'/ds/str(p)/m/f'R{r}.json')
  for pair in range(1,6):
   common=get('SHARED_R0',pair,0)['selected_ids']; selected=np.array([loc[id] for id in common]);ref=dist[:,selected].min(1);ref[selected]=-np.inf
   for r in range(1,6):
    orig=get(FF,pair,r)
    for id in orig['selected_ids']:
     chosen=np.flatnonzero(ref>=ref.max()-1e-12)[0]
     assert ids[chosen]==id
     ref=np.minimum(ref,dist[:,chosen]);ref[chosen]=-np.inf;steps+=1
   for m in ['Random',FF]:
    sel[m,pair]=np.array([loc[id] for id in get(m,pair,5)['cumulative_ids']])
   f,ra=sel[FF,pair],sel['Random',pair]
   fcount.append((gt[f]>0).sum(0));rcount.append((gt[ra]>0).sum(0));boxdelta.append(gt[f].sum(0)-gt[ra].sum(0))
   deltas=[];class_deltas=[];counts=[]
   for r in range(6):
    a,b=[metric[ds,pair,m if r else 'SHARED_R0',r] for m in [FF,'Random']]
    counts.append(a['model']['train_images']);deltas.append(100*(a['overall']['metrics/mAP50-95(B)']-b['overall']['metrics/mAP50-95(B)']))
    class_deltas.append([100*(x['AP50_95']-y['AP50_95']) for x,y in zip(a['class_metrics'],b['class_metrics'])])
   nauc.append(float(np.dot(np.diff(counts),(np.array(deltas[:-1])+deltas[1:])/2)/(counts[-1]-counts[0])))
   classauc.append(np.diff(counts)@((np.array(class_deltas[:-1])+class_deltas[1:])/2)/(counts[-1]-counts[0]));daps.append(class_deltas[-1])
  tests={}
  comp=np.array([pool[x]['component_id'] for x in ids])
  restricted=dist.copy();restricted[comp[:,None]==comp]=np.inf
  for k in [5,10,20,40,'10_outside_component']:
   d=(np.partition(restricted,9,axis=1)[:,:10] if isinstance(k,str) else order[:,:k]).mean(1)
   lo,hi=np.quantile(d,[.2,.8]);groups=[d<lo,d>=hi];tests[k]={m:[[float(np.isin(np.where(g)[0],sel[m,p]).mean()) for p in range(1,6)] for g in groups] for m in ['Random',FF]}
   tests[k]['class_means']={n:float(d[gt[:,c]>0].mean()) for c,n in enumerate(names)}
  dist10=order[:,:10].mean(1); class_rows=[]
  for c,n in enumerate(names):
   a=np.array(fcount)[:,c];b=np.array(rcount)[:,c]
   class_rows.append(dict(name=n,pool=int(sum(gt[:,c]>0)),ff=a.tolist(),random=b.tolist(),delta_img=(a-b).mean(),delta_box=np.array(boxdelta)[:,c].mean(),ap=np.array(daps)[:,c].mean(),nauc=np.array(classauc)[:,c].mean()))
  for name in wanted:
   c=names.index(name); eligible=[i for i in sel[FF,1] if gt[i,c]>0]
   for q,group in enumerate(np.array_split(sorted(eligible,key=lambda i:(dist10[i],ids[i])),5),1):
    for i in sorted(group,key=lambda i:ids[i])[:2]:
     sample.append(dict(dataset=ds,category=name,within_class_quintile=q,id=ids[i],index=int(i),image=pool[ids[i]]['image'],label=pool[ids[i]]['label'],image_sha=pool[ids[i]]['image_sha'],label_sha=pool[ids[i]]['label_sha']))
  rho=float(np.corrcoef(ranks([x['delta_img'] for x in class_rows]),ranks([x['ap'] for x in class_rows]))[0,1])
  collected[ds]=dict(nAULC=nauc,unadjusted_p=float(np.mean([abs(np.mean(np.array(nauc)*s))>=abs(np.mean(nauc))-1e-12 for s in itertools.product([1,-1],repeat=5)])),ff_steps=steps,nn_share=float(np.any((gt>0)&(gt[nn]>0),axis=1).mean()),rho=rho,k=tests,classes=class_rows)
 save('independent_audit.json',collected);assert len(sample)==60
 save('sample_before_inference.json',sample)
 print('frozen',len(sample),len(set(x['id'] for x in sample)),digest(OUT/'sample_before_inference.json'))
if __name__=='__main__':audit()

