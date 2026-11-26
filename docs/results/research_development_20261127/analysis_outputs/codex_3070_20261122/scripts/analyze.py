"""Read-only audit of downloaded final campaign. All writes confined to OUT.
No model imports, training, inference, network, extraction, or package installs.
Run: python -B analysis_outputs/codex_3070_20261122/scripts/analyze.py
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import csv, json, hashlib, itertools, platform, subprocess, datetime, collections
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'analysis_outputs/codex_3070_20261122'
LOCAL = ROOT/'research_extensions/runpod_local_final_20261027_01'
BASE = LOCAL/'server_snapshot/runpod_200e_5seed_blackwell_entropy04'
PUB = ROOT/'research_extensions/github_runpod_170_final_20261027/docs/results/runpod_170_final_20261027'
FF, RA, EN = 'DINOv2_S14_F518_FF', 'Random', 'Entropy_NCS_MEAN_V2'
METHODS=[RA,FF,EN]
manifest={}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def record(p, level='원본 확인'):
    p=Path(p)
    if str(p) not in manifest:
        st=p.stat();manifest[str(p)]={'path':str(p),'bytes':st.st_size,'mtime':datetime.datetime.fromtimestamp(st.st_mtime).isoformat(),'sha256':sha(p),'evidence':level,'campaign':BASE.name}
    return p
def read(p, level='원본 확인'):
    p=record(p,level);o=json.loads(p.read_text(encoding='utf-8-sig'))
    manifest[str(p)]['keys']=list(o) if isinstance(o,dict) else 'list'
    manifest[str(p)]['items']=len(o)
    return o
def csvread(p):
    p=record(p,'파생 집계만 확인')
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);rows=list(reader)
        manifest[str(p)].update(rows=len(rows),columns=reader.fieldnames)
    return rows
def writejson(name,o):
    (OUT/'data'/name).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def writecsv(name,rows):
    if not rows:return
    with (OUT/'data'/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(a):
    a=np.asarray(a,dtype=float)
    return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)) if len(a)>1 else 0.,'values':a.tolist()}
def quant(a):return [float(x) for x in np.quantile(a,[0,.25,.5,.75,1])]
def area(boxes):return [float(b[2]*b[3]) for b in boxes]
def auc(x,y):
    x=np.array(x,float);y=np.array(y,float)
    return float(np.sum(np.diff(x)*(y[:-1]+y[1:])/2)/(x[-1]-x[0]))
def flip(a):
    a=np.array(a,float);null=[abs(np.mean(a*np.array(s))) for s in itertools.product([-1,1],repeat=len(a))]
    return float(np.mean(np.array(null)>=abs(a.mean())-1e-12))
def cmd(args):return subprocess.run(args,capture_output=True,text=True,encoding='utf-8',errors='replace').stdout.strip()

environment={'OS':platform.platform(),'python':platform.python_version(),'numpy':np.__version__,'cwd':str(ROOT),'training':False,'inference':False,'network':False,'GT_usage':'posthoc train diagnostics only; no test GT analysis','gpu':cmd(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'])}
for repo in [ROOT/'Defect_VLM_Project',PUB.parents[2]]:
    environment[str(repo)]={'HEAD':cmd(['git','-C',str(repo),'rev-parse','HEAD']),'status_before':cmd(['git','-C',str(repo),'status','--short'])}
writejson('environment_before.json',environment)
provenance=read(PUB/'PROVENANCE.json');cfg=read(PUB/'protocol/EFFECTIVE_CONFIG.json')
frozen=read(BASE/'state/FROZEN_PLAN.json');protocol=read(BASE/'config/PROTOCOL.json')
for f in ['selection_functions.py','feature_functions.py','src/strict_loop.py','src/entropy.py']:
    record(BASE/f)
physical=read(LOCAL/'results/PHYSICAL_MODEL_METRICS.json')
published=read(PUB/'results/PHYSICAL_MODEL_METRICS.json','파생 집계만 확인')
posthoc=read(PUB/'results/POSTHOC_ANALYSIS.json','파생 집계만 확인')
summary=read(LOCAL/'results/TEST_SUMMARY.json')
metric_csv=csvread(PUB/'results/METRICS_170.csv');class_csv=csvread(PUB/'results/CLASS_METRICS_170.csv')
mp={x['model']['cell_id']:x for x in physical}
metric_error=max(abs(float(row['metrics/mAP50-95(B)'])-100*mp[row['cell_id']]['metrics']['metrics/mAP50-95(B)']) for row in metric_csv)
class_error=max(abs(float(row['AP50_95'])-100*next(c for c in mp[row['cell_id']]['per_class'] if c['class_id']==int(row['class_id']))['AP50_95']) for row in class_csv)
portable_equal=all(a['metrics']==b['metrics'] and a['per_class']==b['per_class'] and a['model']['best_sha']==b['model']['best_sha'] for a,b in zip(physical,published))
logical={(x['model']['dataset'],x['model']['method'],x['model']['pair'],x['model']['round']):x for x in physical}
def cell(ds,m,p,r):return logical[(ds,'SHARED_R0' if r==0 else m,p,r)]
metric_rows=[];pair_rows=[];class_rows=[];curve_rows=[];full_rows=[]
for ds in cfg['datasets']:
    xs=cfg['counts'][ds]
    for m in METHODS:
        for p in range(1,6):
            ys=[100*cell(ds,m,p,r)['metrics']['metrics/mAP50-95(B)'] for r in range(6)]
            metric_rows.append({'dataset':ds,'method':m,'pair':p,'nAULC_actual':auc(xs,ys),'nAULC_nominal':auc(cfg['budgets_percent'],ys),'R5_mAP':ys[-1]})
            for r,y in enumerate(ys):curve_rows.append({'dataset':ds,'method':m,'pair':p,'round':r,'train_images':xs[r],'mAP50_95_percent':y})
    for other in [RA,EN]:
        a=[next(x['nAULC_actual'] for x in metric_rows if (x['dataset'],x['method'],x['pair'])==(ds,FF,p))-next(x['nAULC_actual'] for x in metric_rows if (x['dataset'],x['method'],x['pair'])==(ds,other,p)) for p in range(1,6)]
        b=[100*(cell(ds,FF,p,5)['metrics']['metrics/mAP50-95(B)']-cell(ds,other,p,5)['metrics']['metrics/mAP50-95(B)']) for p in range(1,6)]
        pair_rows.append({'dataset':ds,'contrast':'FF-'+other,'nAULC_diff':stats(a),'R5_diff':stats(b),'exact_signflip_p':flip(a)})
    names=[x['name'] for x in cell(ds,RA,1,0)['per_class']]
    for ci,name in enumerate(names):
        a=[];b=[]
        for p in range(1,6):
            ff=[100*cell(ds,FF,p,r)['per_class'][ci]['AP50_95'] for r in range(6)]
            ra=[100*cell(ds,RA,p,r)['per_class'][ci]['AP50_95'] for r in range(6)]
            a.append(auc(xs,ff)-auc(xs,ra));b.append(ff[-1]-ra[-1])
        class_rows.append({'dataset':ds,'class':name,'nAULC_delta':stats(a),'R5_AP_delta':stats(b)})
    full=[x for x in physical if x['model']['dataset']==ds and x['model']['budget_percent']==100]
    full_values=[100*x['metrics']['metrics/mAP50-95(B)'] for x in sorted(full,key=lambda x:x['model']['pair'])]
    full_rows.append({'dataset':ds,'full_mAP':stats(full_values),'FF_R5_minus_full':stats([100*cell(ds,FF,p,5)['metrics']['metrics/mAP50-95(B)']-full_values[p-1] for p in range(1,6)])})
order=sorted(range(4),key=lambda i:pair_rows[i]['exact_signflip_p']);last=0
for k,i in enumerate(order):
    last=max(last,min(1,(4-k)*pair_rows[i]['exact_signflip_p']));pair_rows[i]['Holm_p']=last
writecsv('nAULC_by_pair.csv',metric_rows);writecsv('curves_by_pair.csv',curve_rows)
writejson('metric_audit.json',{'physical_models':len(physical),'unique_cells':len(mp),'shared_R0':sum(x['model']['method']=='SHARED_R0' for x in physical),'full_model_count':sum(x['model']['budget_percent']==100 for x in physical),'logical_rows':190,'csv_metric_max_abs_error_pp':metric_error,'csv_class_max_abs_error_pp':class_error,'published_portable_content_equal':portable_equal,'summary_sha_matches_provenance':sha(LOCAL/'results/TEST_SUMMARY.json')==provenance['source_summary_sha256'],'comparisons':pair_rows,'classes':class_rows,'full':full_rows})
print('METRICS',[(x['dataset'],x['contrast'],round(x['nAULC_diff']['mean'],6),x['exact_signflip_p'],x['Holm_p']) for x in pair_rows],flush=True)

composition=[];box_rows=[];pool_rows=[];geometry_rows=[];density_rows=[];cluster_rows=[];step_rows=[];entropy_rows=[];checks=[];feature_summary=[];nearest_rows=[];image_rows=[];visual_specs=[]
for ds in cfg['datasets']:
    print('DATASET',ds,flush=True)
    index=read(BASE/f'data/{ds}/index.json');names=index['names'];items={x['id']:x for x in index['train']};train_ids=sorted(items)
    fp=BASE/f'runs/features/{ds}';ids=read(fp/'ids.json');complete=read(fp/'COMPLETE.json');geo=read(fp/'geometry.json');record(fp/'features.npy')
    z=np.load(fp/'features.npy',allow_pickle=False).astype(np.float64)
    assert ids==train_ids and z.shape==(len(ids),384) and np.isfinite(z).all()
    assert sha(fp/'features.npy')==complete['feature_sha']==frozen['features'][ds]
    assert sha(fp/'ids.json')==complete['ids_sha']
    assert sha(fp/'geometry.json')==complete['geometry_sha']
    pos={id:i for i,id in enumerate(ids)};labels={};classes={};box_values={};descriptors=[];invalid=[]
    hash_ok=collections.Counter()
    for id in ids:
        it=items[id];lp=BASE/it['label'];ip=BASE/it['image'];record(lp);record(ip)
        assert sha(lp)==it['label_sha'] and sha(ip)==it['image_sha'];hash_ok['labels']+=1;hash_ok['images']+=1
        rows=[list(map(float,line.split())) for line in lp.read_text().splitlines() if line.strip()]
        labels[id]=rows;classes[id]={int(x[0]) for x in rows}
        for row in rows:
            ci,xc,yc,w,h=row
            if int(ci)!=ci or not 0<=ci<len(names) or min(w,h)<=0 or min(xc-w/2,yc-h/2)<-1e-5 or max(xc+w/2,yc+h/2)>1+1e-5:invalid.append(id)
        with Image.open(ip) as im:
            a=np.asarray(im.convert('L').resize((64,64)),dtype=float)/255
            assert im.size==(it['width'],it['height'])
        mask=np.ones((64,64),bool);yy,xx=np.mgrid[0:64,0:64];xx=(xx+.5)/64;yy=(yy+.5)/64
        for _,xc,yc,w,h in rows:mask &= ~((abs(xx-xc)<=w/2)&(abs(yy-yc)<=h/2))
        pixels=a[mask];gx=(mask[:,1:]&mask[:,:-1]);gy=(mask[1:,:]&mask[:-1,:])
        desc=[float(pixels.mean()) if pixels.size else 0.,float(pixels.std()) if pixels.size else 0.,float(np.abs(np.diff(a,axis=1))[gx].mean()) if gx.any() else 0.,float(np.abs(np.diff(a,axis=0))[gy].mean()) if gy.any() else 0.]
        descriptors.append(desc)
        image_rows.append({'dataset':ds,'id':id,'class_ids':','.join(map(str,sorted(classes[id]))),'boxes':len(rows),'mean_bbox_area':np.mean([r[3]*r[4] for r in rows]) if rows else 0,'background_grid_fraction':float(mask.mean()),'bg_mean':desc[0],'bg_std':desc[1],'bg_dx':desc[2],'bg_dy':desc[3]})
    # Splits audited by ID/component and on-disk test filenames only; no test GT opened.
    train_set=set(items);dev_set={x['id'] for x in index['dev']};test_set={p.stem for p in (LOCAL/f'test_inputs/{ds}/images/test').iterdir() if p.is_file()}
    assert len(test_set)==cfg['test_split_images'][ds]
    train_comps={x['component_id'] for x in index['train']};dev_comps={x['component_id'] for x in index['dev']}
    checks.append({'dataset':ds,'train':len(train_set),'dev':len(dev_set),'test':len(test_set),'train_dev_ID_overlap':len(train_set&dev_set),'train_test_ID_overlap':len(train_set&test_set),'dev_test_ID_overlap':len(dev_set&test_set),'train_dev_component_overlap':len(train_comps&dev_comps),'invalid_bbox_images':len(set(invalid)),'train_duplicate_image_hashes':len(items)-len({x['image_sha'] for x in items.values()}),'train_components':len(train_comps),'train_label_image_hashes_verified':dict(hash_ok)})
    d=1-z@z.T;np.fill_diagonal(d,np.inf)
    knn=np.partition(d,9,axis=1)[:,:10].mean(axis=1);nn=np.argmin(d,axis=1)
    density_bin=np.minimum(np.searchsorted(np.quantile(knn,[.2,.4,.6,.8]),knn,side='right'),4)
    # Label-free descriptive 12-cluster Voronoi partition, canonical first ID then FF centers.
    centers=[0];min_d=d[:,0].copy();min_d[0]=0
    for _ in range(11):
        c=int(np.argmax(min_d));centers.append(c);min_d=np.minimum(min_d,d[:,c]);min_d[centers]=0
    dc=d[:,centers].copy()
    for j,c in enumerate(centers):dc[c,j]=0
    clusters=np.argmin(dc,axis=1)
    sels={}
    for p in range(1,6):
        r0p=BASE/f'state/selections/{ds}/{p}/SHARED_R0/R0.json';r0=read(r0p);assert set(r0['cumulative_ids'])<=train_set
        r0ids=r0['cumulative_ids']
        for m in METHODS:
            prev=r0ids
            for r in range(6):
                sp=r0p if r==0 else BASE/f'state/selections/{ds}/{p}/{m}/R{r}.json'
                sel=r0 if r==0 else read(sp);cur=sel['cumulative_ids'];new=sel['selected_ids'];sels[(m,p,r)]=sel
                assert sha(BASE/f'data/{ds}/index.json')==sel['index_sha']
                assert len(cur)==cfg['counts'][ds][r] and len(set(cur))==len(cur) and set(cur)<=train_set
                if r:assert cur==prev+new and not set(prev)&set(new)
                if sp.relative_to(BASE).as_posix() in frozen['precomputed_selection_files']:assert sha(sp)==frozen['precomputed_selection_files'][sp.relative_to(BASE).as_posix()]
                if m==FF and r:assert sel['feature_sha']==sha(fp/'features.npy')
                model=cell(ds,m,p,r)['model'];loader=BASE/f"runs/models/{model['cell_id']}/loader_ids.json";lo=read(loader)
                assert lo['train']==cur and set(lo['dev'])==dev_set and sha(loader)==model['loader_sha']
                for ci,name in enumerate(names):
                    inc=[i for i in cur if ci in classes[i]];newinc=[i for i in new if ci in classes[i]]
                    composition.append({'dataset':ds,'method':m,'pair':p,'round':r,'class':name,'cumulative_images':len(inc),'new_images':len(newinc),'cumulative_boxes':sum(sum(int(b[0])==ci for b in labels[i]) for i in cur),'new_boxes':sum(sum(int(b[0])==ci for b in labels[i]) for i in new),'selected_fraction':len(inc)/len(cur),'pool_fraction':sum(ci in classes[i] for i in ids)/len(ids),'multi_class_image_fraction':sum(len(classes[i])>1 for i in cur)/len(cur),'multi_box_image_fraction':sum(len(labels[i])>1 for i in cur)/len(cur)})
                    if r==5:
                        boxes=[b[1:] for i in inc for b in labels[i] if int(b[0])==ci]
                        if boxes:
                            box_rows.append({'dataset':ds,'method':m,'pair':p,'class':name,'boxes':len(boxes),'area_median':float(np.median(area(boxes))),'aspect_median':float(np.median([b[2]/b[3] for b in boxes])),'x_mean':float(np.mean([b[0] for b in boxes])),'y_mean':float(np.mean([b[1] for b in boxes]))})
                prev=cur
            selected=[pos[i] for i in prev]
            for bi in range(5):
                members=np.flatnonzero(density_bin==bi);nsel=int(np.sum(density_bin[selected]==bi))
                density_rows.append({'dataset':ds,'method':m,'pair':p,'density_quintile':bi+1,'pool_images':len(members),'selected_images':nsel,'selection_rate':nsel/len(members),'mean_10nn_distance':float(knn[members].mean())})
            for cl in range(12):
                members=np.flatnonzero(clusters==cl);nsel=int(np.sum(clusters[selected]==cl))
                cluster_rows.append({'dataset':ds,'method':m,'pair':p,'cluster':cl,'center_id':ids[centers[cl]],'pool_images':len(members),'selected_images':nsel,'selection_rate':nsel/len(members)})
        # Replay frozen FF sequence from its original R0; distances reconstructed, never original logs.
        ref=[pos[i] for i in r0ids];available=np.ones(len(ids),bool);available[ref]=False
        dist=np.min(d[:,ref],axis=1);dist[ref]=0
        for r in range(1,6):
            for step,id in enumerate(sels[(FF,p,r)]['selected_ids'],1):
                vals=dist[available];best=float(vals.max());pick=int(np.flatnonzero(available&(dist>=best-1e-12))[0])
                assert ids[pick]==id,('FF replay differs',ds,p,r,step)
                step_rows.append({'dataset':ds,'pair':p,'round':r,'step':step,'id':id,'FF_nearest_distance_reconstructed':float(dist[pick]),'same_candidate_pool_uniform_expected_distance':float(vals.mean()),'same_candidate_pool_uniform_median_distance':float(np.median(vals)),'candidate_count':len(vals),'replay_exact':True})
                available[pick]=False;dist=np.minimum(dist,d[:,pick]);dist[pick]=0
        for r in range(1,6):
            ap=BASE/f'runs/acquisitions/{ds}_pair{p}_R{r}';diag=read(ap/'diagnostics.json');ranking=read(ap/'ranking.json');sel=sels[(EN,p,r)]
            assert [x['id'] for x in ranking[:len(sel['selected_ids'])]]==sel['selected_ids']
            assert sum(x['detections']==0 for x in ranking)==diag['no_prediction_n']
            entropy_rows.append({'dataset':ds,'pair':p,'round':r,**{k:diag[k] for k in ['eligible_n','query_n','no_prediction_n','no_prediction_fraction','cutoff_score','selected_by_cutoff_ID_tie_fraction']},'selected_zero_detection':sum(x['detections']==0 for x in ranking[:len(sel['selected_ids'])])})
    for ci,name in enumerate(names):
        ii=[pos[i] for i in ids if ci in classes[i]];boxes=[b[1:] for i in ids for b in labels[i] if int(b[0])==ci]
        pool_rows.append({'dataset':ds,'class':name,'pool_images':len(ii),'pool_fraction':len(ii)/len(ids),'pool_boxes':len(boxes),'bbox_area_median':float(np.median(area(boxes))) if boxes else 0,'mean_10nn_distance':float(knn[ii].mean()),'median_10nn_distance':float(np.median(knn[ii])),'same_class_nearest_fraction':float(np.mean([ci in classes[ids[nn[i]]] for i in ii]))})
    bg=np.array(descriptors);bg=(bg-bg.mean(axis=0))/np.maximum(bg.std(axis=0),1e-8)
    bg_nn=np.linalg.norm(bg-bg[nn],axis=1)
    random_pos=np.random.default_rng(20261122).integers(1,len(ids),len(ids));random_pos=(np.arange(len(ids))+random_pos)%len(ids)
    bg_rand=np.linalg.norm(bg-bg[random_pos],axis=1)
    feature_summary.append({'dataset':ds,'shape':list(z.shape),'norm_max_error':float(np.max(np.abs(np.linalg.norm(z,axis=1)-1))),'nearest_distance_quantiles':quant(d[np.arange(len(ids)),nn]),'mean_10nn_distance_quantiles':quant(knn),'nearest_has_shared_class_fraction':float(np.mean([bool(classes[id]&classes[ids[nn[i]]]) for i,id in enumerate(ids)])),'background_descriptor_NN_distance_mean':float(bg_nn.mean()),'background_descriptor_random_distance_mean':float(bg_rand.mean()),'FF_replay_all_5_pairs':True,'original_per_step_distances_saved':False})
    target=['scratches','rolled-in_scale','crazing'] if ds=='NEU-DET' else ['crease','waist_folding','punching_hole']
    # Canonical names, no manual AP-based example selection.
    target=[name for name in names if name.replace('-','_') in [t.replace('-','_') for t in target]]
    ffset=set(sels[(FF,1,5)]['cumulative_ids']);raset=set(sels[(RA,1,5)]['cumulative_ids'])
    for name in target:
        ci=names.index(name);ii=[pos[i] for i in sorted(ffset-raset) if ci in classes[i]]
        if not ii:continue
        anchor=max(ii,key=lambda i:(knn[i],ids[i]))
        same=[j for j,id in enumerate(ids) if j!=anchor and ci in classes[id]];diff=[j for j,id in enumerate(ids) if ci not in classes[id]]
        same_nn=min(same,key=lambda j:(d[anchor,j],ids[j]));diff_nn=min(diff,key=lambda j:(d[anchor,j],ids[j]))
        visual_specs.append((ds,name,[(items[ids[j]],labels[ids[j]],float(knn[j]),float(d[anchor,j]) if j!=anchor else 0) for j in [anchor,same_nn,diff_nn]]))
    for i,id in enumerate(ids):
        nearest_rows.append({'dataset':ds,'id':id,'nearest_id':ids[nn[i]],'nearest_1_minus_dot':float(d[i,nn[i]]),'mean_10nn_distance':float(knn[i]),'density_quintile':int(density_bin[i]+1),'cluster':int(clusters[i]),'nearest_shared_class':bool(classes[id]&classes[ids[nn[i]]]),'background_descriptor_distance':float(bg_nn[i]),'pair1_FF_selected_R5':id in ffset,'pair1_Random_selected_R5':id in raset})
    print('DONE',ds,'images',len(ids),'FF steps',sum(x['dataset']==ds for x in step_rows),flush=True)

writecsv('selection_composition_by_pair_round.csv',composition);writecsv('selected_bbox_geometry.csv',box_rows);writecsv('pool_classes.csv',pool_rows)
writecsv('density_selection.csv',density_rows);writecsv('cluster_selection.csv',cluster_rows);writecsv('FF_distance_reconstruction.csv',step_rows);writecsv('entropy_diagnostics.csv',entropy_rows);writecsv('train_image_diagnostics.csv',image_rows);writecsv('nearest_neighbors.csv',nearest_rows)
writejson('input_checks.json',checks);writejson('feature_summary.json',feature_summary)
comp_check=[]
for ds in cfg['datasets']:
    for m in METHODS:
        for name in posthoc['composition'][ds+'|'+m]:
            vals=[x['cumulative_images'] for x in composition if (x['dataset'],x['method'],x['round'],x['class'])==(ds,m,5,name)]
            old=posthoc['composition'][ds+'|'+m][name]['values']
            comp_check.append({'dataset':ds,'method':m,'class':name,'direct_GT_counts':vals,'old_report_counts':old,'exact_equal':vals==old})
writejson('composition_report_comparison.json',comp_check)

# Contact sheets are diagnostic plots of original train images with original GT.
for ds in cfg['datasets']:
    specs=[x for x in visual_specs if x[0]==ds];canvas=Image.new('RGB',(1050,320*len(specs)), 'white');draw=ImageDraw.Draw(canvas)
    for row,(_,name,triples) in enumerate(specs):
        for col,(it,boxes,kdist,dist) in enumerate(triples):
            ip=BASE/it['image']
            with Image.open(ip) as im:thumb=im.convert('RGB');thumb.thumbnail((338,248))
            x=col*350+(350-thumb.width)//2;y=row*320+65;canvas.paste(thumb,(x,y))
            title=['FF-only sparse anchor','same-class nearest','different-class nearest'][col]
            draw.text((col*350+5,row*320+3),name+' / '+title,fill='black')
            draw.text((col*350+5,row*320+20),it['id'][:24],fill='black')
            draw.text((col*350+5,row*320+37),f'10NN={kdist:.4f}; anchor d={dist:.4f}',fill='black')
            for ci,xc,yc,w,h in boxes:
                draw.rectangle((x+(xc-w/2)*thumb.width,y+(yc-h/2)*thumb.height,x+(xc+w/2)*thumb.width,y+(yc+h/2)*thumb.height),outline='red',width=2)
    canvas.save(OUT/f'figures/{ds}_train_neighbors.png')
writejson('visual_examples.json',[{'dataset':ds,'class':name,'items':[{'image':str(BASE/it['image']),'id':it['id'],'10nn':kd,'distance_from_anchor':dd} for it,bb,kd,dd in triples]} for ds,name,triples in visual_specs])
writejson('source_manifest.json',list(manifest.values()))
integrity={'all_recorded_sources_unchanged':all(sha(Path(p))==v['sha256'] for p,v in manifest.items()),'source_files':len(manifest),'git':{}}
for repo in [ROOT/'Defect_VLM_Project',PUB.parents[2]]:
    integrity['git'][str(repo)]={'HEAD':cmd(['git','-C',str(repo),'rev-parse','HEAD']),'status_after':cmd(['git','-C',str(repo),'status','--short'])}
writejson('integrity_after.json',integrity)
print('FINISHED',len(manifest),'sources; direct composition equal',all(x['exact_equal'] for x in comp_check),'integrity',integrity['all_recorded_sources_unchanged'],flush=True)
