"""Use the local frozen DINOv2 model for the small within-image intervention."""
import os, sys, subprocess,json,hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME=str(out/'hf_cache'),TORCH_HOME=str(out/'torch_cache'),CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import numpy as np
import torch
from transformers import Dinov2Model
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=out.parents[2];base=root/'research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04'
spec=read(base/'config/FEATURE_SPEC.json'); assets=base/'assets/dinov2-small';assert sha(assets/'model.safetensors')==spec['weight_sha']
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(0.19);torch.set_num_threads(2)
gpu0=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
model=Dinov2Model.from_pretrained(str(assets),local_files_only=True,attn_implementation='eager').eval().float().cuda();model.requires_grad_(False)
samples=read(out/'sample_before_inference.json')
def wsl(p):return '/mnt/'+p.drive[0].lower()+p.as_posix()[2:]
worker=subprocess.Popen(['wsl.exe','-d','Ubuntu-24.04','--exec','env','CUDA_VISIBLE_DEVICES=-1','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=2','/usr/bin/python3','-B','-c','import runpy,sys;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2],run_name="__main__")',wsl(root/'research_extensions/f518_preprocess_cpu_diagnosis_20261016_01/linux_site'),wsl(out/'render_cpu.py')],stdout=subprocess.PIPE)
res=[]; max_vram_delta=0
try:
 for ds in ['GC10-DET','NEU-DET']:
    fp=base/'runs/features'/ds;ids=read(fp/'ids.json');geo={x['id']:x for x in read(fp/'geometry.json')};z=np.load(fp/'features.npy').astype(float);z/=np.linalg.norm(z,axis=1,keepdims=True);pos={x:i for i,x in enumerate(ids)}
    common=read(base/'state/selections'/ds/'1/SHARED_R0/R0.json')['cumulative_ids']
    idx=read(base/'data'/ds/'index.json'); labs={x['id']:{int(line.split()[0]) for line in (base/x['label']).read_text().splitlines() if line.strip()} for x in idx['train']}
    for item in [s for s in samples if s['dataset']==ds]:
        id=item['id'];r0=[pos[x] for x in common if x!=id];vec=[];tensor_match=False
        for run in range(2):
            header=worker.stdout.readline()
            if not header:raise RuntimeError('render worker stopped, exit '+str(worker.poll()))
            sid,keep,hsh=json.loads(header);assert sid==id
            if run==0:tensor_match=hsh==geo[id]['tensor_sha']
            n=3*518*518*4;raw=worker.stdout.read(n);assert len(raw)==n and hashlib.sha256(raw).hexdigest()==hsh
            tensor=torch.from_numpy(np.frombuffer(raw,dtype='<f4').copy().reshape(1,3,518,518))
            with torch.inference_mode():
                pooled=model(pixel_values=tensor.cuda()).pooler_output
                v=torch.nn.functional.normalize(pooled,dim=1).cpu().numpy()[0].astype(float);v/=np.linalg.norm(v);vec.append(v)
        a,b=vec; s,t=(z@v for v in vec);s[pos[id]]=t[pos[id]]=-np.inf;i,j=int(s.argmax()),int(t.argmax()); ci=idx['names'].index(item['category'])
        res.append(dict(dataset=ds,category=item['category'],id=id,keep=keep,original_tensor_exact=tensor_match,cache_drift=1-float(a@z[pos[id]]),mask_drift=1-float(a@b),cache_max_component_error=float(abs(a-z[pos[id]]).max()),original_nn=ids[i],masked_nn=ids[j],nn_same_id=i==j,original_nn_class=ci in labs[ids[i]],masked_nn_class=ci in labs[ids[j]],r0_self_excluded=id in common,original_r0=1-float(s[r0].max()),masked_r0=1-float(t[r0].max())))
        if len(res)%10==0:
            used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())-gpu0
            max_vram_delta=max(used,max_vram_delta);assert used<2048 and torch.cuda.max_memory_reserved()<2*1024**3;print('paired images',len(res),'GPU delta MiB',used,flush=True)
 assert worker.wait()==0 and len(res)==60
finally:
 if worker.poll() is None:worker.kill();worker.wait()
(out/'mask_results.json').write_text(json.dumps(dict(sample_sha=sha(out/'sample_before_inference.json'),weight_sha=spec['weight_sha'],peak_reserved_bytes=torch.cuda.max_memory_reserved(),max_observed_device_used_increment_MiB=max_vram_delta,rows=res),indent=2),encoding='utf-8')

