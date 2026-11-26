from pathlib import Path
import sys
import os
import json
import time
import csv

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"density_utility_20261126"
sys.path.insert(0,str(PREV))
from common import BASE, DS, FF, ENT, read, save, sha, selections, subsets

def start(task):
    config=HERE/"config"/task
    config.mkdir(parents=True,exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(config), MPLCONFIGDIR=str(config), YOLO_AUTOINSTALL="false",
                      WANDB_MODE="disabled",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from ultralytics.utils import SETTINGS, SETTINGS_FILE
    assert SETTINGS_FILE.resolve().is_relative_to(config)
    SETTINGS.update(dict(sync=False,wandb=False,mlflow=False,clearml=False,tensorboard=False,
                         datasets_dir=str(config/"data"),weights_dir=str(config/"weights"),runs_dir=str(config/"runs")))
    import torch
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def data_for(ds,seed):
    index=read(BASE/"data"/ds/"index.json")
    return index,{r["id"]:r for r in index["train"]},selections(ds,seed,"SHARED_R0",0)["cumulative_ids"]

def ten(ds,seed,method):
    if method=="PatchFF":return read(PREV/f"patch_{ds}.json")["sets"][str(seed)][method]
    if method=="Hybrid":return read(HERE/f"variants_{ds}.json")["sets"][str(seed)]["CLS_metric_patch"]
    if method in ("Raw_set","Soft_set","Full_set"):return read(HERE/f"variants_{ds}.json")["sets"][str(seed)][method]
    return read(PREV/"small_selection_ids.json")[f"{ds}_{seed}_10"][method]

def fit(track,ds,seed,method,chosen,epochs):
    import gc
    import torch
    from ultralytics import YOLO
    from pilot import stage
    cell=HERE/"runs"/track/ds/f"seed{seed}"/method
    cell.mkdir(parents=True,exist_ok=True)
    dest=cell/"result.json"
    if dest.exists():
        rec=read(dest)
        assert rec["selected"]==chosen and rec["epochs"]==epochs
        return rec
    index,lookup,r0=data_for(ds,seed)
    assert len(chosen)==len(set(chosen))==10 and not set(chosen)&set(r0)
    stage([lookup[k] for k in sorted(r0+chosen)],cell/"train")
    valid=HERE/"valid"/ds
    stage(index["dev"],valid)
    yaml=cell/"data.yaml"
    yaml.write_text(json.dumps(dict(path=str(cell),train=str(cell/"train/images"),val=str(valid/"images"),names=index["names"])))
    pt=BASE/"assets/yolo26s.pt"
    assert sha(pt)==read(PREV/"pilot"/ds/"PatchFF_10/result.json")["pretrain_sha"]
    args=dict(data=str(yaml),epochs=epochs,batch=8,imgsz=640,device=0,workers=0,amp=False,
              optimizer="SGD",patience=epochs+5,nbs=64,cos_lr=True,close_mosaic=10,seed=2026102500+seed,
              lrf=.01,cache="ram",deterministic=True,plots=False,save=True,val=True,
              project=str(cell),name="fit",exist_ok=False,verbose=False)
    milestones=sorted({1,5,8,epochs,*range(10,epochs+1,5 if epochs<=50 else 10)})
    def validation(t):
        t.args.val=(t.epoch+1 in milestones)
    model=YOLO(str(pt))
    model.add_callback("on_train_epoch_end",validation)
    begin=time.monotonic()
    model.train(**args)
    run=Path(model.trainer.save_dir)
    with (run/"results.csv").open() as f:
        rows=[{k.strip():float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    assert len(rows)==epochs and rows[-1]["epoch"]==epochs
    curve={str(int(r["epoch"])):100*r["metrics/mAP50-95(B)"] for r in rows if r["epoch"] in milestones}
    out=dict(track=track,dataset=ds,seed=seed,method=method,epochs=epochs,selected=chosen,cumulative=len(r0)+10,
             seconds=time.monotonic()-begin,curve=curve,final_ap=curve[str(epochs)],path=str(run),args=args,
             weights_sha=sha(run/"weights/last.pt"),source_sha=sha(pt))
    save(dest,out)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("COMPLETED",track,ds,seed,method,out["final_ap"],round(out["seconds"]),flush=True)
    return out

def historical():
    result={}
    for ds in DS:
        result[ds]={}
        for method in ("Random",ENT,FF,"PatchFF"):
            r=read(PREV/"pilot"/ds/(method+"_10")/"result.json")
            with (Path(r["path"])/"results.csv").open() as f:
                result[ds][method]={"seconds":r["seconds"],"mAP_by_epoch":[100*float(v["metrics/mAP50-95(B)"]) for v in csv.DictReader(f)]}
    if not (HERE/"historical8.json").exists():save(HERE/"historical8.json",result)

def main():
    start("fit")
    historical()
    for seed in (1,2):
        for ds in DS:
            for method in ("PatchFF",FF,"Random",ENT):
                fit("A30",ds,seed,method,ten(ds,seed,method),30)

if __name__=="__main__":main()
