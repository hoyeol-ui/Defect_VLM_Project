from common import *
import csv
import shutil
import sys
import time
import gc

def stage(rows,dest):
    for field,folder in (("image","images"),("label","labels")):
        path=dest/folder
        path.mkdir(parents=True,exist_ok=True)
        for row in rows:
            src=BASE/row[field]
            dst=path/src.name
            if not dst.exists():
                if field=="image": os.link(src,dst)
                else: shutil.copyfile(src,dst)
            assert sha(dst)==row[field+"_sha"]

def main(which):
    private_config("pilot")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sets=read(OUT/"small_selection_ids.json")
    pilot=OUT/"pilot"
    pilot.mkdir(exist_ok=True)
    pretrained=pilot/"yolo26s.pt"
    if not pretrained.exists(): shutil.copyfile(BASE/"assets/yolo26s.pt",pretrained)
    assert sha(pretrained)==sha(BASE/"assets/yolo26s.pt")
    for ds in DS:
        index=read(BASE/"data"/ds/"index.json")
        train={r["id"]:r for r in index["train"]}
        r0=selections(ds,1,"SHARED_R0",0)["cumulative_ids"]
        shared=pilot/ds/"valid"
        stage(index["dev"],shared)
        jobs=[(q,m) for q in (5,10) for m in METHODS]+[(10,m) for m in ("Representative","NeighborhoodSilence")]
        if which=="patch": jobs=[(10,"PatchFF")]
        for q,m in jobs:
            cell=pilot/ds/f"{m}_{q}"
            cell.mkdir(exist_ok=True)
            if (cell/"result.json").exists(): continue
            selected=(read(OUT/f"patch_{ds}.json")["sets"]["1"][m] if which=="patch" else sets[f"{ds}_1_{q}"][m])
            assert len(set(selected))==q and set(selected).isdisjoint(r0)
            stage([train[k] for k in sorted(r0+selected)],cell/"train")
            yaml=cell/"data.yaml"
            yaml.write_text(json.dumps(dict(path=str(cell), train=str(cell/"train/images"),val=str(shared/"images"),names=index["names"])))
            args=dict(data=str(yaml),epochs=8,batch=8,imgsz=640,device=0,workers=0,amp=False,
                      optimizer="SGD",patience=200,nbs=64,cos_lr=True,close_mosaic=10,seed=2026102501,
                      lrf=.01,cache=False,deterministic=True,plots=False,save=True,val=True,
                      project=str(cell),name="fit",exist_ok=False,verbose=False)
            start=time.monotonic()
            model=YOLO(str(pretrained))
            model.train(**args)
            run=Path(model.trainer.save_dir)
            with (run/"results.csv").open() as stream:
                rows=[{k.strip():float(v) for k,v in r.items()} for r in csv.DictReader(stream)]
            assert len(rows)==8 and rows[-1]["epoch"]==8
            assert len(list((cell/"train/images").iterdir()))==len(r0)+q
            save(cell/"result.json",dict(method=m, dataset=ds, pair=1, selected=selected,budget=q,
                 cumulative=len(r0)+q,valid=len(index["dev"]),seconds=time.monotonic()-start,
                 final_ap=rows[-1]["metrics/mAP50-95(B)"],final_ap50=rows[-1]["metrics/mAP50(B)"],
                 csv_sha=sha(run/"results.csv"),pretrain_sha=sha(pretrained),path=str(run),settings=args))
            del model
            gc.collect()
            torch.cuda.empty_cache()
            print("COMPLETED",ds,m,q,flush=True)

if __name__=="__main__": main(sys.argv[1])
