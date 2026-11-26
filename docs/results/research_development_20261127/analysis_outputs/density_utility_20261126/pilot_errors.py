from common import *
from retrospective import measure
import cv2
import csv
import numpy as np

def main():
    private_config("pilot_eval")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    for path in sorted((OUT/"pilot").glob("*/*/result.json")):
        target=path.parent/"fixed_operating_point.json"
        if target.exists(): continue
        trial=read(path)
        ds=trial["dataset"]
        _,ev=subsets(ds)
        weights=Path(trial["path"])/"weights/last.pt"
        model=YOLO(str(weights))
        pred={}
        for off in range(0,len(ev),4):
            batch=ev[off:off+4]
            images=[cv2.imread(str(BASE/r["image"])) for r in batch]
            results=model.predict(images,imgsz=640,conf=.25,iou=.7,max_det=300,device=0,rect=False,verbose=False)
            for r,res in zip(batch,results,strict=True): pred[r["id"]]=res.boxes.data.cpu().tolist()
        rec,fp=measure(ev,pred)
        classes=read(BASE/"data"/ds/"index.json")["names"]
        per_class={}
        for c,name in enumerate(classes):
            hits=[hit for i,cl,sz,hit in rec if cl==c]
            per_class[name]=dict(boxes=len(hits),miss=len(hits)-sum(hits))
        save(target,dict(weight_sha256=sha(weights),images=len(ev),fp=fp,classes=per_class,predictions=pred))
        print(ds,trial["method"],trial["budget"],flush=True)
if __name__=="__main__": main()
