from lab import *
from functools import lru_cache
import numpy as np
import cv2
import torch

def schedule(r0,first):
    rng=np.random.default_rng(20261126)
    steps=[]
    for block in range(8):
        for new in rng.permutation(first):
            draw=rng.choice(sorted(r0),4,replace=False).tolist()
            steps.append(dict(common=draw[:3],control=draw[3],new=str(new),flip=rng.integers(0,2,4).tolist()))
    return steps

def paired_update(ds,which,steps,root,weights,lookup):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    path=root/f"{which}.pt"
    if path.exists() and (root/f"{which}.json").exists():return
    torch.manual_seed(20261126)
    torch.use_deterministic_algorithms(True)
    model=YOLO(str(weights)).model.float().cpu()
    model.args=get_cfg(overrides={"epochs":40,"imgsz":640,"device":"cpu","task":"detect"})
    model.criterion=None
    model.train()
    for name,p in model.named_parameters():
        p.requires_grad_(".dfl." not in name)
    # Keep running statistics fixed so that the two branches compare weight updates.
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.0003,momentum=.9)
    @lru_cache(maxsize=170)
    def labeled(key):
        row=lookup[key]
        im=cv2.imread(str(BASE/row["image"]))
        h,w=im.shape[:2]
        scale=640/max(h,w)
        nw,nh=round(w*scale),round(h*scale)
        left,top=(640-nw)//2,(640-nh)//2
        canvas=np.full((640,640,3),114,np.uint8)
        canvas[top:top+nh,left:left+nw]=cv2.resize(im,(nw,nh))[:,:,::-1]
        labels=np.array([list(map(float,line.split())) for line in (BASE/row["label"]).read_text().splitlines() if line.strip()],np.float32).reshape(-1,5)
        labels[:,1]=(labels[:,1]*nw+left)/640
        labels[:,2]=(labels[:,2]*nh+top)/640
        labels[:,3:]*=np.array([nw,nh])/640
        return canvas,labels
    losses=[]
    begin=time.monotonic()
    for step in steps:
        batch_ids=step["common"]+[step["new" if which=="treated" else "control"]]
        imgs=[]; boxes=[]; batch_ix=[]
        for j,(key,flip) in enumerate(zip(batch_ids,step["flip"],strict=True)):
            im,labels=labeled(key)
            labels=labels.copy()
            if flip:
                im=im[:,::-1]
                labels[:,1]=1-labels[:,1]
            imgs.append(im)
            boxes.append(labels)
            batch_ix.extend([j]*len(labels))
        labels=torch.from_numpy(np.concatenate(boxes))
        batch=dict(img=torch.from_numpy(np.stack(imgs)).permute(0,3,1,2).contiguous().float()/255,
                   cls=labels[:,:1],bboxes=labels[:,1:],batch_idx=torch.tensor(batch_ix))
        optimizer.zero_grad(set_to_none=True)
        loss,parts=model(batch)
        loss=loss.sum()/len(batch_ids)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        optimizer.step()
        losses.append(float(loss.detach()))
    torch.save(model.state_dict(),path)
    save(root/f"{which}.json",dict(steps=len(steps),batch=4,losses=losses,sha=sha(path),start_sha=sha(weights),
                                   seconds=time.monotonic()-begin))
    print(ds,which,len(losses),round(time.monotonic()-begin),flush=True)

def infer(ds,which,pool,root,pt,lookup):
    from ultralytics import YOLO
    dest=root/f"{which}_predictions.json"
    if dest.exists():return
    model=YOLO(str(pt))
    if which!="r0":
        model.model.float().load_state_dict(torch.load(root/f"{which}.pt",weights_only=True,map_location="cpu"))
    pred={}
    for off in range(0,len(pool),4):
        keys=pool[off:off+4]
        images=[cv2.imread(str(BASE/lookup[k]["image"])) for k in keys]
        views={}
        for flipped in (False,True):
            inp=[cv2.flip(im,1) for im in images] if flipped else images
            outputs=model.predict(inp,imgsz=640,device=0,conf=.10,iou=.7,max_det=30,rect=False,verbose=False)
            view=[]
            for output in outputs:
                boxes=output.boxes
                arr=torch.cat([boxes.xyxyn,boxes.conf[:,None],boxes.cls[:,None]],1).cpu().numpy()
                if flipped:arr[:,[0,2]]=1-arr[:,[2,0]]
                view.append(arr.tolist())
            views["flip" if flipped else "original"]=view
        for j,k in enumerate(keys):pred[k]={view:v[j] for view,v in views.items()}
    save(dest,pred)
    print(ds,which,"predictions",len(pred),flush=True)

def main():
    start("probe")
    for ds in DS:
        root=HERE/"response"/ds
        root.mkdir(parents=True,exist_ok=True)
        index,lookup,r0=data_for(ds,1)
        first=read(PREV/"small_selection_ids.json")[f"{ds}_1_5"]["Representative"]
        steps=schedule(r0,first)
        pt=BASE/"runs/models"/f"{ds}_SHARED_R0_pair1_R0/train/weights/best.pt"
        assert sha(pt)==read(pt.parents[2]/"COMPLETE.json")["best_sha"]
        if not (root/"schedule.json").exists():
            save(root/"schedule.json",dict(first=first,r0=r0,steps=steps,source_sha=sha(pt)))
        pool=sorted(set(lookup)-set(r0)-set(first))
        for which in ("control","treated"):paired_update(ds,which,steps,root,pt,lookup)
        for which in ("r0","control","treated"):infer(ds,which,pool,root,pt,lookup)
if __name__=="__main__":main()
