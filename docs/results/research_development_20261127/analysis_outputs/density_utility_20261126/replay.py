from common import *
import numpy as np
import cv2

def main():
    private_config("replay")
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dest = OUT/"predictions"
    dest.mkdir(exist_ok=True)
    for method in ("SHARED_R0", *METHODS):
        rnd = int(method != "SHARED_R0")
        for ds in DS:
            ref, evaluate = subsets(ds)
            rows = evaluate if rnd else ref+evaluate
            for seed in range(1,6):
                name = f"{ds}_{method}_pair{seed}_R{rnd}"
                target = dest / (name+".json")
                if target.exists(): continue
                run = BASE/"runs/models"/name
                weights = run/"train/weights/best.pt"
                digest = sha(weights)
                assert digest == read(run/"COMPLETE.json")["best_sha"]
                assert set(read(run/"loader_ids.json")["train"]) == set(selections(ds,seed,method,rnd)["cumulative_ids"])
                model = YOLO(str(weights))
                predictions = {}
                for start in range(0,len(rows),4):
                    batch = rows[start:start+4]
                    images = [cv2.imread(str(BASE/r["image"])) for r in batch]
                    results = model.predict(images, imgsz=640, conf=.25, iou=.7, max_det=300,
                                            device=0, half=False, rect=False, verbose=False, save=False)
                    for row, result in zip(batch,results,strict=True):
                        assert result.orig_shape == (row["height"],row["width"])
                        predictions[row["id"]] = result.boxes.data.cpu().tolist()
                save(target, dict(weight_sha256=digest, predictions=predictions))
                print(name,len(predictions),flush=True)

if __name__ == "__main__": main()
