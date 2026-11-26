from common import *
import sys
sys.path.insert(0,str(BASE))
from feature_functions import render
import torch
import numpy as np
from PIL import Image

if __name__=="__main__":
    torch.set_num_threads(2)
    spec=read(BASE/"config/FEATURE_SPEC.json")
    for ds in DS:
        target=OUT/("render_"+ds)
        target.mkdir(exist_ok=True)
        geometry={r["id"]:r for r in read(BASE/"runs/features"/ds/"geometry.json")}
        for r in read(BASE/"data"/ds/"index.json")["train"]:
            path=target/(r["id"]+".png")
            if path.exists(): continue
            t,g=render(BASE/r["image"])
            assert g["tensor_sha"]==geometry[r["id"]]["tensor_sha"],r["id"]
            pixels=((t*torch.tensor(spec["std"])[:,None,None]+torch.tensor(spec["mean"])[:,None,None])*255).round().byte()
            temp=path.with_suffix(".partial.png")
            Image.fromarray(pixels.permute(1,2,0).numpy()).save(temp,compress_level=1)
            temp.rename(path)
        print(ds,flush=True)
