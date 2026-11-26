"""Render the 60 original and masked pairs. Stream raw tensors in frozen order."""
from pathlib import Path
import sys, os, hashlib,json
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as F, InterpolationMode
torch.set_num_threads(2)
out=Path(__file__).resolve().parent
base=out.parents[2]/'research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04'
spec=json.loads((base/'config/FEATURE_SPEC.json').read_bytes())
for item in json.loads((out/'sample_before_inference.json').read_bytes()):
    image=base/item['image']; label=base/item['label']
    assert hashlib.sha256(image.read_bytes()).hexdigest()==item['image_sha'] and hashlib.sha256(label.read_bytes()).hexdigest()==item['label_sha']
    with Image.open(image) as im: raw=np.array(im.convert('RGB'))
    h,w=raw.shape[:2]; keep=np.zeros((h,w),bool)
    yy=(np.arange(h)+.5)/h; xx=(np.arange(w)+.5)/w
    for line in label.read_text().splitlines():
        if line.strip():
            _,x,y,bw,bh=map(float,line.split())
            keep |= (abs(yy-y)[:,None]<=bh/2)&(abs(xx-x)[None,:]<=bw/2)
    masked=raw.copy();masked[~keep]=spec['padding_rgb']
    sizes=[max(1,(v*518+max(w,h)//2)//max(w,h)) for v in [h,w]]
    top,left=[(518-v)//2 for v in sizes]
    for pixels in [raw,masked]:
        tensor=torch.from_numpy(pixels).permute(2,0,1).contiguous()
        canvas=torch.tensor(spec['padding_rgb'],dtype=torch.uint8)[:,None,None].expand(3,518,518).clone()
        canvas[:,top:top+sizes[0],left:left+sizes[1]]=F.resize(tensor,sizes,InterpolationMode.BICUBIC,antialias=True)
        data=((canvas.float()/255-torch.tensor(spec['mean'])[:,None,None])/torch.tensor(spec['std'])[:,None,None]).numpy().tobytes()
        sys.stdout.buffer.write(json.dumps([item['id'],float(keep.mean()),hashlib.sha256(data).hexdigest()]).encode()+b'\n')
        sys.stdout.buffer.write(data);sys.stdout.buffer.flush()

