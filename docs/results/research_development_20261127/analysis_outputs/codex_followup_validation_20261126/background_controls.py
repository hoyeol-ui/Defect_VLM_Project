"""Factorial CPU probe of edit area, edge taper and donor texture on fixed Valid images."""
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from cpu_mask_and_regions import FrozenDino, load_json, read_weights, sha256, unit
from independent_check import geometry, tensor_and_geometry, write_once

DATASETS = ("GC10-DET", "NEU-DET")
AREAS = (.10, .50)
EDGES = ("hard", "feather")
TEXTURES = ("coherent", "shuffled")
N = 12
MIX = .40


def dilate(mask, thickness):
    x = torch.from_numpy(mask.astype(np.float32))[None, None]
    return torch.nn.functional.max_pool2d(x, 2*thickness+1, stride=1, padding=thickness)[0,0].numpy() > 0


def annotations(base, row, g):
    label = base / row["label"]
    assert sha256(label) == row["label_sha"]
    w,h = g["width"],g["height"]
    ys, xs = (np.arange(h)+.5)/h, (np.arange(w)+.5)/w
    raw = np.zeros((h,w),dtype=bool)
    for line in label.read_text().splitlines():
        if line.strip():
            _,x,y,bw,bh = map(float,line.split())
            raw |= (abs(ys-y)[:,None] <= bh/2) & (abs(xs-x)[None,:] <= bw/2)
    p,q = g["top"],g["left"]
    rw,rh = g["resized_width"],g["resized_height"]
    valid = np.zeros((518,518),dtype=bool)
    valid[p:p+rh,q:q+rw] = True
    box = np.zeros_like(valid)
    box[p:p+rh,q:q+rw] = np.asarray(Image.fromarray(raw).resize((rw,rh),Image.Resampling.NEAREST))
    return box, valid & ~dilate(box,14)


def donor_patch(pixels, clean):
    # Pick an intact region of the same image, wholly outside GT and the guard band.
    sz=32
    totals = np.pad(clean.astype(int),((1,0),(1,0))).cumsum(axis=0).cumsum(axis=1)
    sums = totals[sz:,sz:]-totals[:-sz,sz:]-totals[sz:,:-sz]+totals[:-sz,:-sz]
    points = np.argwhere(sums[::16,::16] == sz*sz)*16
    if not len(points):
        return None
    target=pixels[clean].mean(axis=0)
    y,x = min((tuple(p) for p in points), key=lambda p: np.linalg.norm(
        pixels[p[0]:p[0]+sz,p[1]:p[1]+sz].mean(axis=(0,1))-target))
    return (int(y),int(x),sz)


def supports(mask):
    yy,xx=np.indices(mask.shape)
    available=np.flatnonzero(mask)
    order=np.lexsort((available,((yy-258.5)**2+(xx-258.5)**2).reshape(-1)[available]))
    eligible=available[order]
    result={}
    for fraction in AREAS:
        fixed=np.zeros(mask.size,dtype=bool)
        fixed[eligible[:round(fraction*len(eligible))]]=True
        result[fraction]=fixed.reshape(mask.shape)
    return result


def mix_layers(support):
    current=support.copy()
    levels=np.zeros(support.shape,dtype=float)
    for _ in range(6):
        levels += current
        current &= ~dilate(~current,1)
    ramp=levels[support]/6
    if len(ramp) == 0 or ramp.mean() < MIX:
        return None
    return {"hard":np.full(len(ramp),MIX),"feather":ramp*(MIX/ramp.mean())}


def vector_bytes(pixels, spec):
    x = pixels.transpose(2,0,1).astype(np.float32)
    return ((x/255-np.asarray(spec["mean"],np.float32)[:,None,None]) /
            np.asarray(spec["std"],np.float32)[:,None,None]).tobytes()


def pixels_from_tensor(data, spec):
    a=np.frombuffer(data,dtype="<f4").reshape(3,518,518)
    mean=np.asarray(spec["mean"])[:,None,None]
    std=np.asarray(spec["std"])[:,None,None]
    return np.clip(np.rint((a*std+mean)*255),0,255).astype(np.uint8).transpose(1,2,0)


def main(root,out):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    base=root/"research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04"
    spec=load_json(base/"config/FEATURE_SPEC.json")
    weights=base/"assets/dinov2-small/model.safetensors"
    holdout=out/"independent_sample_seal.json"
    sample=load_json(holdout)["sample"]
    indexes={ds:{r["id"]:r for r in load_json(base/"data"/ds/"index.json")["dev"]} for ds in DATASETS}
    manifest=out/"background_control_seal.json"
    inventory=[]
    for ds in DATASETS:
        n=0
        for item in (x for x in sample if x["dataset"]==ds):
            row = indexes[ds][item["id"]]
            g = geometry(item)
            box, clean=annotations(base,row,g)
            data,_ = tensor_and_geometry(base/item["image"],item,spec)
            pixels=pixels_from_tensor(data,spec)
            donor=donor_patch(pixels,clean)
            if donor is None or not all(mix_layers(s) is not None for s in supports(clean).values()):
                continue
            inventory.append({"dataset":ds,"id":item["id"],"donor_y_x_size":donor,
                              "clean_pixels":int(clean.sum()),"bbox_pixels":int(box.sum())})
            n+=1
            if n==N:
                break
        assert n==N
    write_once(manifest,{"source_sample_sha":sha256(holdout),"controls":inventory,
                         "seed_policy":"first eligible images from the independent Valid order, no scores used",
                         "area_fractions":AREAS,"edge_profiles":EDGES,"donor_texture":TEXTURES,
                         "target_mix_mean":MIX,"bbox_guard_pixels_F518":14})
    assert sha256(weights)==spec["weight_sha"]
    model=FrozenDino(read_weights(weights))
    rows=[]
    start=time.perf_counter()
    for i, spec_row in enumerate(load_json(manifest)["controls"],1):
        ds, key=spec_row["dataset"],spec_row["id"]
        row=indexes[ds][key]
        path=base/row["image"]
        assert sha256(path) == row["image_sha"]
        g=geometry(row)
        box, clean=annotations(base,row,g)
        data,_=tensor_and_geometry(path,row,spec)
        original=unit(model(data)[0])
        pixels=pixels_from_tensor(data,spec)
        y,x,sz=spec_row["donor_y_x_size"]
        raw=pixels[y:y+sz,x:x+sz]
        assert clean[y:y+sz,x:x+sz].all()
        tile=np.pad(raw,((0,518-sz),(0,518-sz),(0,0)),mode="reflect")
        detail=[]
        for frac,support in supports(clean).items():
            assert not (support & box).any()
            blends=mix_layers(support)
            donor=tile[support].astype(float)
            rng=np.random.default_rng(int(key[:16],16)+int(frac*100))
            donors={"coherent":donor,"shuffled":donor[rng.permutation(len(donor))]}
            colors=pixels[support].astype(float)
            for edge, tex in product(EDGES,TEXTURES):
                edited=pixels.copy()
                alpha=blends[edge][:,None]
                assert abs(alpha.mean()-MIX)<1e-12
                edited[support]=np.rint(colors*(1-alpha)+donors[tex]*alpha).astype(np.uint8)
                assert np.array_equal(edited[~support],pixels[~support])
                feature=unit(model(vector_bytes(edited,spec))[0])
                detail.append({"area":frac,"edge":edge,"texture":tex,"cosine_change":max(0,1-float(original@feature)),
                               "support_pixels":int(support.sum()),"mix_mean":float(alpha.mean()),
                               "mean_abs_pixel_change":float(np.abs(edited[support].astype(float)-colors).mean())})
        rows.append({"id":key,"dataset":ds,"cells":detail})
        if i%4==0:
            print(f"Background controls {i}/{len(inventory)} ({time.perf_counter()-start:.1f}s)",flush=True)

    summary={}
    for ds in DATASETS:
        per=[]
        for row in (r for r in rows if r["dataset"]==ds):
            c=row["cells"]
            def contrast(key,a,b):
                A=[z["cosine_change"] for z in c if z[key]==a]
                B=[z["cosine_change"] for z in c if z[key]==b]
                return float(np.mean(A)-np.mean(B))
            per.append({
                "area_50_minus_10":contrast("area",.50,.10),
                "edge_hard_minus_feather":contrast("edge","hard","feather"),
                "donor_coherent_minus_shuffled":contrast("texture","coherent","shuffled"),
            })
        summary[ds]={"n":len(per),"mean_contrasts":{k:float(np.mean([r[k] for r in per])) for k in per[0]},
                     "positive_by_image":{k:sum(r[k]>0 for r in per) for k in per[0]}}
    write_once(out/"background_control_results.json",{"summary":summary,"rows":rows,"cpu_only":True,
               "scope":"Fixed small independent Valid subset. Texture manipulation modifies spatial layout of the donor pixels, not natural-material identity. Area changes spatial support as well.",
               "manifest_sha":sha256(manifest)})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
