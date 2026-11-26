"""Audit the archived records and replay the original FF at matched budgets."""
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)


def check_old(root, base):
    paper = root / "analysis_outputs/codex_followup_method_20261126"
    old = root / "analysis_outputs/codex_3070_20261122/followup_20261122"
    recorded = read(old / "mask_results.json")
    samples = read(old / "sample_before_inference.json")
    saved = read(paper / "cpu_evidence.json")
    ranked = read(paper / "patch_probe_sealed_rankings.json")
    probe = read(paper / "patch_probe_evidence.json")
    assert sha(old / "sample_before_inference.json") == recorded["sample_sha"] == saved["inputs_sha256"]["frozen_sample"]
    assert sha(old / "mask_results.json") == saved["inputs_sha256"]["recorded_results"]
    for name, kind in (("paired_mask.py", "original_inference_code"), ("render_cpu.py", "original_render_code")):
        assert sha(old / name) == saved["inputs_sha256"][kind]
        ast.parse((old / name).read_text(encoding="utf-8"))
    for name in ("cpu_patch_probe.py", "cpu_mask_and_regions.py"):
        ast.parse((paper / name).read_text(encoding="utf-8"))
    assert sha(paper / "patch_probe_sealed_rankings.json") == probe["sealed_rankings_sha256"]
    for prior, actual in zip(recorded["rows"], saved["rows"], strict=True):
        assert prior["id"] == actual["id"]
        assert (prior["original_nn"], prior["masked_nn"]) == (actual["original_neighbor"], actual["masked_neighbor"])
    check_rows = {}
    for sample, rank, expected in zip(samples, ranked["rows"], probe["rows"], strict=True):
        assert sample["id"] == rank["id"] == expected["id"]
        assert sha(base / sample["label"]) == sample["label_sha"]
        with Image.open(base / sample["image"]) as im:
            w, h = im.size
        xs, ys = (np.arange(w)+.5)/w, (np.arange(h)+.5)/h
        mask = np.zeros((h, w), dtype=bool)
        for line in (base / sample["label"]).read_text().splitlines():
            if line.strip():
                _, x, y, a, b = map(float, line.split())
                mask |= (abs(ys-y)[:, None] <= b/2) & (abs(xs-x)[None, :] <= a/2)
        side = max(w, h)
        rw, rh = (max(1, (val*518+side//2)//side) for val in (w, h))
        x, y = (518-rw)//2, (518-rh)//2
        box = np.zeros((518, 518), dtype=bool)
        box[y:y+rh, x:x+rw] = np.asarray(Image.fromarray(mask).resize((rw,rh), Image.Resampling.NEAREST))
        fractions = box.reshape(37,14,37,14).mean(axis=(1,3)).reshape(-1)
        a, b = float(fractions[rank["candidate_top8"]].mean()), float(fractions[rank["uniform_top8"]].mean())
        assert a == expected["candidate_bbox_patch_area_fraction"]
        assert b == expected["uniform_bbox_patch_area_fraction"]
        check_rows.setdefault(sample["dataset"], []).append((a,b))
    return {"nearest_neighbor_ids_matched": 2*len(samples), "patch_overlap_rows_recomputed": len(samples),
            "old_patch_delta_pp": {ds: 100*float(np.diff(np.mean(vals, axis=0))[0])*-1
                                   for ds, vals in check_rows.items()}}


def selector(path):
    source = path.read_text(encoding="utf-8")
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "farthest")

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    namespace = {"np": np, "require": require}
    exec(compile(ast.Module(body=[node],type_ignores=[]), str(path), "exec"),namespace)
    return namespace["farthest"]


def verify_ff(base):
    code = base / "selection_functions.py"
    farthest = selector(code)
    matched = []
    n_old = 0
    for ds in ("GC10-DET","NEU-DET"):
        d = base / "runs/features" / ds
        ids = read(d / "ids.json")
        feats = np.load(d / "features.npy")
        for seed in range(1, 6):
            selection = base / "state/selections" / ds / str(seed)
            r0 = read(selection / "SHARED_R0/R0.json")["cumulative_ids"]

            def rounds(size, total):
                labeled = r0.copy()
                collected = []
                for step in range(0, total, size):
                    selected = farthest(ids, feats, labeled, min(size,total-step))
                    collected.extend(selected)
                    labeled.extend(selected)
                assert len(set(collected)) == len(collected) and not set(collected) & set(r0)
                return collected

            large = rounds(80,80)
            assert large == rounds(10,80) == rounds(5,80)
            labeled = r0.copy()
            archived = []
            for nr in range(1,6):
                ref = read(selection / "DINOv2_S14_F518_FF" / f"R{nr}.json")
                stored = ref["selected_ids"]
                assert stored == farthest(ids, feats, labeled, len(stored)), (ds, seed, nr)
                archived.extend(stored)
                labeled += stored
                n_old += len(stored)
            assert archived[:80] == large, (ds, seed)
            matched.append({"dataset":ds,"seed_pair":seed, "samples":80, "ordered_ids":large})
    return {"source_selector_sha256":sha(code),"matched_80_image_trajectories":len(matched),
            "archived_new_selections_replayed":n_old,"matched":matched}


def symmetric_chamfer(A, B):
    d = 1 - A@B.T
    return .5*(np.min(d,axis=1).mean() + np.min(d,axis=0).mean())


def counterexample():
    common = np.eye(9)[2:]
    def set_at(degree):
        rad = math.radians(degree)
        v = [math.cos(rad), math.sin(rad)] + [0]*7
        return np.vstack([v,common])
    A,B,C = [set_at(theta) for theta in (-45,0,45)]
    ab,bc,ac = symmetric_chamfer(A,B),symmetric_chamfer(B,C),symmetric_chamfer(A,C)
    assert ac > ab+bc and min(map(len,(A,B,C))) == 8
    return {"construction":"Seven common mutually orthogonal unit vectors, orthogonal to a plane. The eighth vector lies at -45/0/+45 degrees.",
            "d(A,B)":ab,"d(B,C)":bc,"d(A,C)":ac,"triangle_inequality":False}


if __name__=="__main__":
    root, out = map(Path,sys.argv[1:3])
    base = root/"research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04"
    result = {"existing_evidence":check_old(root,base),"distance":counterexample(),"ff":verify_ff(base)}
    write(out/"archive_prefix_and_distance.json",result)
    print(json.dumps({**result, "ff":{k:v for k,v in result["ff"].items() if k!="matched"}},indent=2))
