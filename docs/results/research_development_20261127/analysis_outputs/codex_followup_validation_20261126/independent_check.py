"""Independent, frozen 8-patch localization check on component-disjoint Valid samples."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as t, InterpolationMode

from cpu_mask_and_regions import FrozenDino, load_json, read_weights, region_masks, sha256, unit
from cpu_patch_probe import local_contrast, separated_top

DATASETS = ("GC10-DET", "NEU-DET")
POLICY = {
    "split": "dev", "n_per_dataset": 60, "sample_seed": "20261126-group-valid-v1",
    "radii": [2, 4], "ring_min_count": 8, "top_k": 8, "min_chebyshev_distance": 2,
    "uniform_repetitions": 200, "bootstrap_repetitions": 10000, "bootstrap_seed": 20261126,
    "primary": "image-weighted top-8 patch area intersecting bbox union, contrast minus uniform",
    "positive_gate_pp": 5.0, "gate": "mean difference at least 5pp and percentile 95% lower bound above 0",
}


def write_once(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def priority(dataset, identifier):
    return hashlib.sha256(f"{POLICY['sample_seed']}:{dataset}:{identifier}".encode()).hexdigest()


def geometry(row):
    w, h = row["width"], row["height"]
    side = max(w, h)
    rw, rh = (max(1, (d * 518 + side // 2) // side) for d in (w, h))
    return {"width": w, "height": h, "resized_width": rw, "resized_height": rh,
            "left": (518-rw)//2, "top": (518-rh)//2}


def tensor_and_geometry(path, row, spec):
    g = geometry(row)
    with Image.open(path) as im:
        assert im.size == (g["width"], g["height"])
        pixels = t.pil_to_tensor(im.convert("RGB"))
    h, w = g["resized_height"], g["resized_width"]
    y, x = g["top"], g["left"]
    bg = torch.tensor(spec["padding_rgb"], dtype=torch.uint8)[:, None, None]
    canvas = bg.expand(3, 518, 518).clone()
    canvas[:, y:y+h, x:x+w] = t.resize(pixels, (h, w), InterpolationMode.BICUBIC, antialias=True)
    data = ((canvas.float()/255 - torch.tensor(spec["mean"])[:, None, None])
            / torch.tensor(spec["std"])[:, None, None]).numpy().tobytes()
    gy, gx = np.indices((37, 37))
    valid = (gy*14 >= y) & ((gy+1)*14 <= y+h) & (gx*14 >= x) & ((gx+1)*14 <= x+w)
    return data, valid


def draw(indexes, previous):
    all_selected = []
    fields = ("id", "component_id", "image", "image_sha", "width", "height")
    for ds, idx in indexes.items():
        historical = {r["id"] for r in previous if r["dataset"] == ds}
        train = {r["id"]: r for r in idx["train"]}
        old = {train[key]["component_id"] for key in historical}
        train_components = {r["component_id"] for r in idx["train"]}
        dev_components = {r["component_id"] for r in idx["dev"]}
        assert not train_components & dev_components
        eligible = sorted(idx["dev"], key=lambda r: priority(ds, r["id"]))
        used = set(old)
        selected = []
        for row in eligible:
            group = row["component_id"]
            if group in used:
                continue
            used.add(group)
            selected.append({"dataset": ds, **{f: row[f] for f in fields}})
            if len(selected) == POLICY["n_per_dataset"]:
                break
        assert len(selected) == POLICY["n_per_dataset"]
        all_selected += selected
    return all_selected


def summary(rows):
    output = {}
    rng = np.random.default_rng(POLICY["bootstrap_seed"])
    for ds in DATASETS:
        subset = [r for r in rows if r["dataset"] == ds]
        deltas = np.array([r["delta_pp"] for r in subset])
        boot = rng.choice(deltas, size=(POLICY["bootstrap_repetitions"], len(subset)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        classes = {}
        for name in sorted({name for r in subset for name in r["classes"]}):
            subgroup = [r["delta_pp"] for r in subset if name in r["classes"]]
            classes[name] = {"n": len(subgroup), "mean_delta_pp": float(np.mean(subgroup))}
        size_bands = {}
        for label, low, high in [("small_<10%", 0, .10), ("medium_10_to_30%", .10, .30), ("large_>=30%", .30, 1.01)]:
            group = [r["delta_pp"] for r in subset if low <= r["bbox_area_fraction"] < high]
            size_bands[label] = {"n": len(group), "mean_delta_pp": float(np.mean(group)) if group else None}
        output[ds] = {
            "n": len(subset), "contrast_percent": float(np.mean([r["contrast_percent"] for r in subset])),
            "uniform_percent": float(np.mean([r["uniform_percent"] for r in subset])),
            "mean_delta_pp": float(deltas.mean()), "ci95_pp": [float(lo), float(hi)],
            "better": int((deltas > 1e-10).sum()), "worse": int((deltas < -1e-10).sum()),
            "passes_location_gate": bool(deltas.mean() >= POLICY["positive_gate_pp"] and lo > 0),
            "class_descriptive": classes, "bbox_area_strata_descriptive": size_bands,
        }
    return output


def main(root, out):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    base = root / "research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04"
    sample = root / "analysis_outputs/codex_3070_20261122/followup_20261122/sample_before_inference.json"
    historical_code = root / "analysis_outputs/codex_followup_method_20261126/cpu_patch_probe.py"
    index_paths = {ds: base / "data" / ds / "index.json" for ds in DATASETS}
    idx = {ds: load_json(path) for ds, path in index_paths.items()}
    samples = draw(idx, load_json(sample))
    manifest = out / "independent_sample_seal.json"
    write_once(manifest, {"policy": POLICY, "sample": samples, "old_sample_sha": sha256(sample),
                          "frozen_ranker_sha": sha256(historical_code),
                          "indexes_sha": {ds: sha256(path) for ds, path in index_paths.items()},
                          "script_sha": sha256(Path(__file__))})
    sample_seal = sha256(manifest)
    spec = load_json(base / "config/FEATURE_SPEC.json")
    weights_path = base / "assets/dinov2-small/model.safetensors"
    assert sha256(weights_path) == spec["weight_sha"]
    m = FrozenDino(read_weights(weights_path))
    started = time.perf_counter()
    ranked = []
    for i, row in enumerate(load_json(manifest)["sample"], 1):
        path = base / row["image"]
        assert sha256(path) == row["image_sha"]
        image_data, valid = tensor_and_geometry(path, row, spec)
        z = unit(m(image_data)[1:]).reshape(37, 37, 384)
        eligible, scores = local_contrast(z, valid)
        order = np.lexsort((eligible, -scores))
        rng = np.random.default_rng(int(row["id"][:16], 16))
        ranked.append({"dataset":row["dataset"], "id":row["id"], "eligible_count":len(eligible),
                       "contrast":separated_top(eligible, order),
                       "uniform":[separated_top(eligible, rng.permutation(len(eligible)))
                                  for _ in range(POLICY["uniform_repetitions"])]})
        if i % 20 == 0:
            print(f"Independent images scored: {i}/{len(samples)} ({time.perf_counter()-started:.1f}s)", flush=True)
    seal = out / "independent_rankings_seal.json"
    write_once(seal, {"sample_sha": sample_seal, "weights_sha": spec["weight_sha"], "rows": ranked})
    sealed_hash = sha256(seal)
    del ranked

    # Label file access starts here, after both manifests are written.
    labels = {ds: {r["id"]: r for r in idx[ds]["dev"]} for ds in DATASETS}
    rows = []
    for r in load_json(seal)["rows"]:
        ds, image = r["dataset"], r["id"]
        row = labels[ds][image]
        box_file = base / row["label"]
        assert sha256(box_file) == row["label_sha"]
        keep, _, coverage, _ = region_masks(base, row, geometry(row))
        fraction = coverage.reshape(-1)
        pct_a = 100*float(fraction[r["contrast"]].mean())
        pct_b = 100*float(fraction[r["uniform"]].mean())
        classes = sorted({idx[ds]["names"][int(line.split()[0])] for line in box_file.read_text().splitlines() if line.strip()})
        rows.append({"dataset":ds, "id":image, "group":row["component_id"],
                     "classes":classes, "bbox_area_fraction":keep,
                     "contrast_percent":pct_a, "uniform_percent":pct_b, "delta_pp":pct_a-pct_b})
    assert sha256(seal) == sealed_hash and sha256(manifest) == sample_seal
    result = {"cpu_only":True, "sample_manifest_sha":sample_seal, "rankings_sha":sealed_hash,
              "summary":summary(rows), "rows":rows}
    write_once(out / "independent_results.json", result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
