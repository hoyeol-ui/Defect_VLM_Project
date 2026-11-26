"""Exploratory localization probe. Freeze scores before reading diagnostic boxes."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as transforms, InterpolationMode

from cpu_mask_and_regions import FrozenDino, load_json, read_weights, region_masks, sha256, unit


def render_image(path, g, spec):
    with Image.open(path) as image:
        pixels = transforms.pil_to_tensor(image.convert("RGB"))
    height, width = g["resized_height"], g["resized_width"]
    top, left = g["top"], g["left"]
    canvas = torch.tensor(spec["padding_rgb"], dtype=torch.uint8)[:, None, None].expand(3, 518, 518).clone()
    canvas[:, top:top + height, left:left + width] = transforms.resize(
        pixels, (height, width), InterpolationMode.BICUBIC, antialias=True)
    tensor = ((canvas.float() / 255 - torch.tensor(spec["mean"])[:, None, None])
              / torch.tensor(spec["std"])[:, None, None]).numpy().tobytes()
    assert hashlib.sha256(tensor).hexdigest() == g["tensor_sha"]
    gy, gx = np.indices((37, 37))
    valid = ((gy * 14 >= top) & ((gy + 1) * 14 <= top + height)
             & (gx * 14 >= left) & ((gx + 1) * 14 <= left + width))
    return tensor, valid


def local_contrast(grid, valid):
    gy, gx = np.where(valid)
    points = grid[valid]
    offset = np.maximum(np.abs(gy[:, None] - gy[None, :]), np.abs(gx[:, None] - gx[None, :]))
    eligible = np.ones(len(points), dtype=bool)
    scores = []
    for radius in (2, 4):
        ring = offset == radius
        eligible &= ring.sum(axis=1) >= 8
        distances = np.full(len(points), np.nan)
        usable = np.flatnonzero(ring.sum(axis=1) >= 8)
        centers = unit(np.stack([np.median(points[ring[index]], axis=0) for index in usable]))
        distances[usable] = 1 - np.einsum("nd,nd->n", points[usable], centers)
        scores.append(distances)
    assert eligible.sum() >= 8
    both = np.stack(scores)[:, eligible]
    center = np.median(both, axis=1, keepdims=True)
    mad = np.median(np.abs(both - center), axis=1, keepdims=True)
    robust = (both - center) / np.maximum(1.4826 * mad, 1e-6)
    return (37 * gy + gx)[eligible], robust.min(axis=0)


def separated_top(indices, ranking, count=8):
    chosen = []
    for j in ranking:
        candidate = int(indices[j])
        y, x = divmod(candidate, 37)
        if all(max(abs(y - c // 37), abs(x - c % 37)) > 1 for c in chosen):
            chosen.append(candidate)
        if len(chosen) == count:
            return chosen
    seen = set(chosen)
    chosen.extend(int(indices[j]) for j in ranking if int(indices[j]) not in seen)
    return chosen[:count]


def main(root, output):
    start = time.perf_counter()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    source = root / "analysis_outputs/codex_3070_20261122/followup_20261122"
    base = root / "research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04"
    samples_path = source / "sample_before_inference.json"
    # The scorer receives only an opaque image ID, pixel path/hash and preprocessing geometry.
    samples = [{"id": row["id"], "dataset": row["dataset"], "image": row["image"],
                "image_sha": row["image_sha"]} for row in load_json(samples_path)]
    spec = load_json(base / "config/FEATURE_SPEC.json")
    weights_path = base / "assets/dinov2-small/model.safetensors"
    assert sha256(weights_path) == spec["weight_sha"]
    model = FrozenDino(read_weights(weights_path))
    geometry = {ds: {row["id"]: row for row in load_json(base / "runs/features" / ds / "geometry.json")}
                for ds in ("GC10-DET", "NEU-DET")}
    policy = {"radii": [2, 4], "ring_min_count": 8, "top_k": 8, "min_chebyshev_distance": 2,
              "uniform_repetitions": 200, "uniform_seed_policy": "PCG64 seeded from first 16 ID hex digits"}
    ranked = []
    for index, item in enumerate(samples, 1):
        ds, key = item["dataset"], item["id"]
        image_path = base / item["image"]
        assert sha256(image_path) == item["image_sha"]
        tensor, valid = render_image(image_path, geometry[ds][key], spec)
        grid = unit(model(tensor)[1:]).reshape(37, 37, 384)
        eligible, score = local_contrast(grid, valid)
        order = np.lexsort((eligible, -score))
        rng = np.random.default_rng(int(key[:16], 16))
        ranked.append({"id": key, "dataset": ds, "eligible": eligible.tolist(), "scores": score.tolist(),
                       "candidate_top8": separated_top(eligible, order),
                       "uniform_top8": [separated_top(eligible, rng.permutation(len(eligible)))
                                        for _ in range(policy["uniform_repetitions"])]})
        if index % 15 == 0:
            print(f"Candidate scoring {index}/60, {time.perf_counter() - start:.1f}s", flush=True)
    seal_file = output / "patch_probe_sealed_rankings.json"
    with seal_file.open("x", encoding="utf-8") as stream:
        json.dump({"policy": policy, "weights_sha256": spec["weight_sha"], "rows": ranked}, stream,
                  separators=(",", ":"), allow_nan=False)
    seal = sha256(seal_file)

    # Retrospective evaluation begins after selection is sealed.
    annotations = {row["id"]: row for row in load_json(samples_path)}
    rows = []
    for ranking in load_json(seal_file)["rows"]:
        key, ds = ranking["id"], ranking["dataset"]
        item = annotations[key]
        assert sha256(base / item["label"]) == item["label_sha"]
        _, _, overlap, _ = region_masks(base, item, geometry[ds][key])
        fractions = overlap.reshape(-1)
        total = float(fractions.sum())
        candidate = fractions[ranking["candidate_top8"]]
        random = fractions[ranking["uniform_top8"]]
        proposed = float(candidate.mean())
        baseline = float(random.mean())
        rows.append({"id": key, "dataset": ds, "class": item["category"],
                     "candidate_bbox_patch_area_fraction": proposed, "uniform_bbox_patch_area_fraction": baseline,
                     "delta": proposed - baseline,
                     "candidate_bbox_coverage": float(candidate.sum() / total),
                     "uniform_bbox_coverage": float(random.sum(axis=1).mean() / total)})
    assert sha256(seal_file) == seal
    summary = {}
    for ds in ("GC10-DET", "NEU-DET"):
        subset = [row for row in rows if row["dataset"] == ds]
        d = np.array([row["delta"] for row in subset])
        summary[ds] = {"images": len(subset),
                       "candidate_area_percent": 100 * np.mean([r["candidate_bbox_patch_area_fraction"] for r in subset]),
                       "uniform_area_percent": 100 * np.mean([r["uniform_bbox_patch_area_fraction"] for r in subset]),
                       "median_delta_points": 100 * np.median(d),
                       "improved": int(np.sum(d > 1e-12)), "unchanged": int(np.sum(np.abs(d) <= 1e-12)),
                       "worse": int(np.sum(d < -1e-12)),
                       "candidate_coverage_percent": 100 * np.mean([r["candidate_bbox_coverage"] for r in subset]),
                       "uniform_coverage_percent": 100 * np.mean([r["uniform_bbox_coverage"] for r in subset]),
                       "class_mean_delta_points": {name: 100 * np.mean([r["delta"] for r in subset if r["class"] == name])
                                                   for name in sorted({r["class"] for r in subset})}}
    with (output / "patch_probe_evidence.json").open("x", encoding="utf-8") as stream:
        json.dump({"sealed_rankings_sha256": seal, "cpu_only": True, "summary": summary, "rows": rows}, stream,
                  indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
