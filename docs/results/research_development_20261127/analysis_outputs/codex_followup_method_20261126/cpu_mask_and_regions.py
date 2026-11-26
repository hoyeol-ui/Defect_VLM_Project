"""CPU-only replay of the frozen 11/22 masking study and regional descriptors."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def load_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_weights(path):
    with path.open("rb") as stream:
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
        data = stream.read()
    return {
        key: torch.from_numpy(np.frombuffer(data, dtype="<f4", count=(hi - lo) // 4, offset=lo)
                              .reshape(entry["shape"]).copy())
        for key, entry in header.items() if key != "__metadata__"
        for lo, hi in [entry["data_offsets"]]
    }


class FrozenDino:
    def __init__(self, weights):
        self.weights = weights
        self.qkv = [
            tuple(torch.cat([weights[f"encoder.layer.{i}.attention.attention.{part}.{kind}"]
                             for part in ("query", "key", "value")])
                  for kind in ("weight", "bias"))
            for i in range(12)
        ]

    def affine(self, x, key):
        return F.linear(x, self.weights[f"{key}.weight"], self.weights[f"{key}.bias"])

    def norm(self, x, key):
        return F.layer_norm(x, (384,), self.weights[f"{key}.weight"],
                            self.weights[f"{key}.bias"], eps=1e-6)

    @torch.inference_mode()
    def __call__(self, data):
        x = torch.from_numpy(np.frombuffer(data, dtype="<f4").copy().reshape(1, 3, 518, 518))
        stem = "embeddings.patch_embeddings.projection"
        x = F.conv2d(x, self.weights[f"{stem}.weight"], self.weights[f"{stem}.bias"], stride=14)
        x = torch.cat([self.weights["embeddings.cls_token"], x.flatten(2).transpose(1, 2)], dim=1)
        x = x + self.weights["embeddings.position_embeddings"]
        for i, (weight, bias) in enumerate(self.qkv):
            layer = f"encoder.layer.{i}"
            packed = F.linear(self.norm(x, f"{layer}.norm1"), weight, bias)
            q, k, v = packed.reshape(1, 1370, 3, 6, 64).permute(2, 0, 3, 1, 4)
            att = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 1370, 384)
            x = x + self.affine(att, f"{layer}.attention.output.dense") * self.weights[f"{layer}.layer_scale1.lambda1"]
            hidden = F.gelu(self.affine(self.norm(x, f"{layer}.norm2"), f"{layer}.mlp.fc1"))
            x = x + self.affine(hidden, f"{layer}.mlp.fc2") * self.weights[f"{layer}.layer_scale2.lambda1"]
        return self.norm(x, "layernorm")[0].numpy().astype(np.float64)


def unit(values):
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    assert np.all(norms > 0)
    return values / norms


def read_tensor(stream, expected_id):
    entry = stream.readline()
    assert entry, f"Original CPU render worker stopped at {expected_id}"
    image_id, keep, expected_hash = json.loads(entry)
    assert image_id == expected_id
    size = 3 * 518 * 518 * 4
    tensor = stream.read(size)
    assert len(tensor) == size and hashlib.sha256(tensor).hexdigest() == expected_hash
    return keep, expected_hash, tensor


def region_masks(base, item, geometry):
    """Use GT only to measure a region in the fixed, retrospective sample."""
    with Image.open(base / item["image"]) as image:
        w, h = image.size
    assert (w, h) == (geometry["width"], geometry["height"])
    raw = np.zeros((h, w), dtype=bool)
    ys = (np.arange(h) + .5) / h
    xs = (np.arange(w) + .5) / w
    for line in (base / item["label"]).read_text().splitlines():
        if line.strip():
            _, x, y, bw, bh = map(float, line.split())
            raw |= (np.abs(ys - y)[:, None] <= bh / 2) & (np.abs(xs - x)[None, :] <= bw / 2)
    left, top = geometry["left"], geometry["top"]
    rw, rh = geometry["resized_width"], geometry["resized_height"]
    valid = np.zeros((518, 518), dtype=bool)
    valid[top:top + rh, left:left + rw] = True
    boxes = np.zeros_like(valid)
    resized = Image.fromarray(raw).resize((rw, rh), resample=Image.Resampling.NEAREST)
    boxes[top:top + rh, left:left + rw] = np.asarray(resized)

    def fraction(canvas):
        return canvas.reshape(37, 14, 37, 14).mean(axis=(1, 3))

    valid_cells = fraction(valid) == 1
    overlaps = fraction(boxes)
    expanded = F.max_pool2d(torch.from_numpy((overlaps > 0).astype(np.float32))[None, None],
                            kernel_size=3, stride=1, padding=1)[0, 0].numpy().astype(bool)
    return float(raw.mean()), valid_cells, overlaps, valid_cells & ~expanded


def rank(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    sorted_vals = values[order]
    groups = np.split(order, np.flatnonzero(np.diff(sorted_vals)) + 1)
    result = np.empty(len(values), dtype=float)
    start = 0
    for group in groups:
        result[group] = start + (len(group) - 1) / 2
        start += len(group)
    return result


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def compare_spaces(vectors, rows, threshold):
    eligible = [i for i, row in enumerate(rows) if row["regions"][threshold]["defect"] > 0
                and row["regions"][threshold]["background"] > 0]
    matrices = {}
    for name in ("cls", "background", "defect"):
        z = unit(np.stack([vectors[i][threshold][name] for i in eligible]))
        matrices[name] = 1 - z @ z.T
    a, b = np.triu_indices(len(eligible), 1)
    same_class = np.array([rows[eligible[i]]["category"] == rows[eligible[j]]["category"]
                           for i, j in zip(a, b)])
    results = {"images": len(eligible), "pairs": len(a), "same_target_class_pairs": int(same_class.sum())}
    neighbors = {}
    for name, matrix in matrices.items():
        distance = matrix.copy()
        np.fill_diagonal(distance, np.inf)
        neighbors[name] = [set(x) for x in np.argsort(distance, axis=1, kind="stable")[:, :5]]
    for first, second in (("cls", "background"), ("cls", "defect"), ("background", "defect")):
        x, y = matrices[first][a, b], matrices[second][a, b]
        jaccard = [len(i & j) / len(i | j) for i, j in zip(neighbors[first], neighbors[second])]
        results[f"{first}_{second}"] = {
            "spearman": spearman(x, y), "within_target_class_spearman": spearman(x[same_class], y[same_class]),
            "top5_mean_jaccard": float(np.mean(jaccard)),
        }
    return results


def summarize(rows, vectors):
    output = {}
    for ds in ("GC10-DET", "NEU-DET"):
        positions = [i for i, row in enumerate(rows) if row["dataset"] == ds]
        selected = [rows[i] for i in positions]
        output[ds] = {
            "n": len(selected),
            "replayed_original_ids": sum(r["original_id_match"] for r in selected),
            "replayed_masked_ids": sum(r["masked_id_match"] for r in selected),
            "neighbor_changed": sum(r["neighbor_changed"] for r in selected),
            "neighbor_with_target_original": sum(r["original_target"] for r in selected),
            "neighbor_with_target_masked": sum(r["masked_target"] for r in selected),
            "mask_distance_median": float(np.median([r["mask_distance"] for r in selected])),
            "mask_distance_max_abs_error": max(r["mask_distance_error"] for r in selected),
            "max_original_cache_cosine_distance": max(r["cache_distance"] for r in selected),
            "replaced_area_vs_mask_distance_rho": spearman([1 - r["original_keep"] for r in selected],
                                                          [r["mask_distance"] for r in selected]),
            "region_disagreement": {threshold: compare_spaces([vectors[i] for i in positions], selected, threshold)
                                    for threshold in ("0.10", "0.25", "0.50")},
        }
    return output


def main(root, out):
    start = time.perf_counter()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    source = root / "analysis_outputs/codex_3070_20261122/followup_20261122"
    base = root / "research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04"
    files = {key: source / name for key, name in {
        "frozen_sample": "sample_before_inference.json", "recorded_results": "mask_results.json",
        "original_render_code": "render_cpu.py", "original_inference_code": "paired_mask.py"}.items()}
    files["weights"] = base / "assets/dinov2-small/model.safetensors"
    files["feature_spec"] = base / "config/FEATURE_SPEC.json"
    hashes = {key: sha256(path) for key, path in files.items()}
    old = load_json(files["recorded_results"])
    assert old["sample_sha"] == hashes["frozen_sample"]
    assert old["weight_sha"] == hashes["weights"] == load_json(files["feature_spec"])["weight_sha"]
    model = FrozenDino(read_weights(files["weights"]))
    samples = load_json(files["frozen_sample"])
    assert len({item["id"] for item in samples}) == len(samples) == 60
    assert [s["id"] for s in samples] == [r["id"] for r in old["rows"]]
    runtime_site = Path(torch.__file__).parent.parent
    command = [sys.executable, "-B", "-c",
               "import sys,runpy;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')",
               str(runtime_site), str(files["original_render_code"])]
    rows, regional_vectors = [], []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as worker:
        datasets = {}
        for ds in ("GC10-DET", "NEU-DET"):
            feature = base / "runs/features" / ds
            for name in ("ids.json", "geometry.json", "features.npy"):
                hashes[f"{ds}/{name}"] = sha256(feature / name)
            ids = load_json(feature / "ids.json")
            index = load_json(base / "data" / ds / "index.json")
            datasets[ds] = (
                ids, {key: i for i, key in enumerate(ids)},
                {g["id"]: g for g in load_json(feature / "geometry.json")},
                unit(np.load(feature / "features.npy").astype(float)), index["names"],
                {r["id"]: r["label"] for r in index["train"]},
            )
        for item, saved in zip(samples, old["rows"]):
            key, ds, category = item["id"], item["dataset"], item["category"]
            ids, position, geom, features, names, labels = datasets[ds]
            assert sha256(base / item["image"]) == item["image_sha"]
            assert sha256(base / item["label"]) == item["label_sha"]
            keep, original_hash, original_data = read_tensor(worker.stdout, key)
            keep_masked, masked_hash, masked_data = read_tensor(worker.stdout, key)
            independently_kept, valid, overlap, background_mask = region_masks(base, item, geom[key])
            assert keep == keep_masked == independently_kept == saved["keep"]
            assert original_hash == geom[key]["tensor_sha"] and saved["original_tensor_exact"]
            assert original_hash != masked_hash
            original = model(original_data)
            masked = model(masked_data)
            a, b = unit(original[0]), unit(masked[0])
            scores_a, scores_b = features @ a, features @ b
            scores_a[position[key]] = scores_b[position[key]] = -np.inf
            id_a, id_b = ids[int(scores_a.argmax())], ids[int(scores_b.argmax())]
            class_id = names.index(category)

            def has_class(image_id):
                return any(int(line.split()[0]) == class_id
                           for line in (base / labels[image_id]).read_text().splitlines() if line.strip())

            target_a, target_b = has_class(id_a), has_class(id_b)
            mask_distance = 1 - float(a @ b)
            row = {
                "id": key, "dataset": ds, "category": category, "original_keep": keep,
                "original_tensor_sha": original_hash, "masked_tensor_sha": masked_hash,
                "cache_distance": 1 - float(a @ features[position[key]]),
                "mask_distance": mask_distance, "mask_distance_error": abs(mask_distance - saved["mask_drift"]),
                "original_neighbor": id_a, "masked_neighbor": id_b, "original_id_match": id_a == saved["original_nn"],
                "masked_id_match": id_b == saved["masked_nn"], "neighbor_changed": id_a != id_b,
                "original_target": target_a, "masked_target": target_b, "in_shared_r0": saved["r0_self_excluded"],
                "regions": {},
            }
            grid = unit(original[1:]).reshape(37, 37, 384)
            background = grid[background_mask].mean(axis=0)
            vectors = {}
            for threshold in ("0.10", "0.25", "0.50"):
                defect_mask = valid & (overlap >= float(threshold))
                vectors[threshold] = {"cls": a, "background": background,
                                      "defect": grid[defect_mask].mean(axis=0) if defect_mask.any() else None}
                row["regions"][threshold] = {"background": int(background_mask.sum()),
                                              "defect": int(defect_mask.sum())}
            rows.append(row)
            regional_vectors.append(vectors)
            if len(rows) % 10 == 0:
                print(f"CPU replay {len(rows)}/60, {time.perf_counter() - start:.1f}s", flush=True)
        assert worker.wait() == 0

    result = {"inputs_sha256": hashes, "cpu_only": True, "cpu_torch": torch.__version__,
              "elapsed_s": time.perf_counter() - start, "summary": summarize(rows, regional_vectors), "rows": rows}
    for key, path in files.items():
        assert sha256(path) == hashes[key], key
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
