import hashlib
import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = ROOT / "research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04"
DS = ("GC10-DET", "NEU-DET")
FF = "DINOv2_S14_F518_FF"
ENT = "Entropy_NCS_MEAN_V2"
METHODS = ("Random", FF, ENT)

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(path, data):
    temp = path.with_suffix(".tmp")
    assert not path.exists()
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")
    temp.rename(path)

def selections(ds, seed, method, rnd):
    return read(BASE / "state/selections" / ds / str(seed) / method / f"R{rnd}.json")

def subsets(ds):
    index = read(BASE / "data" / ds / "index.json")
    used = read(OUT.parent / "codex_followup_validation_20261126/independent_sample_seal.json")["sample"]
    ref = [row for row in used if row["dataset"] == ds]
    groups = {r["component_id"] for r in ref}
    assert len(ref) == len(groups) == 60
    assert not {r["component_id"] for r in index["train"]} & {r["component_id"] for r in index["dev"]}
    evaluate = []
    for row in sorted(index["dev"], key=lambda r: hashlib.sha256(("density-utility-v1"+r["id"]).encode()).hexdigest()):
        if row["component_id"] not in groups:
            groups.add(row["component_id"])
            evaluate.append(row)
    rows = {r["id"]:r for r in index["dev"]}
    return [rows[r["id"]] for r in ref], evaluate

def private_config(task):
    config = OUT / ("config_"+task)
    config.mkdir(exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(config), MPLCONFIGDIR=str(config),
                      YOLO_AUTOINSTALL="false", WANDB_MODE="disabled")
    from ultralytics.utils import SETTINGS_FILE, SETTINGS
    assert SETTINGS_FILE.resolve().is_relative_to(config)
    SETTINGS.update(dict(sync=False,wandb=False,mlflow=False,tensorboard=False,clearml=False,
                         runs_dir=str(config/"runs"),datasets_dir=str(config/"data"),weights_dir=str(config/"weights")))
