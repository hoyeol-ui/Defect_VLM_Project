"""Bounded original-detector smoke run, with isolated data, artifact and settings paths."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(path, result):
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def setup(base, probe):
    assets = probe / "assets"
    ds = probe / "dataset"
    weights = assets / "yolo26s.pt"
    if (probe / "PREPARED.json").exists():
        assert sha(weights) == read(probe/"PREPARED.json")["model_sha"]
        return weights, ds / "data.yaml"
    assets.mkdir(exist_ok=False)
    shutil.copyfile(base/"assets/yolo26s.pt",weights)
    model_hash = sha(weights)
    assert model_hash == sha(base/"assets/yolo26s.pt")
    source = read(base/"data/GC10-DET/index.json")
    r0 = read(base/"state/selections/GC10-DET/1/SHARED_R0/R0.json")["cumulative_ids"]
    initial = {x["id"]:x for x in source["train"]}
    for fold, rows in (("train",[initial[x] for x in r0]),("val",source["dev"])):
        for kind in ("images","labels"):
            (ds/kind/fold).mkdir(parents=True)
        for row in rows:
            for key, sub in (("image","images"),("label","labels")):
                path = base/row[key]
                dst = ds/sub/fold/path.name
                shutil.copyfile(path,dst)
                assert sha(dst) == row[f"{key}_sha"]
    yaml_path = ds / "data.yaml"
    # JSON is valid YAML and keeps Windows path escaping unambiguous.
    yaml_path.write_text(json.dumps({"path":str(ds.resolve()), "train":"images/train",
                                      "val":"images/val", "names":source["names"]}),encoding="utf-8")
    emit(probe/"PREPARED.json",{"model_sha":model_hash,"r0_images":len(r0),"valid_images":len(source["dev"])})
    return weights,yaml_path


if __name__ == "__main__":
    root, probe = map(Path,sys.argv[1:3])
    batch = int(sys.argv[3])
    base = root/"research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04"
    probe.mkdir(exist_ok=True)
    (probe / "ultralytics_settings").mkdir(exist_ok=True)
    for k,v in {"YOLO_CONFIG_DIR":str(probe/"ultralytics_settings"),"WANDB_MODE":"disabled",
                 "YOLO_AUTOINSTALL":"false","MPLCONFIGDIR":str(probe/"mplconfig"),
                 "TORCH_HOME":str(probe/"torch_home")}.items():
        os.environ[k]=v
    weights,yaml_file = setup(base,probe)

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS, SETTINGS_FILE
    assert SETTINGS_FILE.resolve().is_relative_to((probe / "ultralytics_settings").resolve())

    SETTINGS.update({"sync":False,"wandb":False,"tensorboard":False,"clearml":False,"mlflow":False,
                     "datasets_dir":str(probe/"settings_datasets"), "weights_dir":str(probe/"settings_weights"),
                     "runs_dir":str(probe/"settings_runs")})
    assert torch.cuda.is_available() and "3070" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(0)
    timings=[]
    model=YOLO(str(weights))
    start=time.perf_counter()
    stamps={}

    def epoch_start(trainer):
        stamps[trainer.epoch]=time.perf_counter()

    def epoch_end(trainer):
        torch.cuda.synchronize(0)
        if trainer.epoch in stamps:
            timings.append(round(time.perf_counter()-stamps.pop(trainer.epoch),3))

    model.add_callback("on_train_epoch_start",epoch_start)
    model.add_callback("on_fit_epoch_end",epoch_end)
    args={"data":str(yaml_file),"epochs":2,"batch":batch,"imgsz":640,"device":0,"workers":0,"amp":False,
          "optimizer":"SGD","patience":200,"nbs":64,"cos_lr":True,"close_mosaic":10,"seed":2026102501,
          "lrf":.01,"cache":False,"deterministic":True,"plots":False,"save":True,"val":True,
          "project":str(probe/"runs"), "name":f"gc10_r0_b{batch}", "exist_ok":False}
    status="success"
    error=None
    try:
        model.train(**args)
        assert len(timings)==2
    except torch.cuda.OutOfMemoryError as exc:
        status="oom"
        error=str(exc)
    except Exception as exc:
        status="error"
        error=f"{type(exc).__name__}: {exc}"
    verdict={"status":status,"error":error,"scope":"technical 2-epoch YOLO26s GC10-DET benchmark on common R0; Valid only",
             "torch":torch.__version__,"ultralytics":ultralytics.__version__,"gpu":torch.cuda.get_device_name(0),
             "batch":batch,"amp":False,"epochs_completed":len(timings),"epoch_with_validation_seconds":timings,
             "wall_seconds":time.perf_counter()-start,"cuda_peak_allocated_MiB":torch.cuda.max_memory_allocated(0)/2**20,
             "cuda_peak_reserved_MiB":torch.cuda.max_memory_reserved(0)/2**20}
    emit(probe/f"b{batch}_technical_result.json",verdict)
    print(json.dumps(verdict),flush=True)
    sys.exit({"success":0,"oom":17,"error":1}[status])
