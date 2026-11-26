from common import *
import sys
import numpy as np
sys.path[:0] = [str(OUT.parent/"codex_followup_method_20261126"),str(OUT.parent/"codex_followup_validation_20261126")]
from independent_check import tensor_and_geometry, FrozenDino, read_weights, unit
import torch

if __name__=="__main__":
    torch.set_num_threads(3)
    model=FrozenDino(read_weights(BASE/"assets/dinov2-small/model.safetensors"))
    spec=read(BASE/"config/FEATURE_SPEC.json")
    for ds in DS:
        rows,_=subsets(ds)
        vectors=[]
        for r in rows:
            data,_=tensor_and_geometry(BASE/r["image"],r,spec)
            vectors.append(unit(model(data)[0]))
        np.save(OUT/f"ref_{ds}.npy",np.array(vectors))
        print(ds, len(rows),flush=True)
