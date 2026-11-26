from collections import Counter
from common import *
import numpy as np

def main():
    sets=read(OUT/"small_selection_ids.json")
    records={}
    for ds in DS:
        patch=read(OUT/f"patch_{ds}.json")["sets"]
        idx=read(BASE/"data"/ds/"index.json")
        rows={r["id"]:r for r in idx["train"]}
        ids=read(BASE/"runs/features"/ds/"ids.json")
        z=np.load(BASE/"runs/features"/ds/"features.npy").astype(float)
        distances=1-z@z.T
        np.fill_diagonal(distances,np.inf)
        rarity=np.partition(distances,9,axis=1)[:,:10].mean(1)
        band=np.searchsorted(np.quantile(rarity,[.2,.4,.6,.8]),rarity,side="right")+1
        bands=dict(zip(ids,band.tolist()))
        for s in range(1,6):
            silent={r["id"]:r["detections"]==0 for r in read(BASE/f"runs/acquisitions/{ds}_pair{s}_R1/ranking.json")}
            for q in (5,10):
                key=f"{ds}_{s}_{q}"
                records[key]={}
                for m,chosen in {**sets[key],**{m:v[:q] for m,v in patch[str(s)].items()}}.items():
                    classes=Counter()
                    box_count=0
                    for image_id in chosen:
                        box=(BASE/rows[image_id]["label"]).read_text().splitlines()
                        box_labels=[idx["names"][int(line.split()[0])] for line in box if line.strip()]
                        classes.update(set(box_labels)); box_count+=len(box_labels)
                    records[key][m]=dict(selected_images_by_class=classes,selected_boxes=box_count,
                                        unpredicted_images=sum(silent[i] for i in chosen),
                                        image_counts_by_quintile=[sum(bands[i]==k for i in chosen) for k in range(1,6)])
    save(OUT/"postselection_composition.json",records)
if __name__=="__main__": main()
