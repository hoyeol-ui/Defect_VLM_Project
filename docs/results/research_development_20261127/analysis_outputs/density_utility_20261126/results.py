from common import *
import numpy as np

def mean(x):
    return float(np.mean(x))

def main():
    selections_small=read(OUT/"small_selection_ids.json")
    r1=read(OUT/"r1_analysis.json")
    score_file=OUT/"r1_scores_sealed.json"
    assert r1["score_sha256"]==sha(score_file)
    signal=read(OUT/"signal_check_stratified.json")
    all_results={}
    for ds in DS:
        keys=[f"{ds}_{s}" for s in range(1,6)]
        patch=read(OUT/f"patch_{ds}.json")
        assert all(v for _,v in patch["parity"]) and len(patch["parity"])==30
        overlap={}
        for q in (5,10):
            overlap[q]={}
            for name in (FF,"SimplePatch","Representative"):
                counts=[]
                for s in range(1,6):
                    sets=selections_small[f"{ds}_{s}_{q}"]
                    observed=set((patch["sets"][str(s)]["SimplePatch"] if name=="SimplePatch" else sets[name])[:q])
                    counts.append(len(observed & set(patch["sets"][str(s)]["PatchFF"][:q])))
                overlap[q][name]=counts
        score={n:mean([r1["concordance"][k][n] for k in keys]) for n in ("pool","error","matched_error")}
        subgroup={}
        for band in ("no_silent_neighbor","some_silent_neighbor"):
            subgroup[band]=mean([c["ref_error"][band][0]/c["ref_error"][band][1] for c in signal[ds].values()])
        subgroup["class_size_standardized_difference"]=mean([c["matched_error_gap"] for c in signal[ds].values()])
        historical={}
        rarity=read(OUT/"rarity_outcomes.json")[ds]["by_seed"]
        r0_miss_by_rarity=[mean([v["SHARED_R0"][q]["miss"]/v["SHARED_R0"][q]["gt"] for v in rarity.values()]) for q in range(5)]
        for m in METHODS:
            def change(k,field):
                baseline=r1["outcomes"][k]["SHARED_R0"]
                after=r1["outcomes"][k][m]
                return ((baseline["miss"]-after["miss"])/baseline["gt"] if field=="miss"
                        else (after["fp"]-baseline["fp"])/baseline["images"])
            historical[m]=dict(mean_miss_rate_reduction_pp=100*mean([change(k,"miss") for k in keys]),
                               mean_fp_per_image_change=mean([change(k,"fp") for k in keys]))
        trials={}
        for file in sorted((OUT/"pilot"/ds).glob("*/result.json")):
            t=read(file)
            err=read(file.parent/"fixed_operating_point.json")
            assert sha(Path(t["path"])/"results.csv")==t["csv_sha"]
            standard=selections_small[f"{ds}_1_{t['budget']}"]
            expect=(patch["sets"]["1"]["PatchFF"] if t["method"]=="PatchFF" else standard[t["method"]])
            assert t["selected"]==expect and t["settings"]["epochs"]==8
            gt=sum(row["boxes"] for row in err["classes"].values())
            misses=sum(row["miss"] for row in err["classes"].values())
            trials[file.parent.name]=dict(method=t["method"],new=t["budget"],cumulative=t["cumulative"],
                 final_Valid_mAP50_95_percent=100*t["final_ap"],fp=err["fp"],operating_point_miss=misses,
                 operating_point_boxes=gt,operating_point_images=err["images"],class_errors=err["classes"])
        assert len(trials)==9
        all_results[ds]=dict(historical_R1_error_reduction=historical,rank_concordance=score,R0_miss_rate_by_eval_rarity=r0_miss_by_rarity,
                             neighbor_silence_diagnostic=subgroup,patch_overlap_count=overlap,
                             weighted_vs_uniform_coverage_shared_at_10=[len(set(selections_small[k+"_10"]["Representative"])
                                  &set(selections_small[k+"_10"]["NeighborhoodSilence"])) for k in keys],
                             reproduced_patch_rankings=sum(v for _,v in patch["parity"]),trials=trials)
    save(OUT/"results.json",dict(stage="exploratory",date="2026-11-26",
        units="mAP percentages; pairwise concordance averages over 5 seed pairs; pilot one seed, one acquisition",
        selection="No candidate labels used. Historical error-reference analysis consumed 60 extra labeled Valid images per dataset. NeighborhoodSilence selection consumed zero extra labels.",
        scope="Historical R0/R1 development folds share validation exposure through checkpoint choice. Pilot used final epoch on full Valid. No new Test scoring.",
        records=all_results))
if __name__=="__main__": main()
