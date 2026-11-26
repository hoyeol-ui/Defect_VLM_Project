from common import *
from retrospective import measure,predictions
import numpy as np

def main():
    results={}
    for ds in DS:
        names=read(BASE/"data"/ds/"index.json")["names"]
        _,ev=subsets(ds)
        for s in range(1,6):
            key=f"{ds}_{s}"
            results[key]={}
            for m in ("SHARED_R0",*METHODS):
                rec,fp=measure(ev,predictions(ds,m,s))
                byclass={}
                for cl,name in enumerate(names):
                    boxes=[hit for i,c,sz,hit in rec if c==cl]
                    byclass[name]=dict(total=len(boxes),miss=len(boxes)-sum(boxes))
                results[key][m]=byclass
    save(OUT/"r1_class_errors.json",results)
if __name__=="__main__": main()
