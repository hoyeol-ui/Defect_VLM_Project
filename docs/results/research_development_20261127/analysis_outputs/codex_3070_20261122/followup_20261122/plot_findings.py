"""Create the presentation figure from the recorded Train-split diagnostics."""
from pathlib import Path
import csv
import json
import os
import tempfile

import numpy as np
out = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as cache:
    os.environ['MPLCONFIGDIR'] = cache
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,
                         'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#243743','text.color':'#243743','axes.edgecolor':'#9daab2'})
    with (out.parent/'data/density_selection.csv').open(encoding='utf-8-sig',newline='') as fp:
        bins = list(csv.DictReader(fp))
    rows = json.loads((out/'mask_results.json').read_bytes())['rows']
    audit = json.loads((out/'independent_audit.json').read_bytes())
    colors = {'GC10-DET':'#006e70','NEU-DET':'#a8511d'}
    fig,(left,right)=plt.subplots(1,2,figsize=(12.0,5.15),gridspec_kw={'width_ratios':[1,1.08]})
    fig.subplots_adjust(left=.08,right=.97,bottom=.19,top=.81,wspace=.46)
    for dataset,color in colors.items():
        for method,label,style in [('DINOv2_S14_F518_FF','FF','-'),('Random','Random','--')]:
            series=[np.mean([float(x['selection_rate']) for x in bins if x['dataset']==dataset
                            and x['method']==method and int(x['density_quintile'])==q])*100 for q in range(1,6)]
            check=audit[dataset]['k']['10'][method]
            assert np.allclose([series[0],series[-1]],np.mean(check,axis=1)*100)
            left.plot(range(1,6),series,color=color,linestyle=style,label=dataset.split('-')[0]+' '+label,
                      linewidth=2.3,marker='o' if label=='FF' else 's',markersize=4.5)
    left.set(title='특징 공간의 밀도에 따른 선택률',ylabel='R5 누적 선택률 (%)',ylim=(0,100),
             xlabel='전체 Train의 평균 10NN 거리 5분위',xticks=range(1,6),
             xticklabels=['1\n조밀','2','3','4','5\n희소'])
    left.legend(ncol=2,loc='upper left',frameon=False,fontsize=9)
    left.grid(axis='y',alpha=.16)
    names=['펀칭 홀','주름','허리 접힘','긁힘','산화물 눌림','잔균열']
    for ix in range(6):
        data=rows[ix*10:(ix+1)*10]
        assert len({r['category'] for r in data})==1
        vals=np.sort([r['mask_drift'] for r in data])
        y=5-ix
        right.scatter(vals,y+np.linspace(-.13,.13,10),s=26,color=colors[data[0]['dataset']],alpha=.55,zorder=3)
        right.plot(np.median(vals),y,'|',color='#172d39',markersize=18,markeredgewidth=2.1,zorder=4)
    right.axhline(2.5,color='#b4bec7',lw=.9)
    right.set(title='정답 상자 밖을 가렸을 때의 특징 변화',xlabel='원본과 가림 이미지의 CLS 코사인 거리',
              yticks=range(6),yticklabels=names[::-1],ylim=(-.55,5.55),xlim=(0,.72))
    right.grid(axis='x',alpha=.16)
    fig.text(.08,.948,'Train 이미지에서 관측한 선택 편중과 배경 가림 민감도',size=18,weight='bold')
    fig.text(.08,.024,'선택률은 시드 5쌍의 평균. 오른쪽 점은 이미지 한 장, 세로선은 결함별 10장의 중앙값.',size=10,color='#4c6270')
    fig.savefig(out/'선택률과_가림민감도.png',dpi=180,facecolor='white')
    plt.close(fig)

