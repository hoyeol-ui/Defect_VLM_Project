from common import *
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def main():
    plt.rcParams["font.family"]=FontProperties(fname="C:/Windows/Fonts/malgun.ttf").get_name()
    data=read(OUT/"rarity_outcomes.json")
    fig,axes=plt.subplots(1,2,figsize=(9.4,4.4),sharey=True)
    x=np.arange(1,6)
    for ax,(ds,colour) in zip(axes,zip(DS,["#006c79","#974211"])):
        pairs=data[ds]["by_seed"]
        vals=np.array([[100*v["miss"]/v["gt"] for v in rec["SHARED_R0"]] for rec in pairs.values()])
        for row in vals: ax.plot(x,row,color=colour,alpha=.21,linewidth=1.2)
        avg=vals.mean(0)
        ax.plot(x,avg,color=colour,marker="o",markersize=6,linewidth=2.6)
        for i in [0,4]:
            ax.annotate(f"{avg[i]:.1f}%",(x[i],avg[i]),xytext=(0,10),textcoords="offset points",
                        ha="center",fontsize=10,color=colour,fontweight="bold",
                        bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=1))
        ax.set_title(ds,loc="left",fontweight="bold")
        ax.set_xticks(x,["조밀 20%","2","3","4","희소 20%"])
        ax.set_xlim(.64,5.36); ax.set_ylim(0,100)
        ax.grid(axis="y",alpha=.2); ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("R0 정답 박스 누락률 (%)")
    fig.suptitle("특징 공간의 희소성과 초기 탐지기의 누락",x=.08,ha="left",fontsize=16,fontweight="bold")
    fig.text(.08,.095,"검증 이미지를 Train 10개 최근접 이웃까지의 평균 CLS 코사인 거리로 나눈 5분위",fontsize=10)
    fig.text(.08,.04,"옅은 선은 각 R0 시드, 굵은 선은 5시드 평균. 그룹당 1장. 신뢰도 0.25, 같은 클래스 IoU 0.50.",fontsize=9)
    fig.subplots_adjust(left=.08,right=.97,top=.82,bottom=.24,wspace=.14)
    fig.savefig(OUT/"rarity_and_missed_boxes.png",dpi=180,facecolor="white")
    plt.close(fig)
if __name__=="__main__": main()
