from lab import *
import numpy as np
import html
from collections import Counter
os.environ["MPLCONFIGDIR"]=str(HERE/"config/report")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Malgun Gothic"

LABELS={FF:"CLS-FF",ENT:"Entropy","PatchFF":"Patch-FF","Hybrid":"CLS + soft patch",
        "Raw_set":"무보정 · 투영 거리","Full_set":"완전 보정 · 투영 거리","Soft_set":"절반 보정 · 투영 거리",
        "Rep":"대표성","U_Rep":"불확실성 + 대표성","LR_AL":"LR-AL","Uncertainty":"불확실성","LR_Directional":"방향성 LR-AL"}
def label(m):return LABELS.get(m,m)

def table(headers,rows):
    def cells(tag,values):return "<tr>"+"".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in values)+"</tr>"
    return "<table><thead>"+cells("th",headers)+"</thead><tbody>"+"".join(cells("td",r) for r in rows)+"</tbody></table>"

def plot(a,long):
    colors=["#777777","#b45c12","#247d82","#252d76","#a13673"]
    methods=("Random",ENT,FF,"PatchFF","Hybrid")
    fig,axes=plt.subplots(2,2,sharex=True,figsize=(10,6.4),constrained_layout=True)
    for i,ds in enumerate(DS):
        for j,s in enumerate((1,2)):
            ax=axes[i,j]
            for m,c in zip(methods,colors):
                run=a[ds][str(s)][m]
                ax.plot([int(k) for k in run["curve"]],list(run["curve"].values()),color=c,marker=".",label=label(m))
            ax.set_title(f"{ds}  /  seed {s}",loc="left")
            ax.set_ylabel("Valid mAP50-95 (%)");ax.set_xlabel("Epoch");ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(HERE/"curves30.png",dpi=165);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.6),constrained_layout=True)
    for run,c in zip(long,["#252d76","#858585"]):
        ax.plot([int(k) for k in run["curve"]],list(run["curve"].values()),marker=".",label=label(run["method"]),color=c)
    ax.set(xlabel="Epoch",ylabel="Valid mAP50-95 (%)",title=f"{long[0]['dataset']} / seed 1")
    ax.grid(alpha=.2);ax.legend();fig.savefig(HERE/"curves150.png",dpi=165);plt.close(fig)

def main():
    a={};b={};diagnostics={}
    for ds in DS:
        a[ds]={}
        for s in (1,2):
            a[ds][str(s)]={r["method"]:r for path in (HERE/"runs/A30"/ds/f"seed{s}").glob("*/result.json") if (r:=read(path))}
            assert {FF,ENT,"Random","PatchFF","Hybrid"}<=set(a[ds][str(s)])
        b[ds]={}
        for path in (HERE/"runs/B15"/ds/"seed1").glob("*/result.json"):
            r=read(path);errors=read(Path(r["path"]).parent/"errors.json")
            b[ds][r["method"]]={"run":r,"errors":errors}
        assert len(b[ds])>=4
        root=HERE/"response"/ds
        sets=read(root/"second5.json")
        scores=read(root/"scores.json")
        assert sha(root/"scores.json")==sets["score_sha256"]
        diagnostics[ds]=dict(pool=len(scores),groups=len(set(sets["groups"].values())),
            median_R0_control=float(np.median([x["r0_control"]["change"] for x in scores])),
            median_R0_treated=float(np.median([x["r0_treated"]["change"] for x in scores])),
            median_control_treated=float(np.median([x["control_treated"]["change"] for x in scores])),
            zero_response=sum(x["response"]==0 for x in scores),
            shared_with_LR={m:len(set(sets["second"]["LR_AL"])&set(v)) for m,v in sets["second"].items()},
            variant=read(HERE/f"variants_{ds}.json")["projected_vs_exact_assignment_rho"])
    choice=read(HERE/"extension_choice.json")
    long=[read(HERE/"runs/A150"/choice["dataset"]/"seed1"/m/"result.json") for m in (choice["method"],choice["reference"])]
    plot(a,long)
    save(HERE/"summary.json",dict(A30=a,B15=b,A150=long,choice=choice,diagnostics=diagnostics))
    style="body{font:16px/1.65 'Malgun Gothic',sans-serif;max-width:960px;margin:40px auto;padding:0 18px;color:#19272c} h2{margin-top:2.3em} table{border-collapse:collapse;width:100%;margin:1em 0}th,td{padding:5px 10px;text-align:left;border-bottom:1px solid #d5dee0}thead{background:#edf3f4}img{max-width:100%}a{color:#126368}"
    body=["<h1>Patch-FF와 학습 반응 기반 표본 선택</h1><p>개발용 Valid 결과. 수치는 마지막 epoch의 mAP50–95(%)이다. 표 안의 각 행은 같은 초기 라벨 수와 훈련 조건을 공유한다. 장기 실험 대상은 30 epoch 결과를 보고 골랐다.</p>"]
    historical=read(HERE/"historical8.json")
    body+=["<h2>기존 8 epoch 곡선</h2><p>GC10의 Patch-FF는 4·5 epoch에서 Random보다 낮았고 8 epoch에서 앞섰다. NEU에서는 순서가 여러 번 바뀌었다. 표는 같은 +10장 조건이다.</p>",
           table(["데이터셋","방법","epoch 1","epoch 4","epoch 6","epoch 7","epoch 8"],
                 [[ds,label(m),*[f'{historical[ds][m]["mAP_by_epoch"][e-1]:.2f}' for e in (1,4,6,7,8)]] for ds in DS for m in ("Random",ENT,FF,"PatchFF")])]
    body+=["<h2>30 epoch와 추가 시드</h2>",table(["데이터셋","시드",*[label(m) for m in ("Random",ENT,FF,"PatchFF","Hybrid")]],
               [[ds,s,*[f'{a[ds][str(s)][m]["final_ap"]:.2f}' for m in ("Random",ENT,FF,"PatchFF","Hybrid")]] for ds in DS for s in (1,2)]),
           '<img src="curves30.png" alt="데이터셋별 30 epoch 학습 곡선">']
    change_names={"distance":"거리 함수 교체","half_vs_full":"완전 → 절반 보정","half_vs_raw":"무보정 → 절반 보정","add_CLS":"CLS 결합"}
    body+=["<h2>한 요소씩 교체한 결과</h2><p>두 선택 규칙이 더한 10장 중 일치한 장수, 20·25·30 epoch 평균 mAP 차이, 마지막 epoch의 클래스 평균 F1 차이이다. 두 차이의 단위는 %p이다. F1은 신뢰도 0.25, IoU 0.5에서 측정했다.</p>",
          table(["변경","데이터셋","공통 이미지","후반 mAP 차이","평균 F1 차이"],[
            [change_names[k],ds,f'{v["shared"]} / 10',f'{v["late_map_delta"]:+.2f}',f'{v["macro_delta"]:+.2f}']
            for k,by_ds in choice["effects"].items() for ds,v in by_ds.items()])]
    rows=[]
    for ds in DS:
        for s,r in read(HERE/f"complementarity_{ds}.json").items():
            rows.append([ds,s,*[f'{r[k]["hybrid_hits"]} / {r[k]["total"]}' for k in ("CLS_only","Patch_only","both","neither")]])
    body+=["<h2>동일 정답 박스에서 본 보완성</h2><p>분모는 CLS-FF와 Patch-FF로 학습한 두 탐지기가 포착한 정답 박스를 네 경우로 나눈 수다. 분자는 그중 결합 선택으로 학습한 탐지기가 포착한 수다. 이 표는 실제 결합 탐지기의 결과이며 두 모델의 예측을 합친 앙상블 점수는 계산하지 않았다.</p>",
           table(["데이터셋","시드","CLS만 포착","Patch만 포착","둘 다 포착","둘 다 누락"],rows)]
    body+=["<h2>첫 5장에 대한 반응</h2><p>동일 R0에서 40회씩 업데이트했다. 세 슬롯은 같은 기존 라벨, 한 슬롯은 처리군에 첫 5장 중 1장, 대조군에 기존 라벨 1장을 넣었다. 두 번째 5장을 선택한 다음 공통 사전학습 가중치부터 15 epoch로 학습했다.</p>"]
    for ds in DS:
        body+=[f"<h3>{ds}</h3>",table(["두 번째 5장 선택","mAP50–95 (%)","누락 / 정답 박스","오탐"],
                              [[label(m),f'{v["run"]["final_ap"]:.2f}',f'{v["errors"]["miss"]} / {v["errors"]["boxes"]}',v["errors"]["fp"]] for m,v in b[ds].items()])]
        methods=list(b[ds])
        classes=b[ds][methods[0]]["errors"]["classes"]
        body+=[table(["결함","정답 박스",*[label(m)+" 누락 / 오탐" for m in methods]],
                   [[c,classes[c]["gt"],*[f'{b[ds][m]["errors"]["classes"][c]["miss"]} / {b[ds][m]["errors"]["classes"][c]["fp"]}' for m in methods]] for c in classes])]
        common=diagnostics[ds]["shared_with_LR"]["U_Rep"]
        gap=b[ds]["LR_AL"]["run"]["final_ap"]-b[ds]["U_Rep"]["run"]["final_ap"]
        body+=[f'<p>남은 후보 {diagnostics[ds]["pool"]:,}장 중 불확실성 가중 대표성과 LR-AL이 함께 고른 수는 {common}/5장이다. 두 방법의 mAP 차이는 {gap:+.2f}%p이다.</p>']
        if common==5:body+=["<p>두 선택 집합이 같아서 같은 학습 결과를 공유한다. 반응 크기를 추가한 규칙은 이 실행에서 선택을 바꾸지 못했다.</p>"]
    body+=["<h2>150 epoch 장기 탐색</h2>",f'<p>검증 결과에서 두 데이터셋의 반응 차이가 두드러진 <b>{change_names[choice["component"]]}</b>을 골랐다. 같은 한 요소만 다른 두 조건을 연장했다.</p>',table(["데이터셋","방법","mAP50–95 (%)"],[[v["dataset"],label(v["method"]),f'{v["final_ap"]:.2f}'] for v in long]),'<img src="curves150.png" alt="150 epoch 학습 곡선">']
    body+=['<p><a href="summary.json">수치 원장</a> · <a href="historical8.json">기존 8 epoch 곡선</a> · <a href="protocol.md">실험 설정</a> · <a href="prior_work.md">선행연구와 차별화 검토</a></p>']
    (HERE/"결과보고서.html").write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>Patch-FF 및 LR-AL 탐색 결과</title><style>'+style+'</style><main>'+"".join(body)+"</main></html>",encoding="utf-8")
if __name__=="__main__":main()
