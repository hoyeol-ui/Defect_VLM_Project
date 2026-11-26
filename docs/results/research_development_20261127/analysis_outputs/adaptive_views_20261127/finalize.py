from experiment import *

def finish():
    from advance import detector_errors
    lab.HERE=WORK
    lab.start('followup')
    from local_adaptation import run
    run()
    choices={ds:read(WORK/'response'/ds/'selection.json') for ds in DS}
    overlaps={ds:len(set(r['second']['Adaptive'])&set(r['second']['Fixed'])) for ds,r in choices.items()}
    selected_methods={ds:'Adaptive' for ds in DS}
    for ds in DS:
        local=read(WORK/'response'/ds/'local_selection.json')
        if local['shared_fixed']<overlaps[ds]:
            selected_methods[ds]='AdaptiveLocal';overlaps[ds]=local['shared_fixed']
            choices[ds]['second']['AdaptiveLocal']=local['second']
    # More changed IDs make the mechanism contrast informative even if the
    # initial detection score is unfavorable. Dataset name breaks a tie.
    eligible=[ds for ds in DS if overlaps[ds]<5]
    if eligible:
        ds=min(eligible,key=lambda d:(overlaps[d],d))
        plan=choices[ds]
        target=WORK/'long_choice.json'
        if not target.exists():save(target,dict(dataset=ds,shared_second5=overlaps,epochs=60,criterion='Largest selection change from fixed weights; detection scores not used'))
        for method in ('Fixed',selected_methods[ds]):
            r=lab.fit('I60',ds,1,method,plan['first']+plan['second'][method],60)
            detector_errors(r,read(BASE/'data'/ds/'index.json'))
    make_report()

def make_report():
    import html
    summary={};rows=[];cal_rows=[];long=[]
    for ds in DS:
        root=WORK/'response'/ds
        plan=read(root/'selection.json');cal=read(root/'calibration.json');schedule=read(root/'schedule.json')
        trials={}
        for f in (WORK/'runs/I15'/ds/'seed1').glob('*/result.json'):
            r=read(f);err=read(Path(r['path']).parent/'errors.json')
            trials[r['method']]=dict(run=r,errors=err)
            rows.append([ds,r['method'],f'{r["final_ap"]:.3f}',err['miss'],err['fp']])
        assert len(trials)==6
        cal_rows.append([ds,len(cal),sum(c['utility']!=0 for c in cal),f'{plan["global_weight"]:.3f}',
                         len(set(plan['second']['Adaptive'])&set(plan['second']['Fixed']))])
        summary[ds]=dict(selection=plan,calibration=cal,results=trials)
        assert not set(schedule['heldout'])&{k for s in schedule['steps'] for k in s['common']+[s['control'],s['new']]}
    for file in (WORK/'runs/I60').glob('*/*/*/result.json'):
        r=read(file);long.append(r)
    def table(headers,data):
        def line(xs,tag):return '<tr>'+''.join('<'+tag+'>'+html.escape(str(v))+'</'+tag+'>' for v in xs)+'</tr>'
        return '<table>'+line(headers,'th')+''.join(line(x,'td') for x in data)+'</table>'
    text='<h1>학습 반응 기반 전역·국소 적응형 표본 선택</h1><p>개발용 Valid, 첫 시드, 공통 첫 5장 이후 두 번째 5장을 선택했다. 단위는 마지막 epoch의 mAP50–95(%)이다.</p>'
    text+='<h2>표현 가중치의 근거</h2><p>이미 확보한 R0 라벨 중 반응 업데이트에서 제외한 그룹을 사용했다. 초기 R0 자체는 이 라벨을 학습한 모델이다. 이 표는 새로운 일반화 성능 평가가 아닌 업데이트 효용의 보정 근거다. 효용은 TP 증가에서 FP 증가를 빼 정답 박스 수로 나눴다.</p>'
    text+=table(['데이터셋','보정 이미지','0 아닌 효용','전역 가중치','고정 결합과 같은 선택 /5'],cal_rows)
    text+='<h2>15 epoch 실제 탐지 결과</h2>'+table(['데이터셋','규칙','mAP50–95','누락','오탐'],rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    for ax,ds in zip(axes,DS):
        for method,v in summary[ds]['results'].items():
            curve=v['run']['curve']
            ax.plot([int(k) for k in curve],list(curve.values()),marker='.',label=method)
        ax.set(title=ds,xlabel='Epoch',ylabel='Valid mAP50-95 (%)')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(WORK/'curves15.png',dpi=160);plt.close(fig)
    text+='<p><img src="curves15.png" alt="15 epoch curves" style="max-width:100%"></p>'
    for ds,info in summary.items():
        methods=list(info['results']);classes=info['results'][methods[0]]['errors']['classes']
        text+='<h3>'+ds+'</h3>'+table(['결함','정답 박스',*[m+' 누락/오탐' for m in methods]],
             [[c,classes[c]['gt'],*[str(info['results'][m]['errors']['classes'][c]['miss'])+'/'+str(info['results'][m]['errors']['classes'][c]['fp']) for m in methods]] for c in classes])
    if long:
        text+='<h2>동일 조건 60 epoch</h2>'+table(['데이터셋','규칙','mAP50–95'],[[r['dataset'],r['method'],f'{r["final_ap"]:.3f}'] for r in long])
        fig,ax=plt.subplots(figsize=(6.8,3.6),constrained_layout=True)
        for trial in long:
            curve=trial['curve']
            ax.plot([int(k) for k in curve],list(curve.values()),marker='.',label=trial['method'])
        ax.set(title=long[0]['dataset'],xlabel='Epoch',ylabel='Valid mAP50-95 (%)')
        ax.grid(alpha=.2);ax.legend()
        fig.savefig(WORK/'curves60.png',dpi=160);plt.close(fig)
        text+='<p><img src="curves60.png" alt="60 epoch curves" style="max-width:100%"></p>'
    text+='<p><a href="protocol.md">설계와 변경 이력</a> · <a href="prior_work.md">선행연구와 차별화</a> · <a href="summary.json">전체 수치·선택 원장</a></p>'
    diagnostic=read(WORK/'utility_diagnostics.json')
    text+='<h2>효용 전달의 실패 원인 점검</h2><p>보정 라벨의 유사 이미지 그룹 하나를 제외하고 다른 그룹에서 효용을 예측했다. 해당 그룹의 정답 효용은 예측에 사용하지 않았다. 평균제곱오차가 낮을수록 이미 측정한 라벨 반응을 다른 사례로 전달하는 설명력이 높다.</p>'
    text+=table(['데이터셋','단순 평균 MSE','전역 이웃 MSE','국소 이웃 MSE'],[[ds,f'{v["constant_group_loo_mse"]:.4f}',f'{v["spaces"]["global"]["group_loo_mse"]:.4f}',f'{v["spaces"]["local"]["group_loo_mse"]:.4f}'] for ds,v in diagnostic.items()])
    text+='<p>GC10의 첫 5장은 oil_spot·crescent_gap·waist_folding·inclusion을 포함했고, NEU는 inclusion·scratches·pitted_surface·patches를 포함했다. NEU의 첫 묶음에서 crazing·rolled-in_scale을 학습한 반응은 얻을 수 없었다. 현재 후보별 비중은 이런 관측 범위 차이를 명시적으로 반영하지 않는다.</p>'
    style='body{font:16px/1.65 "Malgun Gothic",sans-serif;max-width:1100px;margin:40px auto;padding:0 15px}table{border-collapse:collapse;margin:20px 0}td,th{border-bottom:1px solid #ccc;padding:7px}th{background:#eef4f4}a{color:#126368}'
    (WORK/'결과보고서.html').write_text('<!doctype html><meta charset="utf-8"><title>적응형 선택 실험</title><style>'+style+'</style>'+text,encoding='utf8')
    if not (WORK/'summary.json').exists():save(WORK/'summary.json',dict(records=summary,long=long))

if __name__=='__main__':finish()
