"""Supplementary receipt audit and five Korean reports; CPU/read-only sources."""
import os
os.environ['MPLCONFIGDIR']=str(__import__('pathlib').Path(__file__).resolve().parents[1]/'data/mplconfig')
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv,hashlib,collections,datetime,zipfile,subprocess,platform
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'analysis_outputs/codex_3070_20261122';DATA=OUT/'data'
LOCAL=ROOT/'research_extensions/runpod_local_final_20261027_01'
BASE=LOCAL/'server_snapshot/runpod_200e_5seed_blackwell_entropy04'
PUB=ROOT/'research_extensions/github_runpod_170_final_20261027/docs/results/runpod_170_final_20261027'
FF='DINOv2_S14_F518_FF';RA='Random';EN='Entropy_NCS_MEAN_V2'
def j(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(f):return list(csv.DictReader((DATA/f).open(encoding='utf-8-sig',newline='')))
def put(f,o):
    (DATA/f).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def link(p,label=None):return '['+(label or str(p))+'](<'+Path(p).as_posix()+'>)'
def table(headers,rs):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rs)+'\n'
def md(name,s): (OUT/name).write_text(s,encoding='utf-8')
def mean(values):return float(np.mean(list(values)))
def vals(rs,field,**where):return [float(x[field]) for x in rs if all(x[k]==str(v) for k,v in where.items())]
def avg(rs,field,**where):return mean(vals(rs,field,**where))
metric=j(DATA/'metric_audit.json');comp=rows('selection_composition_by_pair_round.csv');pool=rows('pool_classes.csv');density=rows('density_selection.csv');geometry=rows('selected_bbox_geometry.csv');entropy=rows('entropy_diagnostics.csv');features=j(DATA/'feature_summary.json');checks=j(DATA/'input_checks.json');auc_rows=rows('nAULC_by_pair.csv')
manifest=j(DATA/'source_manifest.json');known={x['path']:x for x in manifest}
def source(p,level='원본 확인',campaign=None):
    p=Path(p);s=p.stat();entry={'path':str(p),'bytes':s.st_size,'mtime':datetime.datetime.fromtimestamp(s.st_mtime).isoformat(),'sha256':sha(p),'evidence':level,'campaign':campaign or BASE.name}
    if p.suffix=='.json':
        o=j(p);entry['keys']=list(o) if isinstance(o,dict) else 'list';entry['items']=len(o)
    elif p.suffix=='.csv':
        with p.open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);entry['rows']=len(list(r));entry['columns']=r.fieldnames
    known[str(p)]=entry
    return entry

# Bind aggregate values to 170 previously completed evaluation receipts.
provenance=j(PUB/'PROVENANCE.json');physical=j(LOCAL/'results/PHYSICAL_MODEL_METRICS.json');receipt_checks=[]
source_by_path={x['source']:x for x in provenance['sources']}
for cell in physical:
    model=cell['model'];p=LOCAL/f"test_execution/models/{model['cell_id']}/metrics.json";o=j(p);s=source(p)
    expected=source_by_path.get(p.relative_to(ROOT).as_posix())
    assert o['overall']==cell['metrics'] and o['class_metrics']==cell['per_class']
    assert o['model_sha']==model['best_sha'] and o['partition']=='test' and o['status']=='PASS'
    assert expected is not None and s['sha256']==expected['source_sha256']
    receipt_checks.append({'cell_id':model['cell_id'],'metrics_equal':True,'classes_equal':True,'provenance_hash_equal':True,'best_file_exists':(BASE/f"runs/models/{model['cell_id']}/train/weights/best.pt").is_file(),'last_file_exists':(BASE/f"runs/models/{model['cell_id']}/train/weights/last.pt").is_file()})
summary=j(LOCAL/'results/TEST_SUMMARY.json');summary_diffs=[]
for s in summary['nAULC']:
    new=vals(auc_rows,'nAULC_actual',dataset=s['dataset'],method=s['method']);summary_diffs.extend(abs(a-b) for a,b in zip(new,s['paired_values']))
assert max(summary_diffs)<1e-10
for old,new in zip(summary['paired_comparisons'],metric['comparisons']):
    assert old['exact_two_sided_sign_flip_p']==new['exact_signflip_p'] and old['Holm4_adjusted_p']==new['Holm_p']

# Replay Random and shared R0 from frozen PCG64 namespace. No new selection is used operationally.
random_checks=[]
cfg=j(PUB/'protocol/EFFECTIVE_CONFIG.json')
for ds in cfg['datasets']:
    index=j(BASE/f'data/{ds}/index.json');ids=sorted(x['id'] for x in index['train']);dcode=cfg['selection']['dataset_codes'][ds]
    for pair in range(1,6):
        seed=cfg['seed_pairs'][pair-1]['acquisition'];old=[]
        for r in range(6):
            meth='SHARED_R0' if r==0 else RA;sp=BASE/f'state/selections/{ds}/{pair}/{meth}/R{r}.json';sel=j(sp)
            candidates=sorted(set(ids)-set(old));rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([0x464D5632,dcode,seed,r,0 if r==0 else 1])))
            chosen=[candidates[int(i)] for i in rng.choice(len(candidates),len(sel['selected_ids']),replace=False)]
            assert chosen==sel['selected_ids'];old=sel['cumulative_ids'];random_checks.append({'dataset':ds,'pair':pair,'round':r,'exact':True})

put('receipt_and_random_audit.json',{'receipt_count':len(receipt_checks),'receipts':receipt_checks,'summary_max_abs_error_pp':max(summary_diffs),'paired_pvalues_exact':True,'random_R0_replay':random_checks,'best_weights_present':sum(x['best_file_exists'] for x in receipt_checks),'last_weights_present':sum(x['last_file_exists'] for x in receipt_checks),'weights_bytes_rehashed':False})

# Fix and independently recheck test directory membership; only filenames are inspected.
for c in checks:
    ds=c['dataset'];ix=j(BASE/f'data/{ds}/index.json');t={p.stem for p in (LOCAL/f'test_inputs/{ds}/images/test').iterdir() if p.is_file()};tr={x['id'] for x in ix['train']};de={x['id'] for x in ix['dev']}
    c.update(test=len(t),train_test_ID_overlap=len(tr&t),dev_test_ID_overlap=len(de&t));assert len(t)==cfg['test_split_images'][ds]
put('input_checks.json',checks)

patch=ROOT/'research_extensions/gc10_global_local_yolov8n_20261016_01'
for f in ['FINAL_REPORT_KO.md','FINAL_SUMMARY.json','FINAL_COMPARISON.csv','config/common_args.json','evidence/BASELINE_LINK.json']:
    source(patch/f,'이전 캠페인 자료','GC10 Global_Local_43 / 20261016')
patch_result=j(patch/'FINAL_SUMMARY.json');patch_config=j(patch/'config/common_args.json');patch_link=j(patch/'evidence/BASELINE_LINK.json')
patch_run=patch/'runs/GC10_a2026091901_GlobalLocal43_yolov8n_e100'
print('PATCH RUN EXISTS',patch_run.exists())
for p in patch_run.glob('*.json'):
    if p.name.lower() in ['metrics.json','result.json','complete.json','resolved_args.json','loader_ids.json']:source(p,'이전 캠페인 자료','GC10 Global_Local_43 / 20261016')
patch_extra=ROOT/'research_extensions/gc10_r4_patch_signal_20261017_01'
for f in ['REVIEW_KO.md','RUN_CONFIG.json','results/SUMMARY.json']:source(patch_extra/f,'이전 캠페인 자료','GC10 R4 24-image local-signal / 20261017')
source(ROOT/'research_extensions/gc10_patch_full_20261016_01/RUN_CONFIG.json','이전 캠페인 자료','GC10 patch feature extraction / 20261016')
archive_rows=[]
for p in [LOCAL/'evidence/runpod_FINAL_170_DEV_20261027_165653.zip',LOCAL/'server_snapshot/analysis_exports/runpod_numeric_20261026_090032_KST_b38492.zip']:
    source(p)
    with zipfile.ZipFile(p) as z:
        ns=z.namelist();archive_rows.append({'path':str(p),'members':len(ns),'extensions':dict(collections.Counter(Path(n).suffix for n in ns)),'extracted':False})
put('archives_listed.json',archive_rows)

# Supplementary within-class background descriptor control, posthoc only.
imrows=rows('train_image_diagnostics.csv');neighbors=rows('nearest_neighbors.csv');bg_control=[]
rng=np.random.default_rng(20261122)
for ds in cfg['datasets']:
    ir={x['id']:x for x in imrows if x['dataset']==ds};nr=[x for x in neighbors if x['dataset']==ds];ids=sorted(ir)
    mat=np.array([[float(ir[id][c]) for c in ['bg_mean','bg_std','bg_dx','bg_dy']] for id in ids]);mat=(mat-mat.mean(0))/np.maximum(mat.std(0),1e-8);pos={id:i for i,id in enumerate(ids)}
    dd=[];rr=[]
    for n in nr:
        id=n['id'];neighbor=n['nearest_id'];cs=set(ir[id]['class_ids'].split(','));ns=set(ir[neighbor]['class_ids'].split(','))
        if float(ir[id]['background_grid_fraction'])<.2 or float(ir[neighbor]['background_grid_fraction'])<.2 or not cs&ns:continue
        shared=cs&ns;candidates=[q for q in ids if q!=id and set(ir[q]['class_ids'].split(','))&shared and float(ir[q]['background_grid_fraction'])>=.2]
        if not candidates:continue
        q=candidates[int(rng.integers(len(candidates)))];dd.append(np.linalg.norm(mat[pos[id]]-mat[pos[neighbor]]));rr.append(np.linalg.norm(mat[pos[id]]-mat[pos[q]]))
    bg_control.append({'dataset':ds,'images':len(dd),'same_class_NN_background_distance':mean(dd),'same_class_random_background_distance':mean(rr),'remaining_background_minimum':.2,'note':'posthoc 64x64 bounding-box-exclusion grayscale descriptors; class-matched descriptive control, not causal masking'})
put('background_same_class_control.json',bg_control)

# Summaries used by reports; exact row keys and full values are retained in data.
class_lookup={(x['dataset'],x['class']):x for x in metric['classes']}
class_table=[]
for p in pool:
    ds,name=p['dataset'],p['class'];c=class_lookup[ds,name];ra=avg(comp,'cumulative_images',dataset=ds,method=RA,round=5,**{'class':name});ff=avg(comp,'cumulative_images',dataset=ds,method=FF,round=5,**{'class':name})
    class_table.append({'dataset':ds,'class':name,'pool':int(p['pool_images']),'pool_pct':100*float(p['pool_fraction']),'Random_R5':ra,'FF_R5':ff,'delta_images':ff-ra,'Random_R5_pct':100*ra/cfg['counts'][ds][-1],'FF_R5_pct':100*ff/cfg['counts'][ds][-1],'knn':float(p['mean_10nn_distance']),'nAULC_delta':c['nAULC_delta']['mean'],'AP_delta':c['R5_AP_delta']['mean']})
put('class_evidence_summary.json',class_table)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,ds in zip(axes,cfg['datasets']):
    for m,label,color in [(RA,'Random','#777777'),(FF,'DINOv2-FF','#176a9c')]:
        ys=[100*avg(density,'selection_rate',dataset=ds,method=m,density_quintile=i) for i in range(1,6)]
        ax.plot(range(1,6),ys,marker='o',label=label,color=color)
    ax.set_title(ds);ax.set_xticks(range(1,6));ax.set_xlabel('Train 10-NN distance quintile (5 = sparsest)');ax.grid(axis='y',alpha=.25);ax.legend()
axes[0].set_ylabel('R5 selected fraction within quintile (%)')
fig.tight_layout();fig.savefig(OUT/'figures/density_selection.png',dpi=180);plt.close(fig)

def srcrow(p,desc):
    e=known[str(p)];return [desc,link(p),e['bytes'],e['sha256']]
environment=j(DATA/'environment_before.json');integrity=j(DATA/'integrity_after.json')
intro='2026-11-22 KST · Windows / CPU 무학습 감사 · 최종 캠페인 `runpod_200e_5seed_blackwell_entropy04`\n\n'

summary_text=intro+'''**결론:** 최종 원본을 이 PC에서 확보했고, 기존 핵심 수치와 선택 이미지 구성을 재현했다. 새로 확인한 가장 강한 근거는 **CLS 공간의 클래스별 밀도 차이와 FF의 희소 영역 선택 편중**이다. 배경 때문이라는 단정이나 이미지 수→AP의 인과 주장은 아직 할 수 없다.

'''+table(['확보/검증','결과'],[
['최종 원본','170개 기존 평가 영수증·선택 ID·Train GT/이미지·최종 CLS/ID 매핑 확보'],
['수치(FF−Random)','nAULC GC10 +1.273998%p / NEU −0.166354%p; R5 +2.234347 / −0.074800%p'],
['통계','5개 대응쌍 정확 sign-flip; nAULC Holm p=0.5 / 1.0; 우위 미확인, 동등성 입증 아님'],
['선택 구성','NEU scratches +50.0장, rolled-in scale −44.8장, crazing −41.4장: 선택 ID×GT로 직접 재계수'],
['특징 진단','최종 특징 해시 일치; FF 5쌍×2데이터셋의 50개 라운드, 3,575개 신규 선택 순서 일치'],
['새 설명 근거','NEU 평균 10NN 거리: scratches 0.1717, scale 0.0761, crazing 0.0796; FF는 희소한 쪽을 더 선택'],
['반례','GC10 waist folding −14.6장인데 R5 AP +6.01%p; 전 구간 −0.34%p, R5 차이 SD 10.55%p'],
['패치 예비 실험','이전 YOLOv8n 단일 seed dev에서 Global–Local 43장 교체가 −3.498743%p; 최종 170모델과 조건 다름']])
summary_text+='''교수님께 30초 설명: “최종 원본으로 성능과 선택 구성을 다시 확인했습니다. DINO 특징 공간에서 긁힘은 더 넓게 퍼져 있고 산화물 눌림과 미세균열은 조밀하며, FF가 희소 영역을 우선 선택하는 편중이 실제 선택 순서에서도 확인됐습니다. 다만 이 차이가 성능 변화의 원인이라는 것과 배경의 영향은 아직 분리해 검증하지 못했습니다.”

다음 한 가지 행동은 **고정 Train 표본의 배경만 바꾸는 소규모 CLS 민감도 진단을 사전 고정하여 승인 후 실시**하는 것이다(이번에는 미실행). 원본 수정·새 학습·Test 재평가·네트워크·패키지 설치·새 특징 추출을 하지 않았다.

읽기 순서: '''+link(OUT/'02_수치_대조.md','수치 대조')+' → '+link(OUT/'03_원인분석.md','원인 분석')+' → '+link(OUT/'04_최소추가검증_제안.md','추가 검증 1건')+'.\n'
md('00_요약.md',summary_text)

inventory_text=intro+'최초 작업 폴더는 `'+str(ROOT)+'`이며 모든 신규 파일은 `'+str(OUT)+'` 아래에 저장했다. 현재 폴더 자체는 Git 저장소가 아니다. Windows Python '+platform.python_version()+'와 CPU NumPy를 사용했다. GPU 정보 조회만 했고 CUDA 모델을 로드하지 않았다.\n\n'
inventory_text+='**정본 판단:** Git 공개 정리본의 PROVENANCE가 로컬 결과의 해시를 직접 가리키며, 로컬 평가 영수증 170개 해시가 PROVENANCE와 모두 일치한다. 공개 CSV는 경로를 정리한 파생본이고, 선택·GT·특징 분석의 정본은 서버 스냅샷의 `entropy04`다. admin03 및 9월 캠페인은 대체 원본으로 사용하지 않았다.\n\n'
inventory_text+=table(['역할','실제 절대경로','bytes','SHA256'],[
srcrow(PUB/'PROVENANCE.json','캠페인 출처'),srcrow(PUB/'protocol/EFFECTIVE_CONFIG.json','최종 유효 설정(정리본)'),srcrow(LOCAL/'results/PHYSICAL_MODEL_METRICS.json','로컬 기존 평가 집계'),srcrow(PUB/'results/METRICS_170.csv','전체 CSV: 170행'),srcrow(PUB/'results/CLASS_METRICS_170.csv','클래스 CSV: 1360행'),srcrow(PUB/'results/POSTHOC_ANALYSIS.json','기존 사후 집계'),srcrow(BASE/'state/FROZEN_PLAN.json','학습 전 동결 기록'),
*[srcrow(BASE/f'runs/features/{ds}/{f}',ds+' '+f) for ds in cfg['datasets'] for f in ['features.npy','ids.json','COMPLETE.json']],
*[srcrow(BASE/f'data/{ds}/index.json',ds+' Train/Valid 매핑') for ds in cfg['datasets']]])
inventory_text+=table(['원시 기록','확보와 한계'],[
['split/R0/seeds','Train/Valid index, Test 파일명, 공통 R0 10개, 획득 2026102401~05·학습 2026102501~05 대응쌍'],
['선택 ID','state\\selections\\{dataset}\\{pair}\\{method}\\R{round}.json: selected_ids/cumulative_ids; 160개 선택 파일'],
['모델에 실제 입력된 ID','runs\\models\\{cell_id}\\loader_ids.json: train/dev; 170개 물리모델 중 분석한 160개 AL/R0 loader의 해시·순서 확인; Full은 기존 성능 영수증 대조'],
['원본 Train 이미지·GT','data\\{dataset}\\images 및 labels; GC10 1604·NEU 1258 이미지와 라벨 모두 index 해시와 일치'],
['최종 CLS','GC10 (1604,384) / NEU (1258,384), float32 저장, FP64 거리 계산; ids/geometry/COMPLETE/frozen/선택 기록 연계'],
['FF 선택 순간 거리','당시 per-step 거리 로그는 미확보; 저장 CLS와 순서로 계산한 거리는 재구성(원본 아님); 새 선택 결과로 바꾸지 않음'],
['Entropy','runs\\acquisitions\\{dataset}_pair{p}_R{r}\\ranking.json·diagnostics.json 50쌍; 미검출 수와 선택 순서 직접 대조'],
['가중치','best/last 각 170개 파일 존재; 이번에는 대용량 가중치 전체 재해시나 로드하지 않음'],
['패치 예비','gc10_global_local_yolov8n_20261016_01: 설정·기존 dev 결과; gc10_r4_patch_signal_20261017_01: 24장 지역 bbox 포괄률 진단'],
['압축본','최종 DEV zip 2130개 항목 / 10월26일 numeric zip 2576개 항목, 목록만 조회·해시; 압축 해제 안 함'],
['미확인','당시 step별 거리 파일의 별도 저장 여부 전체 인증, GT 의미 오류, 모든 유사도 관계/배경 기여의 인과분리, PPT 11~14쪽 자체와 11월20일 검토 ZIP 내용']])
inventory_text+='**환경/검색 범위:** 현재 vlm의 실험 디렉터리만 조사했고 홈·전체 드라이브 재귀 검색은 하지 않았다. OS에서 C:와 Temp: 파일시스템 드라이브만 보였으며 추가 데이터 드라이브는 식별되지 않았다. 탐색 중 비밀 파일 내용은 열지 않았다. '+link(DATA/'environment_before.json','환경·Git 초기 상태')+'와 '+link(DATA/'integrity_after.json','원본 보존 확인')+'에 기록했다. 기존 Defect_VLM_Project에는 수정/미추적 파일이 있었으며 건드리지 않았다.\n\n'
inventory_text+='Git HEAD: Defect_VLM_Project `09805bbd9e6b288dbf6aea40d379fc6204e2422f`, 최종 정리본 `12aee27fd1b3e80833fb26681d9a8e9e4637e78f`. 문서 후보 커밋 `f90dd4e...`와 현재 HEAD가 다르므로 커밋명만으로 정본을 판정하지 않았다.\n\n'
inventory_text+='전수 경로·크기·수정일·SHA256·캠페인·JSON 키/CSV 열은 '+link(DATA/'source_manifest.json','source_manifest.json')+'에 있다. 원본 6,168개를 분석 직후 다시 해시하여 보존 확인했고, 추가 감사 파일도 해시 목록에 포함했다. 근거 수준은 **원본 확인 / 원본으로 재계산 / 파생 집계만 확인 / 이전 캠페인 자료 / 재구성(원본 아님) / 미확보 / 가설**로 구분한다.\n'
md('01_원본파일_확보현황.md',inventory_text)

number_text=intro+'**핵심 보고값과 일치한다.** 입력은 '+link(LOCAL/'results/PHYSICAL_MODEL_METRICS.json')+'의 `model.train_images`, `metrics/mAP50-95(B)`, `per_class[].AP50_95`이며, '+link(LOCAL/'test_execution/models','기존 평가 영수증 폴더')+'의 개별 `metrics.json` 170개와 값·모델 해시를 대조했다. 새 추론 없이 기존 평가값만 감사했다.\n\n'
number_text+='계산식: `nAULC = Σ[(n[r+1]−n[r])×(AP[r+1]+AP[r])/2] / (n[5]−n[0])`. AP 원시값 0~1에 100을 곱한 후 계산한다. 두 방법 차이는 **%p**다. 획득/학습 시드를 독립 반복으로 늘리지 않고 5개 대응쌍을 단위로 표본 SD(ddof=1)를 계산했다.\n\n'
number_text+=table(['데이터셋','R0~R5 실제 누적 장수','전체 Train','실제 R5 비율'],[[ds,', '.join(map(str,cfg['counts'][ds])),len(j(BASE/f'data/{ds}/index.json')['train']),f"{100*cfg['counts'][ds][-1]/len(j(BASE/f'data/{ds}/index.json')['train']):.6f}%"] for ds in cfg['datasets']])
number_text+=table(['대응 비교','nAULC 평균±SD(%p)','R5 평균±SD(%p)','정확 p / Holm4 p'],[[x['dataset']+' '+x['contrast'],f"{x['nAULC_diff']['mean']:+.6f} ± {x['nAULC_diff']['sd']:.6f}",f"{x['R5_diff']['mean']:+.6f} ± {x['R5_diff']['sd']:.6f}",str(x['exact_signflip_p'])+' / '+str(x['Holm_p'])] for x in metric['comparisons']])
number_text+='각 대응차의 5개 값은 '+link(DATA/'metric_audit.json')+' `comparisons[].nAULC_diff.values`에 있다. 모든 2^5=32개 부호 반전의 양측 정확 검정을 사용했다. 5쌍에서는 가능한 최소 양측 p가 0.0625이므로 유의하지 않다는 사실을 동등성의 증명으로 쓰지 않는다.\n\n'
checks_report=[('GC10 nAULC',1.27,metric['comparisons'][0]['nAULC_diff']['mean']),('NEU nAULC',-.17,metric['comparisons'][2]['nAULC_diff']['mean']),('GC10 R5',2.23,metric['comparisons'][0]['R5_diff']['mean']),('NEU R5',-.07,metric['comparisons'][2]['R5_diff']['mean'])]
for ds,name,typ,old in [('NEU-DET','scratches','AP',4.33),('NEU-DET','rolled-in_scale','AP',-4.07),('GC10-DET','waist_folding','AP',6.01),('GC10-DET','waist_folding','nAULC',-.34),('GC10-DET','crease','AP',9.37),('GC10-DET','crease','nAULC',5.70),('GC10-DET','welding_line','nAULC',3.26),('NEU-DET','scratches','nAULC',3.31),('NEU-DET','rolled-in_scale','nAULC',-3.91)]:
    x=class_lookup[ds,name];checks_report.append((ds+' '+name+' '+typ,old,x['R5_AP_delta' if typ=='AP' else 'nAULC_delta']['mean']))
number_text+=table(['검증 항목','보고값(%p)','로컬 재계산(%p)','소수 둘째자리 대조'],[[name,f'{old:+.2f}',f'{new:+.6f}','일치' if round(new,2)==old else '불일치'] for name,old,new in checks_report])
number_text+='선택 장수 보고값도 모두 일치하며 **새로 선택 ID×GT를 결합한 직접 재계수**다. 기존 `POSTHOC_ANALYSIS.json/composition`의 48개 데이터셋·클래스×전략 조합에 대해 5개 seed의 장수(총240개)가 전부 일치했다. 포함 이미지 수는 한 이미지에 여러 클래스가 있으면 중복되므로 합계가 누적 이미지 수를 넘을 수 있으며, 박스 개수와 다르다. '+link(DATA/'composition_report_comparison.json','전수 대조')+' 및 '+link(DATA/'selection_composition_by_pair_round.csv','신규·누적 이미지/박스 원장')+'.\n\n'
number_text+=table(['데이터셋·클래스','Random R5 장수','FF R5 장수','차이'],[[x['dataset']+' '+x['class'],f"{x['Random_R5']:.1f}",f"{x['FF_R5']:.1f}",f"{x['delta_images']:+.1f}"] for x in class_table if x['class'] in ['scratches','rolled-in_scale','crazing','waist_folding','crease','punching_hole']])
number_text+='물리모델은 공통 R0 10 + 획득 라운드 150 + Full 10 = **170개**다. 전략별 곡선에 공통 R0를 참조하면 논리적 190행이 되지만 독립 모델/통계 반복으로 중복 계산하지 않았다. CSV 전체 170행과 클래스 1360행은 로컬 원시 집계와 최대 차이 0%p이며, 요약 nAULC 대응값 최대 차이는 '+f'{max(summary_diffs):.2e}'+'%p다.\n\n'
number_text+=table(['데이터셋','기존 Full mAP 평균±SD(%)','FF R5−Full 평균±SD(%p)'],[[x['dataset'],f"{x['full_mAP']['mean']:.6f} ± {x['full_mAP']['sd']:.6f}",f"{x['FF_R5_minus_full']['mean']:+.6f} ± {x['FF_R5_minus_full']['sd']:.6f}"] for x in metric['full']])
number_text+='불일치/주의: 핵심 보고값에 불일치 없음. 명목 10·15·…·35를 동일 간격으로 적분하면 실제 장수 적분과 미세하게 달라지므로 '+link(DATA/'nAULC_by_pair.csv')+'에 `nAULC_actual`과 `nAULC_nominal`을 함께 남겼다. 과거 Test 노출 이력이 있는 데이터이므로 새 캠페인의 holdout이지 영구 미관찰 외부 Test로 주장하지 않는다.\n'
md('02_수치_대조.md',number_text)

cause=intro+'**현재 가장 강한 설명은 클래스마다 다른 CLS 공간 밀도에 FF의 희소 영역 우선 선택이 결합했다는 것이다.** 이것은 **선택 구성 차이의 설명 근거**이며 AP 변화의 원인을 직접 검증한 것은 아니다. 모든 GT는 이미 확정된 선택 결과의 사후 분석에만 사용했다.\n\n'
cause+='기존 평균 성능 차이를 산술적으로 분해하면, GC10의 crease(+5.70%p)와 welding line(+3.26%p)은 10클래스 평균에 합계 **+0.896%p**를 기여한다(전체 +1.274%p의 약70.3%). NEU의 scratches(+3.31%p)와 scale(−3.91%p)은 6클래스 평균에서 각각 +0.552/−0.651%p로 상쇄된다. 이는 클래스 AP의 산술평균과 적분의 선형성으로 얻은 기여분이며 선택 방식의 인과 효과 분해가 아니다.\n\n'
cause+='### H1. 특징 공간 밀도 차이가 선택 구성 차이에 연결되는가\n\n'
cause+='관찰: 최종 특징 해시·ID 매핑·Train 범위를 확인하고, FF 순서 50라운드/3,575개 신규 선택을 정확히 재현했다. 특징은 L2 정규화 CLS, float32 저장·CPU float64 거리 `1−dot`이며 1e−12 ID 동률 규칙을 적용했다. 자기 자신을 제외한 전체 Train 10개 최근접 거리 평균으로 밀도를 진단했다.\n\n'
cause+=table(['데이터셋·클래스','전체 pool 장수/비율','평균 10NN 거리','Random→FF R5 포함 장수','FF−Random 클래스 nAULC(%p)'],[[x['dataset']+' '+x['class'],f"{x['pool']} / {x['pool_pct']:.2f}%",f"{x['knn']:.4f}",f"{x['Random_R5']:.1f} → {x['FF_R5']:.1f}",f"{x['nAULC_delta']:+.2f}"] for x in class_table])
cause+=table(['데이터셋','가장 조밀한 20% 선택률 Random/FF','가장 희소한 20% 선택률 Random/FF'],[[ds, '/'.join(f"{100*avg(density,'selection_rate',dataset=ds,method=m,density_quintile=1):.2f}%" for m in [RA,FF]),'/'.join(f"{100*avg(density,'selection_rate',dataset=ds,method=m,density_quintile=5):.2f}%" for m in [RA,FF])] for ds in cfg['datasets']])
cause+='근거: '+link(BASE/'selection_functions.py')+' `farthest`와 '+link(DATA/'FF_distance_reconstruction.csv')+'의 `FF_nearest_distance_reconstructed`, `same_candidate_pool_uniform_expected_distance`, `replay_exact`; '+link(DATA/'pool_classes.csv')+'의 `mean_10nn_distance`; '+link(DATA/'density_selection.csv')+'의 `selection_rate`(각 seed별 비율의 평균). 각 FF 선택 순간 남아 있는 **동일 후보 pool**에서 균등 무작위가 선택할 최근접 거리의 기대값도 함께 계산했다. 실제 Random 경로는 별도이며 재구성 기대값을 당시 Random 실행 기록으로 취급하지 않았다.\n\n'
cause+='반대 증거/미확인: k=10 밀도는 실제 FF 목적함수 그 자체가 아니며 단일 k에 대한 기술 통계다. 희소 영역이 결함 다양성·배경·난도 중 무엇인지 분해하지 못했다. 다음 최소 검증은 아래 H2의 고정 표본 배경 민감도 진단이다. **판정: 선택 편중과 특징 기하의 연결은 원본으로 재계산; AP 인과는 미검증.**\n\n'
cause+='!['+'Density selection'+']('+(OUT/'figures/density_selection.png').as_posix()+')\n\n'
cause+='### H2. 배경/표면 질감이 CLS 선택을 지배했는가\n\n'
cause+='관찰: 두 비교 그림의 원본 Train 이미지 18개 위치(6개 anchor×동일/상이 클래스 이웃)를 실제로 보았다. seed pair1에서 FF만 선택한 관심 클래스 이미지 중 10NN 거리가 가장 큰 이미지를 anchor로 고정하고, 같은 클래스/해당 클래스 미포함 최근접 이웃을 하나씩 표시했다. GT 빨간 박스와 전체 ID 원장은 '+link(DATA/'visual_examples.json')+'에 있다. 이는 의도적으로 희소한 사례를 보여 주는 예시이며 무작위 대표 표본이 아니다.\n\n'
cause+='GC10 punching-hole 예시에서는 작은 구멍 외에 얼룩과 표면 구조가 넓게 나타나고, 다른 클래스를 가진 이웃이 같은 클래스 이웃보다 가깝다(0.2713 < 0.3449). GC10 crease/waist-folding 예시는 결함 형태와 표면 선·명암이 함께 달라 보인다. NEU의 세 anchor는 같은 클래스 이웃이 다른 클래스보다 가깝고 긁힘·스케일의 형태도 비슷해 보인다. 이런 관찰만으로 모델의 주의 위치를 판단할 수 없다.\n\n'
cause+=table(['데이터셋','전체 최근접 이웃의 공통 GT 클래스 비율','같은 클래스 이웃의 배경 거리','같은 클래스 무작위 대조 배경 거리'],[[f['dataset'],f"{100*f['nearest_has_shared_class_fraction']:.2f}%",f"{bg_control[i]['same_class_NN_background_distance']:.3f}",f"{bg_control[i]['same_class_random_background_distance']:.3f}"] for i,f in enumerate(features)])
cause+='배경 거리는 64×64 흑백 영상에서 GT bbox 외부의 평균·표준편차·수평/수직 절대차 4개를 데이터셋 내 표준화한 Euclidean 거리다. 배경이 20% 이상 남고 최근접 이웃과 GT 클래스를 공유하는 경우만 같은 클래스 무작위 대조와 비교했다(seed 20261122, '+', '.join(f"{x['dataset']} {x['images']}장" for x in bg_control)+'). bbox에는 배경도 있고 작은 미주석 결함은 배경에 남을 수 있으며, 저해상도와 마스크 경계의 한계가 있다.\n\n'
cause+='반대 증거: 특히 NEU의 최근접 이웃 99.76%가 어떤 GT 클래스를 공유하며, 무조건 “배경만 본다”는 해석과 맞지 않는다. 배경 기술량 유사성은 클래스 내부에서도 존재하지만 결함·촬영 조건이 함께 변하는 관찰자료이므로 어느 쪽이 선택에 원인이었는지 분리되지 않는다. 다음 최소 검증은 배경만 바꾸는 동일 이미지 대조. **판정: 배경과 특징의 연관은 관찰; 배경 지배/원인은 가설.**\n\n'
cause+='!['+'NEU neighbors'+']('+(OUT/'figures/NEU-DET_train_neighbors.png').as_posix()+')\n\n!['+'GC10 neighbors'+']('+(OUT/'figures/GC10-DET_train_neighbors.png').as_posix()+')\n\n'
cause+='### H3. 클래스 이미지 수 증가가 AP 상승을 설명하는가\n\n'
cause+='관찰: NEU scratches +50장/AP +4.33%p, scale −44.8장/AP −4.07%p는 방향이 같다. 그러나 GC10 punching hole은 +36.2장인데 AP +0.02%p, waist folding은 −14.6장인데 +6.01%p로 단순 장수 설명의 반례다. '+link(DATA/'selected_bbox_geometry.csv')+'는 동일 클래스의 bbox 상대 면적·종횡비·중심 위치를 seed/방법별로 담았다.\n\n'
cause+=table(['클래스','R5 상대 bbox 면적 중앙값 평균(Random→FF)','R5 박스 개수 평균(Random→FF)'],[[name,f"{avg(geometry,'area_median',method=RA,**{'class':name}):.4f} → {avg(geometry,'area_median',method=FF,**{'class':name}):.4f}",f"{avg(comp,'cumulative_boxes',method=RA,round=5,**{'class':name}):.1f} → {avg(comp,'cumulative_boxes',method=FF,round=5,**{'class':name}):.1f}"] for name in ['scratches','rolled-in_scale','crazing','crease','waist_folding','punching_hole']])
cause+='반대 증거: 면적 중앙값 차이만으로 좋은 표본·나쁜 표본을 판별하지 못하며 AP는 클래스 간 학습 공유·표본 난도·학습 변동의 영향을 받는다. 대표성·난도는 현재 수치로 검증되지 않았다. 다음 검증은 새 학습에 앞서 고정 이미지 대조(H2)를 먼저 한다. **판정: 장수/AP 동반 변화는 관찰, 장수의 인과 효과는 미검증.**\n\n'
cause+='### H4. R0/학습 변동·유입 시점·포화로도 설명 가능한가\n\n'
cause+='관찰: 공통 R0와 seed가 대응되어 초기 집합 차이를 전략 간 제거했고 Random/R0 PCG64 순서 60개 파일도 정확 재현했다. 획득 시드와 학습 시드는 묶여 있으므로 두 변동 원인을 따로 추정할 수 없다. GC10 waist folding의 R5 AP 대응차는 '+', '.join(f'{v:+.2f}' for v in class_lookup['GC10-DET','waist_folding']['R5_AP_delta']['values'])+'%p로 SD 10.55%p, 전 구간 차이는 −0.34%p다.\n\n'
trajectory=[]
for ds,name in [('GC10-DET','waist_folding'),('NEU-DET','scratches'),('NEU-DET','rolled-in_scale')]:
    trajectory.append([name,*[f"{avg(comp,'cumulative_images',dataset=ds,method=FF,round=r,**{'class':name})-avg(comp,'cumulative_images',dataset=ds,method=RA,round=r,**{'class':name}):+.1f}" for r in range(6)]])
cause+=table(['클래스 누적 장수 차이','R0','R1','R2','R3','R4','R5'],trajectory)
physical_lookup={(x['model']['dataset'],x['model']['method'],x['model']['pair'],x['model']['round']):x for x in physical}
waist_ap=[]
for r in range(6):
    meth0='SHARED_R0' if r==0 else FF;meth1='SHARED_R0' if r==0 else RA
    waist_ap.append(mean(100*(physical_lookup['GC10-DET',meth0,p,r]['per_class'][9]['AP50_95']-physical_lookup['GC10-DET',meth1,p,r]['per_class'][9]['AP50_95']) for p in range(1,6)))
cause+='waist folding의 라운드별 AP 차이(%p)는 '+', '.join(f'R{r} {v:+.2f}' for r,v in enumerate(waist_ap))+'다. R5 하나만으로 전 구간을 대표하면 해석이 달라진다. 원장: '+link(DATA/'curves_by_pair.csv')+'와 원본 per_class 기록.\n\n'
cause+='반대 증거/미확인: NEU가 절대 mAP가 높다는 것만으로 포화를 주장할 수 없다(Full−FF R5 차이 NEU 3.61%p, GC10 1.59%p). 모든 라운드는 같은 공식 pretrained에서 cold start하므로 “유입 시점”은 학습의 연속 누적 효과가 아니라 각 예산에서의 집합 구성 차이를 뜻한다. 다음 검증은 기존 seed별 궤적을 함께 제시하고 H2 진단을 먼저 한다. **판정: 종점 선택·5쌍 변동은 실제 경쟁 설명; 포화 원인 단정은 미지지.**\n\n'
cause+='### H5. GT 오류·중복·클래스 불균형이 주원인인가\n\n'
cause+=table(['데이터셋','Train/Valid/Test','Train 의미 연결 component 수','잘못된 bbox 형식/범위','Train 바이트 동일 이미지 중복'],[[c['dataset'],f"{c['train']}/{c['dev']}/{c['test']}",c['train_components'],c['invalid_bbox_images'],c['train_duplicate_image_hashes']] for c in checks])
cause+='관찰: Train 2,862개 이미지·라벨의 해시와 크기, bbox 형식/범위를 전수 검사했다. Train/Valid/Test 파일명 ID 겹침과 Train/Valid component 겹침은 0이다(Test는 파일명만 읽음). 의미 연결 component 안의 유사 이미지들은 남아 있어 이미지 수가 곧 독립 표본 수는 아니다. GT의 실제 누락·오분류·경계 정확성은 전수 의미 검수를 하지 않았다.\n\n'
cause+=table(['데이터셋','R5 다중 클래스 비율 Random/FF','R5 다중 박스 비율 Random/FF'],[[ds,'/'.join(f"{100*avg(comp,'multi_class_image_fraction',dataset=ds,method=m,round=5,**{'class':'inclusion'}):.2f}%" for m in [RA,FF]),'/'.join(f"{100*avg(comp,'multi_box_image_fraction',dataset=ds,method=m,round=5,**{'class':'inclusion'}):.2f}%" for m in [RA,FF])] for ds in cfg['datasets']])
cause+='반대 증거: NEU 관심 세 클래스의 pool 포함 이미지 수가 모두 210장인데도 FF의 선택량은 29.4~121장으로 벌어진다. 따라서 pool의 단순 클래스 장수 불균형만으로 선택 차이가 설명되지는 않는다. GC10 crease는 pool 37장 중 FF 평균 27.4장(74.05%)을 선택해 희귀 클래스도 반드시 배제되는 것은 아니다. 다음 검증은 과도한 인과 주장 없이 원본 대조를 유지한다. **판정: 단순 파일 중복/형식 오류는 미발견; 의미 GT 품질·유사도/난도 영향은 미확인.**\n\n'
cause+='### H6. Entropy 미검출·패치 예비 결과가 대안 설명인가\n\n'
cause+=table(['데이터셋','50회 중 해당25회 미검출 비율 범위','선택된 미검출 이미지 수'],[[ds,f"{100*min(vals(entropy,'no_prediction_fraction',dataset=ds)):.2f}~{100*max(vals(entropy,'no_prediction_fraction',dataset=ds)):.2f}%",sum(vals(entropy,'selected_zero_detection',dataset=ds))] for ds in cfg['datasets']])
cause+='관찰: Entropy의 미검출=0 점수와 ranking/진단의 미검출 수 및 상위 선택 ID를 50회 직접 대조했다. 경계 동률에 의한 선택 비율은 모두 0이다. 이는 Entropy가 어려운 미검출 표본을 후순위로 둘 가능성이 있다는 근거지만, **FF−Random**의 데이터셋 차이를 Entropy 규칙으로 설명할 수는 없다. '+link(DATA/'entropy_diagnostics.csv')+'의 `no_prediction_fraction`, `cutoff_score`, `selected_zero_detection` 참조.\n\n'
cause+=table(['항목','이전 GC10 Global–Local 예비','최종 170모델'],[
['데이터/평가','Train1604 중 R5 561 / dev343','GC10 Train1604, dev344, Test343'],
['방법','기존 FF에서 43장 교체, 지역4×4 기반','전역 CLS FF, R0~R5'],
['검출기','YOLOv8n','YOLO26s'],
['학습','100epoch, batch8, AMP on, cos_lr off','200epoch, batch32, FP32, cos_lr on'],
['seed','획득2026091901·학습2026091900 1쌍','획득2026102401~05·학습2026102501~05 5쌍'],
['기존 결과','dev mAP50-95 26.438115→22.939372%, −3.498743%p','본 문서의 nAULC/R5 기록'],
['근거 수준','이전 캠페인 자료','원본으로 재계산']])
cause+='근거: '+link(patch/'config/common_args.json')+', '+link(patch/'evidence/BASELINE_LINK.json')+', '+link(patch/'FINAL_SUMMARY.json')+'. 별도의 24장 지역 신호 실험은 bbox 포괄률이지 탐지 AP 개선이 아니다. 반대 증거: 패치의 지역 정보가 존재해도 선택·탐지 성능이 좋아진다는 보장은 없고 예비 dev 결과는 하락했다. 다음 최소 검증은 새로운 패치 방법 학습 대신 H2의 작은 기전 진단이다. **판정: Entropy 제약과 패치 하락은 확인; 최종 CLS 결과와 동등 비교/패치 우월성 주장은 불가.**\n\n'
cause+='**자료 수준과 한계:** 성능표·선택 ID·이미지·라벨·최종 특징은 원본 확인 및 원본으로 재계산, FF 순간 거리·kNN/군집·배경 기술량은 이번 재구성/파생 진단, 공개 POSTHOC는 파생 집계만 확인, 10월16일 패치는 이전 캠페인 자료다. 12개 label-free Voronoi 군집의 중심 ID·선택률은 '+link(DATA/'cluster_selection.csv')+'에 보존했으며 군집을 새 방법 선정이나 Test 기반 튜닝에 쓰지 않았다. 이미지 수와 AP의 상관을 인과 증명으로 사용하지 않았다.\n'
md('03_원인분석.md',cause)

proposal=intro+'''**제안은 한 건: 고정 Train 표본의 배경 변경에 대한 CLS 민감도 진단. 이번에는 실행하지 않았다.**

현재 원본 선택 ID·최종 CLS·ID 매핑은 복구가 필요 없을 정도로 확보됐다. 다음에 확인할 빈틈은 “희소도가 다른 이유 중 배경의 기여가 얼마나 있는가”다. 새 YOLO 학습이나 패치 방식 비교보다 먼저 이 작은 진단을 권한다.

1. **표본과 설정 사전 고정:** NEU scratches/scale/crazing 및 GC10 punching_hole/crease/waist_folding 각10장, 총60장. 이미 저장된 pair1 R5 선택의 사후 분석 표본으로, 각 클래스에서 기존 10NN 거리의 5분위마다 canonical ID 순 2장을 뽑는다(겹치는 클래스의 동일 이미지는 중복 작업하지 않고 목록에 표기). Test/성능값으로 표본을 고르지 않는다.
2. **변경 요인은 배경 처리 한 가지:** 원본과 bbox 합집합 바깥만 고정 RGB [124,116,104]로 바꾼 동일 이미지를 짝 비교한다. 원본도 동일 장치에서 한 번 재추출해 기존 Blackwell 캐시와의 장치 차이를 분리한다. GT 사용은 이미 확정된 선택 뒤의 기전 진단에만 허용하고 획득 알고리즘에 공급하지 않는다.
3. **유지 조건:** 같은 최종 Train split, pair1 R0/seed 매핑, DINOv2-small revision·가중치 해시, 518 리사이즈·패딩·정규화·CLS·FP32·TF32 off를 유지한다. 원본과 변경본의 cosine drift, 동일 클래스 최근접 이웃 유지율, 고정 R0에 대한 최근접 거리 변화를 보고한다. 모든 원본 특징 reference는 동결하며 새 방법을 선택하거나 Test를 다시 평가하지 않는다.
4. **해석 한계와 Valid:** bbox는 결함 픽셀 마스크가 아니고 배경 지우기는 분포 밖 인공 경계를 만든다. 변화가 크더라도 배경이 최종 AP 하락의 원인이라고 결론내리지 않는다. 이 건은 선택 이후의 표현 진단으로 새 검출기/선택법의 성능 비교가 아니므로 새 학습·Valid AP 비교도 하지 않는다. 진단 이후 방법 개발로 넘어가면 별도 승인된 동일 split·R0·seed·학습 조건의 단일 요인 비교를 Valid에서 해야 하며 Test는 후보 선정에 쓰지 않는다.
5. **RTX3070 8GB 계획:** 특징 추출 batch1, gradient accumulation 해당 없음(학습 없음), 동시 GPU 작업 없음. 과거 동일 DINO 추출의 로컬 기록에서는 peak allocated 228,627,968 bytes, reserved 247,463,936 bytes였으나 이번 설정/런타임과 같다고 보장할 수 없어 총 프로세스 VRAM 계획 상한을 보수적으로 2GB로 둔다. 초과하면 자동 batch 변경/재시도 없이 멈춘다. 소규모이지만 신규 임베딩 작업이므로 이번 범위 밖이며 승인 전 실행하지 않는다.

**학습 동등성:** 최종 YOLO 학습은 batch32·nbs64·FP32·200epoch였다. batch8과 accumulation8로 명목 batch64를 맞추어도 BatchNorm·optimizer update·warmup·수치 경로까지 같아지지 않으므로 RTX3070에서 동등 재현이라고 약속하지 않는다. 이 한 건은 학습을 하지 않으므로 그런 변경을 도입하지 않는다.

성공 기준은 고정 이미지의 배경 변경이 CLS/이웃/고정 R0 거리에서 얼마나 큰 변화를 만드는지 기록하는 것이다. 변화가 작거나 일관되지 않으면 배경 가설을 낮추고 그대로 보고한다. 결과를 보고 새 변형을 반복 탐색하지 않는다.

'''
proposal+='예상 메모리 근거는 '+link(ROOT/'research_extensions/gc10_patch_full_20261016_01/STATUS.json')+'의 이전 추출 기록이며, 단일 실험에 대한 보장값이 아니다. 원본·최종 Test·학습 로그는 계속 보존한다.\n'
source(ROOT/'research_extensions/gc10_patch_full_20261016_01/STATUS.json','이전 캠페인 자료','GC10 patch feature extraction / 20261016')
md('04_최소추가검증_제안.md',proposal)

put('source_manifest.json',list(known.values()))
extra_integrity={'new_receipt_and_patch_files_unchanged':all(sha(p)==e['sha256'] for p,e in known.items() if p not in {x['path'] for x in manifest}),'original_post_analysis_integrity':integrity['all_recorded_sources_unchanged'],'receipt_audit_pass':True,'Random_R0_replay_pass':True,'metric_summary_match':True,'all_five_reports_present':all((OUT/f).exists() for f in ['00_요약.md','01_원본파일_확보현황.md','02_수치_대조.md','03_원인분석.md','04_최소추가검증_제안.md'])}
put('supplementary_integrity.json',extra_integrity)
print('REPORTS COMPLETE',extra_integrity,'background controls',bg_control,flush=True)
