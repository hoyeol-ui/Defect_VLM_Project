# Patch-FF · LR-AL 연구개발 기록

2026년 11월 26~27일의 방법론 탐색 코드와 결과이다. 기존 Test를 개발에 사용하지 않았다. 개발용 Valid로 성능을 측정하고 후속 후보도 선택했다. 방법의 독창성 및 일반적인 성능 우위는 아직 확정되지 않았다.

## 자료 바로 보기

* [최신 결과보고서 HTML](analysis_outputs/patch_lr_al_20261126/결과보고서.html)
* [30 epoch · 두 데이터셋 · 두 시드 곡선](analysis_outputs/patch_lr_al_20261126/curves30.png)
* [무보정·절반 보정 150 epoch 비교](analysis_outputs/patch_lr_al_20261126/curves150.png)
* [Track A·B 수치 원장](analysis_outputs/patch_lr_al_20261126/summary.json)
* [두 공간의 부족분을 이용한 후속 규칙](analysis_outputs/patch_lr_al_20261126/two_view_results.json)
* [설정과 변경 이력](analysis_outputs/patch_lr_al_20261126/protocol.md)
* [선행연구와 차별화 검토](analysis_outputs/patch_lr_al_20261126/prior_work.md)
* [기존 8 epoch 실험 전체 결과](analysis_outputs/density_utility_20261126/results.json)
* [11월 22일 원인 분석](analysis_outputs/codex_3070_20261122/03_원인분석.md)

HTML은 같은 폴더의 이미지와 함께 내려받아 브라우저로 열 수 있다.

## 주요 관측

같은 초기 라벨 집합에 10장을 추가한 30 epoch 마지막 Valid mAP50–95(%)이다.

| 데이터셋 | 시드 | Random | Entropy | CLS-FF | Patch-FF | CLS·패치 결합 |
|---|---|---|---|---|---|---|
| GC10 | 1 | 18.132 | 18.971 | 19.803 | 19.396 | 18.673 |
| GC10 | 2 | 21.258 | 20.417 | 22.596 | 19.089 | 20.015 |
| NEU | 1 | 24.254 | 22.559 | 20.471 | 22.923 | 24.840 |
| NEU | 2 | 26.341 | 27.187 | 24.287 | 25.688 | 25.612 |

Patch-FF와 CLS-FF의 상대 효과는 두 시드에서 데이터셋별 방향이 같았다. 주변 특징의 보정 강도를 바꾸면 첫 시드의 데이터셋 간 효과가 달랐고, NEU의 무보정·절반 보정 차이는 두 번째 시드와 150 epoch에서 뒤집혔다. 클래스별 오류와 각 방법만 포착한 정답 박스도 기록했다.

LR-AL은 같은 R0에서 처리·대조 모델에 각각 40회 업데이트를 적용한다. 첫 5장으로 생긴 미라벨 후보의 출력 변화와 반전 일관성, 대표성으로 두 번째 5장을 선택하고 공식 사전학습 가중치부터 15 epoch 학습한다.

| 두 번째 5장 규칙 | GC10 | NEU |
|---|---|---|
| 대표성 | 13.369 | 14.999 |
| 불확실성 | 10.922 | 10.809 |
| 불확실성·대표성 | 12.839 | 14.629 |
| LR-AL | 12.839 | 15.389 |

GC10의 LR-AL과 불확실성·대표성은 같은 집합을 골라 학습을 공유한다. NEU의 LR-AL은 일부 결함의 누락을 줄였지만 전체 오탐이 늘고 다른 결함의 누락은 남았다. 방향성 반응 변형과 두 공간의 부족분을 이용한 후속 규칙도 유리한 결과와 불리한 결과를 모두 보관했다.

## 패키지와 실행

analysis_outputs 아래 다섯 폴더에 원래 상대 경로를 유지했다. 최신 개발 캠페인은 43개 논리 조건, 42개 물리 탐지 학습이다. 30 epoch 28회, 15 epoch LR-AL 관련 학습 8회, 150 epoch 2회, 15 epoch 두 공간 비교 4회이며 같은 집합을 고른 한 조건은 물리 학습을 공유한다. CPU 처리·대조 업데이트는 별도 기록이다.

코드, 선택 목록, 실행별 result.json·results.csv·args.yaml, 오류 분석, 실패·재개 로그를 포함한다. 초기 장치 불일치와 후속 함수 범위 오류는 수정 후 완료했고 해당 로그도 함께 보관했다.

원본 이미지·라벨 파일, 가중치, 중간 텐서 캐시는 로컬에 보관한다. 포함된 코드와 원장에는 참조 경로와 해시가 있다. 텍스트의 절대 작업 경로는 {WORKSPACE}로 치환했고 [MANIFEST.json](MANIFEST.json)에 원본·공개 파일 SHA256을 기록했다.

코드를 사용하려면 이 패키지의 analysis_outputs를 작업 폴더로 복사하고 기존 research_extensions/runpod_local_final_20261027_01/server_snapshot/runpod_200e_5seed_blackwell_entropy04 데이터·특징·가중치를 배치한다. JSON의 {WORKSPACE}를 작업 폴더 경로로 복원한다. lab.py, response_probe.py, lral.py, advance.py, two_view.py가 실행 코드다. 새 실행은 저장 결과와 겹치지 않는 경로에서 수행한다.

당시 환경은 RTX 3070, Torch 2.12.1+cu126, Ultralytics 8.4.90, Python 3.11이었다. 탐색은 imgsz 640, SGD, FP32, batch 8이다. 기존 200 epoch 캠페인의 batch 32와 차이가 있어 통계 반복으로 합치지 않았다.

원본 실행계획과 수정본 세 파일은 [documents](documents)에 보관했다. 그 뒤 수행한 실험의 최신 수치는 결과보고서와 JSON 원장에 있다.

## 전역·국소 학습 반응 적응형 통합 실험 추가

[통합 실험 보고서](analysis_outputs/adaptive_views_20261127/결과보고서.html) · [수치 원장](analysis_outputs/adaptive_views_20261127/summary.json) · [실험 설계](analysis_outputs/adaptive_views_20261127/protocol.md) · [추가 선행연구](analysis_outputs/adaptive_views_20261127/prior_work.md)

같은 첫 5장과 같은 업데이트량의 대조군을 사용하고, 반응 업데이트에서 제외한 기존 R0 라벨의 누락·오탐 변화로 전역·국소 비중을 정했다. 두 데이터셋에서 여섯 규칙을 15 epoch로 비교하고, 선택이 바뀐 GC10의 지역별 적응형과 고정 결합을 60 epoch로 비교했다. 같은 집합을 고른 조건은 학습을 공유해 논리 조건 14개, 물리 학습 11회다. 전체 가중치는 두 데이터셋 모두 약 0.49로 고정 결합과 같은 5장을 골랐다. 지역별 가중치는 GC10에서 한 장을 바꿨고 60 epoch에서 mAP 19.725%, 고정 결합은 19.863%였다. 누락과 오탐의 차이, 이웃으로 효용을 전달하는 데 생긴 실패도 함께 기록했다.
