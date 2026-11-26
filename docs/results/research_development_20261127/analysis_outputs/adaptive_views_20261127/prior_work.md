# 2026-11-27 · 학습 반응과 다중 표현의 선행연구

| 연구 | 이번 방법과 겹치는 요소 | 이번 실험에서 구체화하는 차이 |
|---|---|---|
| [Active Learning with Multiple Views, JAIR 2006](https://usc-isi-i2.github.io/papers/muslea06-jair.pdf) | 여러 표현에서 학습한 모델의 불일치를 이용하는 co-testing, 약한 표현의 활용 | 동일 탐지기를 업데이트한 뒤 측정한 순수 증분 반응으로 고정 CLS·패치 공간 중 후속 라벨에 쓸 가중치를 정한다. 각 표현이 목표 개념을 충분히 학습할 수 있다는 가정은 두지 않는다. |
| [Active Deep Multi-view Clustering, IJCAI 2024](https://www.ijcai.org/proceedings/2024/0614.pdf) | 능동 질의와 학습 가능한 표현 가중치의 결합 | 동적 가중치라는 개념은 이미 존재한다. 이번에는 표현 학습 MLP 대신 추가 라벨 묶음의 처리·대조 반응과 기존 라벨의 누락·오탐 순변화를 가중치 근거로 사용한다. 탐지와 군집의 평가 목표도 다르다. |
| [Temporal Output Discrepancy](https://arxiv.org/abs/2212.10613) | 학습 전후 출력 차이로 미라벨 표본의 정보를 평가 | 두 업데이트 사이에 신규 라벨 유무만 달리한 모델을 둔다. 큰 차이를 바로 좋은 학습으로 해석하지 않고 이미 확보한 라벨의 TP·FP 변화로 표현별 효용을 추정한다. |
| [Online Choice of Active Learning Algorithms](https://www.jmlr.org/papers/v5/baram04a.html) | 피드백으로 다음 능동학습 전략을 선택 | 일반적인 적응형 전략 선택과는 중복된다. 작은 배치 하나에 대한 대조 보정 반응을 전역·국소 공간의 주변 사례에 연결하는 한 단계 구현을 비교한다. |
| [Automated Curriculum Learning](https://proceedings.mlr.press/v70/graves17a.html) | 학습 진척을 보상으로 다음 학습 과제를 조절 | 이미 라벨링한 자료의 훈련 순서 배정과 달리, 다음 미라벨 이미지 다섯 장에 쓸 라벨 예산을 배정한다. |
| [CALD](https://openaccess.thecvf.com/content/CVPR2022W/L3D-IVU/papers/Yu_Consistency-Based_Active_Learning_for_Object_Detection_CVPRW_2022_paper.pdf) | 증강 일관성과 위치 정보를 이용한 탐지 표본 선택 | 기존 LR-AL 대조군에 해당 신호를 유지한다. 신규 적응형 가중치의 근거는 같은 업데이트량에서 신규 라벨이 만든 정답 누락과 오탐의 순변화다. |

가중 결합, 다중 표현, 반응 피드백이라는 세 개념 자체를 최초 기여로 주장할 수 없다. 이번에 검증하는 조합은 금속 결함의 고정된 두 표현에서 실제 소량 라벨의 처리·대조 업데이트로 학습 필요성을 측정하고, 추가 라벨 비용 없이 이미 확보한 라벨로 좋은 반응과 오탐 확대를 구별해 다음 배치의 표현 비중을 정하는 것이다. 이 문헌 검토는 전면적인 중복 배제나 독창성 확정을 의미하지 않는다.
