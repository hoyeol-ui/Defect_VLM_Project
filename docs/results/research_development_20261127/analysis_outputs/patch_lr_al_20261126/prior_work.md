# LR-AL과 가까운 연구

| 연구 | 이미 다뤄진 요소 | 이번 구현에서 검증할 차이 |
|---|---|---|
| [Huang 등, Temporal Output Discrepancy](https://arxiv.org/abs/2212.10613) | 서로 다른 최적화 시점의 출력 차이로 미라벨 사례의 손실을 추정하고 선택한다. 분류·분할에 적용했다. | 같은 시작점에서 같은 양을 학습한 대조군을 둔다. 같은 다섯 라벨의 상대 반응을 박스 단위로 계산하고 두 번째 묶음 선택에 사용한다. |
| [Freytag 등, Selecting Influential Examples](https://pub.inf-cv.uni-jena.de/pdf/freytag2014selecting.pdf) | 후보를 라벨링할 때 다른 입력에서 생길 모델 출력 변화의 기대값을 평가한다. | 이미 획득한 첫 묶음의 라벨로 실제 모델을 업데이트해 얻은 반응을 사용한다. |
| [Graves 등, Automated Curriculum Learning](https://proceedings.mlr.press/v70/graves17a.html) | 학습 진척을 보상으로 삼아 밴딧으로 다음 학습 과제를 배정한다. | 라벨 획득 예산이 있는 탐지에서 미라벨 이웃과 미방문 군집 사이의 두 번째 다섯 자리를 배분한다. |
| [Baram 등, Online Choice of Active Learning Algorithms](https://www.jmlr.org/papers/v5/baram04a.html) · [Bachman 등, Learning Algorithms for Active Learning](https://proceedings.mlr.press/v70/bachman17a.html) | 온라인 피드백으로 선택 전략을 갱신하거나 이전 질의에 대한 응답을 이용해 순차적 선택 정책을 학습하는 아이디어가 있다. | 이번 방법은 소량 첫 묶음의 처리·대조 모델이 미라벨 풀에 미친 반응을 직접 측정하며 별도 메타 학습을 요구하지 않는다. |
| [Yu 등, CALD](https://openaccess.thecvf.com/content/CVPR2022W/L3D-IVU/papers/Yu_Consistency-Based_Active_Learning_for_Object_Detection_CVPRW_2022_paper.pdf) | 원본·증강 예측의 일관성과 박스 정보를 이용해 탐지 이미지를 선택한다. | 반전 일관성을 잔여 불확실성과 반응의 방향을 해석하는 신호로 쓰고, 같은 불확실성을 사용한 비교군을 둔다. |
| [Kothawade 등, TALISMAN](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/4820_ECCV_2022_paper.php) | 표적 사례와 유사한 탐지 영역을 대표하는 집합을 선택한다. | 외부 표적 사례 없이 첫 소량 묶음에 대한 모델 반응에서 후속 관심 영역을 추정한다. |

출력 변화, 일관성, 대표성, 학습 진척 기반 선택은 각각 선행 방법과 중복된다. 이번 개발의 검증 대상은 금속 결함 데이터에서 **첫 5장의 대조 보정 반응**이 **같은 첫 5장·같은 불확실성·같은 탐색 기회**를 준 기준선보다 두 번째 5장의 학습 가치를 높이는지다. 이 문헌 대조만으로 최초성이나 결합의 독창성을 확정할 수 없다.
