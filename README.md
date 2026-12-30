# ADWIN 기반 재학습 전략 비교를 통한 침입탐지시스템의 Concept Drift 대응

[← 01 · 시계열 기반 앙상블 침입탐지](https://github.com/chchan0110/ids-ensemble-xai)　|　**IDS 연구 02**

> 최형찬, 곽찬희. 「ADWIN기반 재학습 전략 비교를 통한 침입탐지시스템의 Concept Drift 대응 연구」. *2025 한국디지털콘텐츠학회 추계종합학술대회 및 대학생논문경진대회 발표 논문집*, 2025.
>
> 📄 [논문 원문 (PDF)](https://drive.google.com/file/d/1zHi10ZOvza3bifuihx6DAC6Ravc3vMM2/view?usp=sharing)

KISTI 보안관제센터의 실제 운영 데이터를 이용해, ADWIN 드리프트 탐지에 기반한 누적 재학습과 슬라이딩 윈도우 재학습 전략의 성능과 비용을 정량적으로 비교했다.

**주요 결과**

- 두 재학습 전략 모두 평가 윈도우 17, 19, 21, 23에서 드리프트를 탐지해 총 4회 재학습
- 누적 재학습: 평균 F1 0.9262로 가장 높은 성능, 정적 모델 대비 F1 4.5%p, Recall 4.9%p 향상
- 슬라이딩 재학습: 평균 F1 0.9173, 총 재학습 시간 24.9분으로 누적 전략(87.9분)보다 3.5배 빠름

**Stack** Python, river (ADWIN), CatBoost, LightGBM, XGBoost (GPU), scikit-learn

---

## 1. 연구 배경

트래픽 패턴과 공격 유형이 시간에 따라 변하는 Concept Drift는 학습 시점과 운영 시점의 데이터 분포 불일치를 초래해 침입탐지 모델의 성능을 저하시킨다. 초기 학습 데이터에만 의존하는 정적 모델은 이러한 환경 변화에 적응하지 못한다.

Bifet과 Gavaldà(2007)는 데이터 스트림의 통계적 변화를 자동으로 감지하는 ADWIN(Adaptive Windowing)을 제안했고, Molina-Coronado 등(2023)은 안드로이드 악성코드 탐지에서 드리프트 탐지 기반 재학습이 주기적 재학습보다 효율적임을 보였다.

본 연구는 대규모 실제 IDS 데이터에서 드리프트 탐지 시 어떤 범위의 데이터로 재학습할지를 비교해, 계산 자원과 성능 요구사항에 따른 재학습 전략 선택 기준을 제시한다. 선행 연구([01](https://github.com/chchan0110/ids-ensemble-xai))에서 관찰한 시간에 따른 분포 변화가 출발점이다.

## 2. 데이터 및 실험 설계

KISTI 보안관제센터에서 2017년 1월부터 2018년 12월까지 수집한 IDS/IPS 보안 이벤트 25,435,949건을 사용했다. 시계열 순서를 보존해 100만 건 단위의 26개 윈도우로 분할했다.

| 윈도우 | 건수 | 용도 |
| --- | ---: | --- |
| 1 – 15 | 1,500만 | 초기 학습 |
| 16 – 23 | 800만 | 순차 평가 |
| 24 – 26 | – | 정탐 비율 0.05–0.1%의 극단 구간으로 평가 제외 |

전처리는 detectStart 타임스탬프 정렬, 시간 파생 변수(duration, hour, day_of_week 등) 생성, StandardScaler 및 OneHotEncoder 변환으로 구성했다.

## 3. 방법

### 3.1 Stacking 앙상블

CatBoost, LightGBM, XGBoost의 예측을 Logistic Regression 메타 학습기로 결합했다. 각 베이스 모델은 5-fold Stratified K-Fold 교차검증으로 Out-of-Fold 예측을 생성하고, 메타 모델은 이를 입력으로 학습한다. 재학습 시에도 같은 절차로 앙상블 전체를 다시 학습한다.

### 3.2 ADWIN 드리프트 탐지

ADWIN은 관측 윈도우를 두 서브윈도우로 나누어 평균을 비교하고, 통계적으로 유의한 차이가 있으면 드리프트로 판단한다. 본 연구에서는 각 평가 윈도우에서 샘플별 오분류 여부(0/1)를 ADWIN에 순차 입력해 오류율 변화를 감시했다. 드리프트가 감지되면 해당 윈도우 평가 직후 재학습하고, 갱신된 모델은 다음 윈도우부터 적용했다. ADWIN의 δ는 0.05, 경보 간 최소 간격은 2개 윈도우로 설정했다.

```mermaid
flowchart LR
    T["윈도우 1-15<br/>초기 학습"] --> M["Stacking 앙상블"]
    M --> E["윈도우 t<br/>예측 및 평가"]
    E --> A["샘플별 오분류 여부를<br/>ADWIN에 입력"]
    A -->|"변화 없음"| N["다음 윈도우"]
    A -->|"드리프트 감지"| R{"재학습 전략"}
    R -->|"Cumulative"| C["윈도우 1~t 전체로<br/>앙상블 재학습"]
    R -->|"Sliding"| S["최근 6개 윈도우로<br/>앙상블 재학습"]
    C --> N
    S --> N
    N --> E
```

### 3.3 비교 전략

| 전략 | 재학습 시점 | 학습 데이터 |
| --- | --- | --- |
| Static | 재학습하지 않음 | 윈도우 1–15 |
| Cumulative | 드리프트 감지 시 | 현재까지의 모든 윈도우 |
| Sliding | 드리프트 감지 시 | 최근 6개 윈도우 |

## 4. 실험 결과

### 4.1 평균 성능

평가 윈도우 16–23의 평균이다.

| 전략 | F1 | Accuracy | Precision | Recall | 총 재학습 시간 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static | 0.8816 | 0.9125 | 0.9487 | 0.8462 | – |
| Sliding | 0.9173 | 0.9288 | 0.9620 | 0.8962 | 24.9분 |
| Cumulative | **0.9262** | **0.9348** | **0.9808** | 0.8951 | 87.9분 |

누적 전략의 총 재학습 시간은 87.9분으로 슬라이딩의 24.9분보다 3.5배 길었으나, F1 차이는 0.9%p에 그쳤다.

### 4.2 윈도우별 F1 추이

![평가 방식별 F1 추이](assets/f1_by_window.png)

세로 점선은 드리프트를 감지해 재학습한 윈도우이다.

- 윈도우 17에서는 세 전략 모두 F1이 0.61 수준으로 하락했고, ADWIN이 이를 감지해 첫 재학습을 수행했다.
- 첫 재학습 직후인 윈도우 18에서는 누적(0.9870)과 정적(0.9821)이 슬라이딩(0.9303)보다 높았다.
- 윈도우 19에서 정적 모델의 F1이 0.7477로 크게 하락했을 때, 누적(0.9096)과 슬라이딩(0.8809)은 일정 수준 이상의 성능을 유지했다.
- 두 번째 재학습 이후 윈도우 20–21에서는 슬라이딩이 0.9936–0.9940으로 누적(0.9880–0.9899)보다 소폭 높았고, 윈도우 22–23에서도 0.9836–0.9576으로 누적(0.9821–0.9550)을 근소하게 앞섰다.

누적 전략은 장기 데이터 누적으로 안정성을 확보하고, 슬라이딩 전략은 최근 패턴을 반영해 단기 적응력이 높은 것으로 해석된다.

### 4.3 전략 선택 기준

| | Cumulative | Sliding |
| --- | --- | --- |
| 성능 | 평균 F1 최고 (0.9262), 장기적으로 안정적 | 최근 분포에 대한 적응이 빠름 |
| 비용 | 데이터 누적에 따라 재학습 시간 증가 | 학습 데이터 크기 고정, 3.5배 빠름 |
| 적합한 환경 | 계산 자원이 충분하고 성능이 우선인 경우 | 재학습이 잦거나 자원이 제한된 경우 |

## 5. 결론 및 향후 연구

ADWIN 기반 재학습은 두 전략 모두 정적 모델 대비 F1을 4–5%p 향상시켰다. 누적 전략은 성능이, 슬라이딩 전략은 계산 효율이 우수하므로 운영 환경의 자원과 성능 요구사항에 따라 선택할 수 있다.

향후 EDDM, HDDM 등 다른 드리프트 탐지 알고리즘과의 비교, 드리프트 유형별 최적 전략 선택 모델 개발, 온라인 학습을 통한 실시간 대응 연구를 진행할 예정이다.

## 코드 구성

| 스크립트 | 역할 | 출력 폴더 |
| --- | --- | --- |
| [`01_split_windows.py`](01_split_windows.py) | 탐지 시각 순 정렬 후 100만 건 단위 윈도우 분할 | `windows/` |
| [`02_preprocess.py`](02_preprocess.py) | 시간 파생 변수 생성, 초기 학습 윈도우 기준 전처리기 학습 | `features/`, `preprocessor/` |
| [`03_train_static_baseline.py`](03_train_static_baseline.py) | 초기 Stacking 앙상블 학습 및 정적 모델 평가 | `static_model/` |
| [`04_retrain_cumulative.py`](04_retrain_cumulative.py) | ADWIN 탐지 및 누적 재학습 | `results_cumulative/` |
| [`05_retrain_sliding.py`](05_retrain_sliding.py) | ADWIN 탐지 및 슬라이딩 윈도우 재학습 | `results_sliding/` |
| [`evaluation/summarize_strategy_means.py`](evaluation/summarize_strategy_means.py) | 전략별 평균 성능 집계 | `evaluation/` |
| [`evaluation/plot_window_metrics.py`](evaluation/plot_window_metrics.py) | 전략별 결과 병합 및 윈도우별 지표 시각화 | `evaluation/combined/` |

## 실행

원본 데이터(`training_set.parquet`)는 KISTI 비공개 데이터이므로 저장소에 포함하지 않았다. 데이터를 저장소 루트에 두고 순서대로 실행한다. 모델 학습은 CUDA GPU 환경을 기준으로 작성되었다.

```bash
pip install -r requirements.txt

python 01_split_windows.py --window-size 1000000
python 02_preprocess.py --train-windows "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
python 03_train_static_baseline.py --train-windows "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15" --eval-windows "16,17,18,19,20,21,22,23"
python 04_retrain_cumulative.py --delta 0.05 --grace-windows 2
python 05_retrain_sliding.py --delta 0.05 --grace-windows 2 --sliding-size 6
python evaluation/summarize_strategy_means.py
python evaluation/plot_window_metrics.py
```
