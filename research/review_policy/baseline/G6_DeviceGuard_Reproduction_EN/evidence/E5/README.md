# G6 DeviceGuard E5

결정에 필요한 수치와 해석은 `RESULTS_KO.md`에 있다. `tables/`에는 비교별 CSV, `results/`에는 날짜별 집계와 원본 파일 해시, `reproduce/`에는 실행 코드와 실험 전에 정한 조건을 담았다. 거래별 식별자, 점수와 개별 사기 라벨은 포함하지 않았다.

| 확인할 내용 | 파일 |
|---|---|
| 정책별 검토·포착·손실과 7일·30일 비교 | `tables/policy_outcomes.csv`, `tables/paired_policy_differences.csv` |
| 짧은 이력과 낮은 점수 공급량 | `tables/history_and_low_score.csv` |
| 평가 시기, 학습 건수, 시드 간 차이 | `tables/training_size_and_time.csv`, `tables/paired_training_effects.csv` |
| 단조 확률 변화와 날짜 내 라벨 재배치 | `tables/score_and_label_controls.csv` |
| 관계형 정보, 같은 날짜·기간 총량에서의 구제 및 손실 | `tables/relational_feature.csv`, `tables/relational_feature_whole_window.csv` |
| 공식 시험의 검토량, 일별 한도 | `tables/official_workload.csv` |
| 재학습 구간이 한 날짜 안에서 바뀔 때의 한도와 제외 민감도 | `results/boundary_caps.json` |
| 이전 이력 서버의 호출·마감·같은 검토량의 참고 수치 | `results/previous_routing_reference.json` |
| 낮은 점수를 장기간 유지한 모델, 재보정과 재학습 분해 | `tables/continuous_frozen_scarcity.csv`, `tables/calibration_versus_refitting.csv` |

## 집계만으로 검산

압축을 푼 최상위 폴더에서 아래 명령을 실행한다. 집계 재생에는 Python과 NumPy가 필요하다. 해시 검사는 표를 다시 쓰기 전에 실행한다. 환경에 따라 부동소수점의 마지막 자릿수나 줄바꿈 표현이 달라질 수 있다.

```bash
sha256sum -c SHA256SUMS
python reproduce/check_bundle.py
python reproduce/tables.py
python reproduce/followup_tables.py
```

## 거래 원자료부터 다시 실행

기존 G6 환경의 E3 동결 모델·코드와 E4 참조 집계가 필요하다. 사용한 환경은 Python 3.11.16, scikit-learn 1.5.2, NumPy 1.26.4, pandas 2.2.3이었다. `G6_DATA`는 기존 실행 자료의 루트, `G6_REPO`는 이전 G6 코드 체크아웃의 루트, `G6_E4`는 이전 E4 실행 디렉터리다. E4 결과 ZIP의 SHA-256은 `d674ff618b3a4f278d753c7687f439cacd75a7cad20436f9ca661f010326e490`이다. 거래 원본 해시와 패키지 버전은 `results/provenance.json`, 공식 시험 원본 해시는 `results/official.json`에 있다.

```bash
export G6_DATA="$HOME/.local/share/deviceguard-g6"
export G6_E4="$G6_DATA/e4_capacity_validation/locked_v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1 POLARS_MAX_THREADS=1
py="$G6_DATA/env/bin/python"
nice -n 12 "$py" -B reproduce/run_policies.py
nice -n 12 "$py" -B reproduce/size_time.py
nice -n 12 "$py" -B reproduce/relations.py
nice -n 12 "$py" -B reproduce/official_workload.py
nice -n 12 "$py" -B reproduce/followup.py
nice -n 12 "$py" -B reproduce/boundary_caps.py
"$py" -B reproduce/tables.py
"$py" -B reproduce/followup_tables.py
```

이전 실행 자료 중에서는 `e1_confirm/`, `e3_history/`, `data/ieee-fraud-detection.zip`, `e4_capacity_validation/fraud-ecommerce.zip` 및 E4의 `core.py`, `evaluate_policies.py`, `native.json`, `external.json`, `diagnostics.json`을 참조한다. E4의 기본 코드 경로와 로컬 체크아웃 위치가 다르면 실행 전에 `G6_REPO`를 실제 경로로 지정한다. 기존 모델과 실행 코드는 입력 해시 및 기존 검토·포착·손실 대조를 통과해야 한다.

## 표를 읽는 방법

`Q_shared`는 같은 과거 정보와 초기 행동을 적용한 조건부 정책, `simple_shared`는 같은 정보의 과거 손실로 A·B·C 중에서 고르는 정책, `simple_four`는 D도 선택할 수 있는 버전이다. `Q_legacy`와 `simple_legacy`는 과거 결과를 재현한다. `Q_shared_raw`는 두 정책의 이력 출처를 맞추되 최소 7일이 모이기 전의 Q 기본 행동을 유지한 중간 대조다. `delta`는 표에 적힌 앞 정책 값에서 비교 정책 값을 뺀 값이다.

`model_days`는 같은 점수 모델의 달력 날짜를 중복 제거한 수다. `parts`와 정책 선택 횟수에는 한 날짜에 인접 평가 구간이 갈라지는 경우의 두 부분이 각각 포함된다. 기존 동결 모델 구간의 일별 차이는 통계 계산 전에 날짜 단위로 다시 합쳤다. 구간 경계가 다른 모델로 바뀌면 그 모델 안에서 날짜 블록을 표집했다.

정책의 검토·포착·손실은 날짜별 도착 순서로 계산했다. `top_tp`는 평가 기간 전체를 동일 건수로 잘라 본 순위 진단이다. 관계형 실험의 `tp14`와 `tp15`는 정확히 같은 날짜별 자리를 사용한 결과, `online14`와 `online15`는 도착한 순서로 판단해 실제 검토량이 달라질 수 있는 결과다. `v7_gained/lost`는 단말과 기존 V7 서버가 함께 통과시킨 거래, `abc_gained/lost`는 단말이 통과시켰고 E4의 A·B·C도 모두 놓친 거래로 한정한다.

`provenance.json`의 모델 학습·보정 경계와 결과 파일의 날짜 번호는 정렬된 자료 내부의 위치다. `refit3/4/5`는 각각 30~40%, 40~50%, 50~60% 평가 구간을 가리킨다. 시간순 후기 검증에 과거 확정 라벨을 사용한 경우에도 실제 라벨의 가용 시각은 가정이다.
