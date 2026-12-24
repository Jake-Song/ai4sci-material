# 02 · 원자 구조로 흡착 에너지 예측하기

**Codex가 원자 배치만으로 에너지를 얼마나 잘 맞히는가? 이미 eSCN 예측이 있을 때 Codex의 수정이 오차를 더 줄이는가?** 같은 구조에 대해 다섯 방법이 각각 eV 단위의 숫자 한 개를 내고, 고정된 DFT 계산값으로 채점한다. 후보 선택, 공정 시뮬레이션, 다음 실험 제안은 없다. 01의 데이터는 사용하지 않는다.

[웹 대시보드](http://127.0.0.1:8765/property) · [오프라인 HTML](../../outputs/property/pilot/report.html) · [기록된 예측과 요청 해시](data/pilot.json)

### 2026-12-24 · Codex 추론 강도 비교

[기본 실험 max](../../outputs/property/max/pilot/report.html) · [공간 실험 max](../../outputs/property/max/spatial/report.html) · [조건별 차이](../../outputs/property/max/comparison.json) · [응답 기록](data/max.json)

기존 low 요청 80개의 해시를 검증한 뒤 gpt-6.3-astra의 effort를 max로 바꿔 다시 실행했다. 같은 CLI 0.180.0, 예시, 질의 묶음과 프롬프트를 사용했고 eSCN·RF·GP 예측은 고정했다. 원본과 재호출은 서로 다른 캐시를 사용했다. 아래 파일럿과 [공간 실험](SPATIAL.md)의 기존 수치는 low 기준이다.

| 평가 지표 | low | max |
|---|---:|---:|
| 64건 단독 예측 MAE (eV) | 1.3659 | 1.0049 |
| 단독 예측 절대 오차 중앙값 (eV) | 0.9988 | 0.5945 |
| 단독 예측 RMSE (eV) | 2.4077 | 2.4380 |
| 단독 예측 Spearman | 0.7660 | 0.9024 |
| eSCN + Codex MAE (eV) | 0.4625 | 0.4596 |
| 원본 재호출 시 평균 절대 변화 (eV) | 0.3889 | 0.2905 |
| 원자 순서 변경 시 평균 절대 변화 (eV) | 0.5491 | 0.4903 |
| 회전 / 이동 시 평균 절대 변화 (eV) | 0.4472 / 0.4214 | 0.3252 / 0.3749 |
| 조성만 / 구조 요약만 / 전체 입력 MAE (eV) | 1.9337 / 1.5320 / 1.3731 | 1.5551 / 1.3085 / 0.9985 |
| 32쌍 첫 제시 / 순서 반전 / 두 번 모두 정답 | 28 / 27 / 25 | 32 / 32 / 32 |

- 단독 예측은 49건에서 개선됐다. MAE 차이(max − low)는 −0.3610 eV로, 질의 묶음 8개를 단위로 5,000회 복원 추출한 95% 구간은 −0.5618~−0.1638 eV였다. S001의 절대 오차가 14.86에서 17.53 eV로 커져 RMSE는 악화됐다. eSCN 단독 MAE는 0.4641 eV로, max 보정 효과의 95% 구간(−0.0195~+0.0071 eV)에 0이 포함됐다.
- 입력 비교에서는 원본과 재호출의 MAE를 평균해 전체 입력 기준으로 썼다. max에서 구조 요약에 좌표·격자·태그·주기 조건을 추가하면 MAE가 0.3100 eV 감소했다(95% 구간 0.0891~0.5242). 원자 순서 변경은 재호출보다 변화량이 0.1998 eV 컸다(0.0206~0.4161). 각 구간은 다중 비교 보정 전의 탐색적 추정이다.
- 32쌍은 배치 변화가 큰 사례로 DFT 차이 중앙값이 3.22 eV였다. 순서를 바꾼 재평가는 같은 쌍이다. 작은 차이의 판별력은 추가 검증이 필요하다.
- 채점한 80개 응답의 추론 토큰은 low 7,435개, max 1,645,439개였다. 병렬 처리 중 취소한 중복 호출 2건의 사용량은 제외했다.

전용 환경에서 `outputs/property/.venv/bin/python labs/02_property/effort.py --replay`로 두 조건의 요청 해시를 검증하고 보고서를 재생한다. `--replay`를 빼면 max 캐시에 없는 요청을 실제로 실행한다.

### 후속 실험 · 공간 구조 이해

[실험 설계와 결과](SPATIAL.md) · [웹 대시보드](http://127.0.0.1:8765/property/spatial) · [오프라인 HTML](../../outputs/property/spatial/report.html)

같은 원자 배치 64건에 원자 순서 변경, 회전, 평행 이동을 적용하고 좌표·거리 정보도 단계적으로 제거했다. 추가 32쌍에서는 조성이 같은 두 배치 중 에너지가 낮은 쪽을 고르게 했다. 전용 환경에서 `outputs/property/.venv/bin/python labs/02_property/spatial.py --replay`로 보고서를 재생할 수 있다.

## 한 건이 흘러가는 과정

1. [OC20 S2EF](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md)의 한 시점에서 격자, 주기 조건, 원소, 원자별 3차원 위치(Å), 표면 구분 태그를 복사한다. 힘, 총에너지, 기준 에너지, 시스템 ID와 프레임 번호는 예측 입력에서 제외한다.
2. [구조 특징 코드](../../common/geometry.py)가 구조에서 원소별 개수, 원자번호 평균, 흡착종 내부 거리, 표면까지의 최근접 거리 통계, 3 Å 이내의 흡착종·촉매 원자쌍 수를 계산한다. 거리는 주기 경계를 고려한다. 입력에 없는 원소의 개수는 0이다.
3. 다음 다섯 방법이 모든 평가 구조를 동일한 순서로 예측한다. 평가 중 정답이나 이전 묶음의 오차를 알려 주지 않는다.

| 방법 | 평가 구조에서 보는 정보 | 학습과 예측 방식 |
|---|---|---|
| Meta eSCN | 원자 종류와 좌표, 격자와 주기 조건 등으로 만든 그래프 | OC20 2M 가중치 고정. 에너지 출력의 정규화를 체크포인트의 평균과 표준편차로 해제 |
| Codex | 전체 구조와 계산한 구조 특징 | 학습 예시 32건의 특징과 정답을 문맥에 제공 |
| eSCN + Codex | Codex와 같은 정보에 해당 구조의 eSCN 예측 한 값 추가 | eSCN 값을 유지하거나 수정해 최종 에너지를 출력 |
| Random Forest | 구조 특징 | 같은 32건으로 회귀 트리 512개를 학습해 평균 예측 |
| Gaussian Process (GP) | Random Forest와 같은 구조 특징 | 같은 32건으로 회귀한 사후 평균을 출력. 학습 데이터로만 표준화하고 Matérn 5/2 커널과 백색 잡음 사용 |

4. 모든 예측을 모은 뒤 다음 식으로 계산한 정답과 비교한다. 원본의 총에너지에서 같은 행의 OC20 기준 에너지(흡착종이 없는 표면과 기체 기준)를 뺀다.

~~~text
E_target = E_DFT(current structure) − E_reference     [eV]
MAE      = mean(abs(E_prediction − E_target))        [eV]
~~~

예를 들어 S002의 DFT 값은 −2.63662 eV다. eSCN은 −2.63884 eV로 절대 오차가 0.00222 eV였고 결합 방식은 −2.61200 eV로 오차가 0.02462 eV였다. 웹 화면에서 표의 모델을 고른 뒤 산점도의 점을 누르면 해당 원자 구조와 다섯 예측을 볼 수 있다.

이 값은 원자 배치가 바뀌어 가는 중간 상태도 포함하는 **계산값**이다. 최종적으로 안정된 구조의 에너지나 실험실 측정값에 대한 성능은 검증하지 않았다.

## 2026-12-24 파일럿 결과

각 열은 같은 구조에 대한 오차다. MAE, 절대 오차 중앙값, RMSE의 단위는 eV이며 작을수록 좋다. Spearman 순위 상관은 1에 가까울수록 에너지 순서가 일치한다.

| 방법 | 전체 MAE | 기존 분포 MAE | 새 흡착종·촉매 MAE | 전체 중앙값 | 전체 RMSE | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| eSCN + Codex | 0.4625 | 0.5509 | 0.3741 | 0.1235 | 1.4964 | 0.9478 |
| Meta eSCN | 0.4641 | 0.5533 | 0.3750 | 0.1236 | 1.4970 | 0.9489 |
| Codex | 1.3659 | 1.6545 | 1.0773 | 0.9988 | 2.4077 | 0.7660 |
| Random Forest | 2.1770 | 2.5402 | 1.8139 | 1.6592 | 3.7522 | 0.4895 |
| GP | 2.1834 | 2.6061 | 1.7607 | 1.5853 | 3.8351 | 0.4425 |

- **결합 효과는 불확실하다.** 결합 MAE에서 eSCN MAE를 뺀 값은 −0.00164 eV다. 같은 8건씩 묶인 질의 8개를 단위로 5,000회 복원 추출한 95% 구간은 −0.00616~+0.00104 eV다. 질의 묶음이 적어 탐색적인 추정이다. Codex가 eSCN 예측을 0.01 eV 넘게 바꾼 경우는 7/64건이다.
- **표본에 따라 평균이 크게 달라진다.** S001은 DFT 22.71163 eV, eSCN 11.76258 eV로 오차가 10.94905 eV다. 이 구조를 포함한 64건을 모두 채점했다. 새 흡착종·촉매에서 더 쉽게 예측할 수 있다고 해석하기 어렵다.
- **사전 학습량이 다르다.** eSCN은 [FAIR-Chem의 공개 체크포인트](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/models.md) 중 eSCN-L4-M2-Lay12-S2EF-OC20-2M을 사용했다. 파라미터 36,112,896개이며 추가 학습은 없다. Codex의 사전 학습 중 공개 데이터 노출 여부는 확인할 수 없다. 이 비교는 주어진 설정에서 각 방법의 예측 성능을 보여준다.

### RF와 GP의 학습량만 바꾼 추가 비교

동일한 평가 64건에 대해 첫 8건에서 시작해 기존 학습 예시를 포함하도록 늘렸다. 위의 32건 비교를 마친 후 추가로 실행했다. 다른 방법에 추가 정답을 전달하지 않았다.

| 전체 MAE (eV) | 8건 | 32건 | 128건 | 512건 | 2,048건 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 2.3205 | 2.1770 | 1.8812 | 1.8590 | 1.5921 |
| GP | 2.3744 | 2.1834 | 1.9990 | 1.7530 | 1.5665 |

## 표본과 격리

- 정답을 보지 않고 시드 42로 각 공개 압축 파일의 첫 완전한 묶음 5,000건에서 추출한다. 학습은 train_200K의 0번 파일, 기존 분포 검증은 val_id의 16번 파일, 새 흡착종·촉매 검증은 val_ood_both의 0번 파일이다. 예비 동작 확인에 사용한 val_id 첫 시스템은 제외했다. 같은 시스템은 한 번만 뽑고 동일한 원자 배치의 중복을 검사한다.
- 기존 분포는 학습 분포에 있는 흡착종과 촉매 조성의 별도 시스템 32건이다. 새 흡착종·촉매는 두 가지가 모두 OC20 학습 분포 밖인 32건이다. [OC20 논문](https://arxiv.org/abs/2010.09990)의 정의를 따른다. 일부 공개 검증 자료를 뽑은 파일럿이며 공식 테스트 점수로 사용할 수 없다.
- [Codex 호출](codex_predict.py)은 gpt-6.3-astra, effort low, Codex CLI 0.180.0으로 진행했다. 단독과 결합을 같은 8건씩 묶어 각 8회 호출했다. 한 묶음 안에서 입력 구조들은 서로 보인다. 각 호출은 별도 임시 폴더와 새 일회성 세션을 쓰며 사용자 설정, 메모리 읽기, 검색, 하위 에이전트를 비활성화한다. 도구 사용 이벤트, 중복 키, 누락, 비수치·비유한 예측이 있으면 실행을 중단한다.
- RF와 GP는 학습에서 나타난 특징 이름만 벡터화한다. GP의 길이 척도는 분산이 양수인 특징 수의 제곱근, 잡음 분산은 0.1로 고정한다. 검증 정답으로 하이퍼파라미터를 조정하지 않는다.
- eSCN의 무작위 국소 좌표계는 구조마다 시드를 재설정한다. 단독과 결합 양쪽에서 같은 eSCN 값을 사용한다.

## 실행

저장소 루트에서 실행한다. 01과 별도로 Linux x86-64, Python 3.11, CPU 환경을 사용한다.

~~~sh
test -x outputs/property/.venv/bin/python || uv venv --python 3.11 outputs/property/.venv
uv pip install --python outputs/property/.venv/bin/python -r labs/02_property/requirements.txt
~~~

**기록한 결과 재생**은 Codex 계정과 모델 가중치 없이 가능하다. 첫 실행에서 공개 OC20 원본 세 파일의 앞부분 각 10 MiB를 받아 SHA-256으로 검사한다. [재생 코드](replay.py)가 원본 구조, 기준값, 16개 요청의 프롬프트·옵션·스키마 해시를 대조하고 보고서를 생성한다. 저장해 둔 예측을 사용하므로 모델의 새 응답을 검증하는 과정은 포함하지 않는다.

~~~sh
outputs/property/.venv/bin/python labs/02_property/replay.py
# 생성된 outputs/property/pilot/report.html을 열거나 기존 SDL 서버를 사용
.venv/bin/python dashboard.py --port 8765
~~~

**직접 추론**에는 Codex CLI 로그인이 필요하다. [공식 가중치](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_03/s2ef/escn_l4_m2_lay12_2M_s2ef.pt) 약 145 MB를 내려받는다. 캐시에 없는 Codex 요청은 공개 학습 예시와 평가 구조를 전송하고 사용량을 소모한다. 최초 파일럿의 16회 요청에서 입력 478,024토큰, 출력 2,268토큰을 사용했다.

~~~sh
outputs/property/.venv/bin/python labs/02_property/benchmark.py --curve 8 32 128 512 2048
outputs/property/.venv/bin/python labs/02_property/benchmark.py --without-codex --output outputs/property/offline
outputs/property/.venv/bin/python -m unittest discover -s labs/02_property -v
~~~

- 기본값은 학습 예시 32건, 검증 분할당 32건, 한 번에 8건이다. --shots 0은 학습 예시 없이 eSCN과 두 Codex 방식을 비교하며 RF·GP는 빠진다. --curve는 RF·GP의 별도 추가 학습량을 지정한다.
- 기본 전체 실행은 outputs/property/pilot, Codex 제외 실행은 outputs/property/offline에 저장한다. 다른 설정은 --output으로 경로를 분리한다. 각 경로에 predictions.json, predictions.csv, metrics.json, learning_curve.json과 독립 실행형 report.html이 생성된다. 파일럿을 재생하면 기본 경로의 이전 보고서를 교체한다.
- 같은 요청에 대해선 outputs/property/cache에 저장한 예측을 재사용한다. Codex 요청 키는 CLI 버전, 옵션, 출력 스키마와 전체 프롬프트를 포함한다. 모델 서비스의 향후 출력은 달라질 수 있다. 기본 단위 테스트는 외부 서비스를 호출하지 않는다. 원본 파일이 캐시에 있을 때만 실제 가중치와 요청 해시 재구성 테스트까지 실행한다.

자료는 Chanussot 외의 [Open Catalyst 2020](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md)에서 발췌해 에너지 기준을 변환하고 모델 예측을 추가했다. 원본 데이터의 라이선스는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이다. 모델은 Passaro와 Zitnick의 [eSCN](https://arxiv.org/abs/2302.03655)을 사용했다.
