# ai4sci-material · 01 원자 간 포텐셜

거리만 입력받는 신경망이 Lennard-Jones(LJ) 원자쌍의 에너지와 힘을 학습하고, 100개 원자의 운동을 얼마나 잘 재현하는지 확인하는 실험입니다. 학습과 검증에 쓰이는 값은 모두 해석식으로 생성합니다.

## 실행

저장소 루트에서 실행합니다. 이 작업 공간에는 CPU용 가상환경과 [실행 결과 보고서](outputs/lj/report.html)가 준비되어 있습니다. HTML 파일을 브라우저로 열면 외부 연결 없이 두 궤적을 함께 재생할 수 있습니다.

```sh
.venv/bin/python 01_atomic_potential/run.py
.venv/bin/python -m unittest discover -s 01_atomic_potential -v
```

새 환경에서는 먼저 다음 명령으로 의존성을 설치합니다. Python 3.13.7, PyTorch 2.9.1 CPU, Linux x86-64에서 검증했습니다.

```sh
uv venv --python 3.13
uv pip install -r requirements.txt
```

같은 출력 경로를 재사용하면 기존 결과를 덮어씁니다. 시간 간격을 절반으로 바꾸고 전체 물리 시간을 유지하는 비교 실험은 다음과 같이 실행합니다.

```sh
.venv/bin/python 01_atomic_potential/run.py --dt 0.001 --steps 6000 --stride 20 --output outputs/half_dt
```

## 실험 설계

1. [physics.py](01_atomic_potential/physics.py)에서 질량, 길이, 에너지, 볼츠만 상수의 기준값을 1로 둡니다. 정사각형 주기 경계에서 각 원자쌍의 가장 가까운 주기 이미지를 사용합니다.
2. [learn.py](01_atomic_potential/learn.py)는 두 원자의 거리 512개와 서로 다른 밀도 4종의 초기 배치에서 뽑은 이웃 거리 512개를 사용합니다. 신경망은 원자쌍 에너지와 반경 방향 힘을 함께 학습합니다. 입력은 거리의 역수를 선형 변환한 값이고 은닉층은 각각 16개 유닛을 가진 Tanh 두 층입니다. 최적화는 전체 데이터를 사용한 L-BFGS입니다.
3. [run.py](01_atomic_potential/run.py)는 학습에 쓰지 않은 시드로 10×10 격자에 작은 무작위 변위를 주고, 질량중심 운동을 제거한 초기 속도를 설정합니다. 기본 밀도는 0.7, 초기 온도는 0.35입니다. 두 모델은 같은 초기 상태에서 출발해 온도 조절 없이 독립적으로 3,000스텝을 진행합니다. 적분에는 [velocity Verlet](https://manual.gromacs.org/current/reference-manual/algorithms/molecular-dynamics.html)을 사용합니다.

원자쌍 에너지는 다음과 같습니다.

$$
U_{LJ}(r)=4(r^{-12}-r^{-6})S(r),\qquad
U_{MLP}(r)=f_\theta(3(1/r-0.8))S(r)
$$

두 모델은 거리 2부터 2.5 사이에서 같은 스위칭 함수 $S=1-10x^3+15x^4-6x^5$ 를 사용합니다. 여기서 $x$ 는 $(r-2)/0.5$ 를 0과 1 사이로 제한한 값입니다. 신경망의 반경 방향 힘은 자동미분으로 구한 $-dU_{MLP}/dr$ 입니다. 이를 원자 사이의 단위벡터에 곱해 두 원자에 서로 반대 방향으로 더합니다.

거리 0.85 미만에서 학습 범위를 벗어나면 실행을 중단합니다. 온도나 밀도, 시간 간격을 낮춰 다시 실험할 수 있습니다. 원자쌍을 전부 열거하므로 계산량은 원자 수의 제곱에 비례합니다.

## 결과 해석

| 산출물 | 확인할 내용 |
|---|---|
| `outputs/lj/report.html` | 궤적 동시 재생, 해석식 위치 표시, 에너지 변화, 원자쌍 곡선 |
| `metrics.json` | 설정과 버전, 에너지·힘 오차, 최대 에너지 변화, 계산 시간 |
| `training.csv`, `loss.csv`, `model.pt` | 학습 거리와 정답, 최적화 함수 평가별 손실, 학습한 가중치 |
| `pair.csv` | 0.85~2.5 구간의 모델별 에너지와 반경 방향 힘 |
| `dynamics.csv` | 모든 스텝의 위치에너지 U, 운동에너지 K, 총에너지 변화, 위치 RMSD |
| `trajectory.json` | 시작과 끝을 포함한 두 모델의 좌표 프레임 |

- **예측 오차**는 해석식으로 진행한 궤적에서 10스텝마다 동일한 좌표를 두 모델에 넣어 측정합니다. 에너지 MAE는 총 위치에너지 차이의 절댓값을 원자 수로 나눈 뒤 평균합니다. 힘 MAE는 원자의 x, y 성분별 절대 오차를 평균합니다. 인접 프레임은 서로 상관되어 있습니다.
- **에너지 보존**은 각 모델이 생성한 궤적에서 자체 총에너지의 초기값 대비 최대 절대 변화량을 원자당 계산합니다. `lj_on_mlp`는 신경망의 좌표와 속도를 해석식으로 재평가한 결과입니다.
- **위치 RMSD**는 동일한 원자 번호끼리 가장 가까운 주기 이미지까지의 거리 제곱을 평균하고 제곱근을 취합니다. 작은 힘 오차도 시간이 지나면 궤적 차이로 커질 수 있습니다.
- **속도**는 CPU 단일 스레드에서 같은 좌표 64개를 순서대로 처리하는 작업을 예열 후 7회 반복해 측정합니다. 좌표 한 세트의 이웃 탐색, 에너지 및 힘 계산 시간을 합친 중앙값입니다. 학습, 적분, 파일 쓰기는 제외합니다.

이 실험은 알려진 쌍별 상호작용과 공통 절단 함수를 가정합니다. 다체 상호작용이나 실제 금속의 물성을 예측하는 능력은 검증하지 않습니다.

---

# 02 LLM 연구 루프

01의 학습 코드를 LLM 에이전트가 고치고, 고정된 하네스가 채점해 채택하거나 되돌리는 실험입니다. 에이전트는 실행 폴더의 `workspace/candidate.py`만 수정하며, 따라야 할 규칙은 [program.md](02_llm_loop/program.md)에 있습니다.

```sh
.venv/bin/python 02_llm_loop/loop.py start RUN              # 기준 모델 평가
.venv/bin/python 02_llm_loop/loop.py step RUN --hypothesis "..." --change "..." --risk "..."
.venv/bin/python 02_llm_loop/loop.py history RUN            # 지금까지의 시도
.venv/bin/python 02_llm_loop/loop.py random RUN --trials 5  # 무작위 탐색 비교군
.venv/bin/python 02_llm_loop/loop.py final RUN [RUN/trial_02.py ...] --output final.json
.venv/bin/python -m unittest discover -s 02_llm_loop -v
```

`RUN`은 `outputs/llm_loop/llm` 같은 새 폴더입니다. 단계 하나는 8개 프로세스로 약 10~20초 걸립니다. 하네스나 규칙 파일이 바뀌면 진행 중이던 실행은 더 이어갈 수 없습니다.

## 채점 방법

- **점수**는 학습 시드 8개에서 구한 힘 성분 MAE입니다. 현재 최고 모델과 같은 시드끼리 로그 오차비를 구하고, 평균에 표준오차 2배를 더해도 0보다 작을 때만 채택합니다.
- **관문**은 모든 시드가 통과해야 합니다. NVE 1,000스텝의 에너지 변화, 학습 CPU 시간, 추론 비용, 절단 거리에서의 에너지와 힘, 다른 입력과의 독립성을 검사합니다.
- **힘**은 하네스가 에너지를 미분해 구합니다. 후보 코드는 기준 포텐셜이 아닌 거리·에너지·힘 배열만 받고 별도 프로세스에서 실행됩니다. 소스 검사는 실수를 막는 장치이며 보안 샌드박스가 아닙니다.
- **봉인 평가**(`final`)는 탐색에 쓰지 않은 학습 시드 8개와 밀도·온도 2종으로 탐색이 끝난 뒤 한 번만 실행합니다.

## 결과

2026-12-22에 Claude Opus 5.5(Claude Code 세션)가 5회 시도했습니다.

| 시도 | 변경 | 힘 MAE 중앙값 | 판정 |
|---|---|---|---|
| 0 | 기준: 01과 같은 MLP와 L-BFGS | 3.46e-3 | |
| 1 | L-BFGS 반복 800 → 1400 | 3.48e-3 | 되돌림 |
| 2 | 최적화기를 Levenberg–Marquardt로 교체 | 1.23e-4 | 채택 |
| 3 | 첫 층 초기화를 입력 구간에 고르게 배치 | 7.72e-5 | 되돌림(시드 편차 이내) |
| 4 | 신경망 대신 28차 체비쇼프 다항식의 선형 최소제곱 | 6.51e-8 | 채택 |
| 5 | 차수 28 → 34 | 1.42e-10 | 채택 |

봉인 평가의 힘 MAE 중앙값은 기준 3.46e-3, 시도 2 신경망 1.14e-4, 시도 5 다항식 1.61e-10, 무작위 탐색 최고 모델 2.08e-3입니다. 무작위 탐색은 5회씩 4번 실행했고 20회 중 1회만 채택됐습니다. 채택된 모델도 봉인 평가에서는 기준보다 낫다고 판정되지 않았습니다.

## 해석할 때 주의할 점

- 무작위 탐색은 하이퍼파라미터 6개만 바꾸고 LLM은 코드 전체를 바꿉니다. 결과 차이에는 탐색 공간의 차이가 포함됩니다. LLM 탐색은 한 번뿐이라 재현성은 확인하지 않았습니다.
- 제안한 세션이 하네스도 작성했으므로 채점 방법, 봉인 조건, 정답이 LJ라는 사실을 알고 있었습니다. 다항식 차수를 정할 때도 r=0에서만 발산하는 함수라는 지식을 사용했습니다.
- 다항식 모델은 입력이 거리 하나인 매끄러운 문제라서 잘 맞습니다. 다체 포텐셜에 그대로 적용할 수 있다는 근거는 아닙니다.
- 최대 에너지 변화는 모든 모델에서 같습니다. 이 정확도에서는 모델 오차보다 시간 적분 오차가 큽니다.

---

# 03 자율 실험실 (SDL)

노이즈, 장비 드리프트, 알려지지 않은 합성 실패, 예산·시약 제약, 안전 인터록이 있는 가상 실험실(`VirtualLab`) 위에서 **4계층 폐루프 자율 실험(① GNN 사전 예측 + ② Residual GP-BO + ③ LLM 연구 총괄 + ④ 결정론적 안전·오케스트레이터)**을 실행하고 플래너를 비교하는 모듈입니다.

## 실행

```sh
# 6개 플래너 다중 시드 벤치마크 및 오프라인 HTML 리포트 생성
.venv/bin/python 03_sdl/benchmark.py --system search --output outputs/sdl/search --workers 4
.venv/bin/python 03_sdl/benchmark.py --system sealed --output outputs/sdl/sealed --workers 4

# 4계층 Hybrid LLM 실행 (API 키 없이 로컬 CLI 기본 지원: agy=Neon, claude=Opus 5.6, codex=Astra 6.3, 기본 effort=low)
# (A) 최종 의사결정=GNN+BO, 가설·근거·리스크 수립=LLM
.venv/bin/python 03_sdl/orchestrator.py run outputs/sdl/bo_agy    --planner gnn_bo --hypothesis-provider agy    --effort low --system search --seed 42 --budget 25
.venv/bin/python 03_sdl/orchestrator.py run outputs/sdl/bo_claude --planner gnn_bo --hypothesis-provider claude --effort low --system search --seed 42 --budget 25
.venv/bin/python 03_sdl/orchestrator.py run outputs/sdl/bo_codex  --planner gnn_bo --hypothesis-provider codex  --effort low --system search --seed 42 --budget 25
# (B) 최종 의사결정·가설 모두 LLM이 직접 지휘
.venv/bin/python 03_sdl/llm_agent.py outputs/sdl/hybrid_agy    --provider agy    --effort low --system search --seed 42 --budget 25
.venv/bin/python 03_sdl/llm_agent.py outputs/sdl/hybrid_claude --provider claude --effort low --system search --seed 42 --budget 25
.venv/bin/python 03_sdl/llm_agent.py outputs/sdl/hybrid_codex  --provider codex  --effort low --system search --seed 42 --budget 25

# 대화형 / 외부 코딩 에이전트 턴제 실행 (Layer-1 GNN + Layer-2 Residual BO 조언 포함)
.venv/bin/python 03_sdl/orchestrator.py start outputs/sdl/manual --system search --seed 42
.venv/bin/python 03_sdl/orchestrator.py history outputs/sdl/manual --advisor
.venv/bin/python 03_sdl/orchestrator.py step outputs/sdl/manual --action experiment \
  --xa 0.45 --xb 0.28 --xc 0.27 --temp 380 --time 50 --fidelity fast \
  --hypothesis "..." --rationale "..." --risk "..."
.venv/bin/python 03_sdl/orchestrator.py evaluate outputs/sdl/manual

# 실시간 로컬 웹 대시보드 (실험 과정 · 가설 · 판단 근거 · 삼각도 · 드리프트 모니터링)
.venv/bin/python 03_sdl/dashboard.py --root outputs/sdl --port 8765

# 단위 테스트
.venv/bin/python -m unittest discover -s 03_sdl -v
```

생성된 [search 리포트](outputs/sdl/search/report.html)와 [sealed 리포트](outputs/sdl/sealed/report.html)는 외부 연결 없이 브라우저에서 열 수 있으며, 비용-성능 곡선, 3성분 조성 삼각도 탐색 경로, 센서 드리프트·보정 타임라인을 확인할 수 있습니다.

## 실험 설계

1. **[gnn_prior.py](03_sdl/gnn_prior.py) (① 사전 예측 GNN)**: 3성분 조성(A, B, C)을 노드, 원소 쌍 상호작용과 열처리 조건($T, t$)을 엣지로 표현하는 Roost 스타일 2층 PyTorch GNN(`CompositionProcessGNN`)입니다. 실제 실험 정답이 아니라, 조성·온도 편향과 실패 정보 누락을 포함한 근사 이론 함수(`dft_proxy_performance`, 260개 샘플)로만 사전학습해 현실의 Sim-to-Real 격차를 유지합니다.
2. **[planners.py](03_sdl/planners.py) (② 통계 최적화 AI)**: `random`(미보정), `sobol`(주기 보정), `bo_uncalibrated`(미보정 절제군), `bo`(순수 PyTorch 이분산 Matérn-5/2 GP + 커널 로지스틱 실패 분류기 + 온라인 드리프트 보정 + 다중 충실도 확인), `gnn_bo`(GNN 사전 예측 위에 실험 잔차 $y_{\text{lab}} - (a\,\hat{y}_{\text{GNN}} + b)$를 학습하는 Residual GP-BO)를 제공합니다.
3. **[llm_agent.py](03_sdl/llm_agent.py) (③ LLM 연구 총괄)**: 공개 실험 일지, GNN 상위 후보, Residual BO Top-5 추천안을 구조화 JSON 프롬프트로 받아 가설·보정 시점·측정 충실도·실패 연속 회피 전략을 결정합니다. 별도 API 키 없이 로컬 **`agy` CLI 비대화형 모드(`--provider agy`, `agy -p --output-format json --json-schema`, 격리된 빈 임시 디렉토리에서 실행해 오라클 파일 접근 차단)**를 기본으로 지원하며, `gemini`/`openai`/`anthropic` API와 오프라인 `mock` 감독관도 선택할 수 있습니다.
4. **[lab.py](03_sdl/lab.py), [safety.py](03_sdl/safety.py), [orchestrator.py](03_sdl/orchestrator.py) (④ 안전 인터록·가상 실험실·오케스트레이터)**: 모든 행동은 실행 전 결정론적 안전·예산·재고 검사를 거칩니다. LLM이 위험 조건을 제안하면 즉시 차단하고 위반 사유를 피드백해 재시도합니다. 플래너는 `obs.public_dict()`만 보며 숨겨진 실제 물성(`true_value`)에는 접근할 수 없습니다.

## 결과

8개 시드, 예산 60 기준 다중 시드 벤치마크 결과입니다(`search`: `alpha_ternary` 시드 42–49, `sealed`: 미지 소재계 `beta_ternary` 시드 1000–1007). `hybrid_llm`은 오프라인 `mock` 감독관 결과입니다.

| 소재계 | 플래너 | 추천 실제 성능 (중앙값) | Simple Regret | 거짓 최적점 오차 | 유효 합성률 | 보정 횟수 |
|---|---|---:|---:|---:|---:|---:|
| `search` (기준 최적 1.000) | `random` | 0.7717 | 0.2283 | 0.0000 | 59.0% | 0.0 |
| `search` | `sobol` | 0.7367 | 0.2633 | 0.0000 | 60.6% | 5.0 |
| `search` | `bo_uncalibrated` | 0.7065 | 0.2935 | 0.0372 | 85.2% | 0.0 |
| `search` | `bo` | 0.8519 | 0.1481 | 0.0093 | 82.7% | 6.0 |
| `search` | `gnn_bo` | 0.9658 | 0.0341 | 0.0134 | 97.8% | 6.0 |
| `search` | **`hybrid_llm`** | **0.9952** | **0.0048** | **0.0036** | **95.6%** | 6.0 |
| `sealed` (기준 최적 0.995) | `random` | 0.7525 | 0.2429 | 0.0000 | 59.2% | 0.0 |
| `sealed` | `sobol` | 0.7303 | 0.2651 | 0.0054 | 55.3% | 5.0 |
| `sealed` | `bo_uncalibrated` | 0.8965 | 0.0988 | 0.0040 | 77.3% | 0.0 |
| `sealed` | **`bo`** | **0.9865** | **0.0088** | **0.0050** | 78.3% | 6.0 |
| `sealed` | `gnn_bo` | 0.9567 | 0.0386 | 0.0157 | **92.2%** | 6.0 |
| `sealed` | `hybrid_llm` | 0.9803 | 0.0150 | 0.0105 | 91.1% | 6.0 |

- **`search`**: `gnn_bo`(+0.084)와 `hybrid_llm`(+0.096) 모두 맨땅 `bo` 대비 통계적으로 유의미하게(±2 SE) 높은 성능을 달성했고, 유효 합성률이 82.7% → 95.6–97.8%로 상승했습니다.
- **`sealed`**: `gnn_bo`와 `hybrid_llm` 모두 `sobol` 대비 크게 우수하며(+0.227 / +0.263, 유의) 유효 합성률을 78.3% → 91.1–92.2%로 높였습니다. 다만 이미 `bo`가 만점에 근접한 `sealed`에서는 편향된 GNN 사전 예측이 약간의 끌어당김을 만들었으나(`gnn_bo` 0.9567), `hybrid_llm`(0.9803)은 `bo`(0.9865)와 통계적 오차 범위 이내까지 회복했습니다.

## 해석할 때 주의할 점

- `VirtualLab`과 `dft_proxy_performance`는 빠른 CPU 재현을 위한 합성 물리·이론 모델입니다. 실제 DFT DB(Materials Project 등)나 실제 습식·고상 실험실의 비정형 오류(기포, 피펫 막힘, 시료 오염, 비동기 장비 지연)를 그대로 대변하지는 않습니다.
- 위 표의 `hybrid_llm` 수치는 API 키 없이 재현 가능한 오프라인 규칙 기반 `mock` 감독관으로 측정한 값입니다. 실제 상용/오픈 LLM의 추론 품질·환각률·비용은 `--provider gemini|openai|anthropic`으로 별도 평가해야 합니다.
- 사전 예측 모델(GNN)이 현실과 강하게 어긋나는 소재계에서는 사전 예측의 편향이 초반 탐색을 끌어당길 수 있으므로, 잔차 스케일 수축(shrinkage)과 실험 검증이 필수입니다.

# 04 페로브스카이트 박막 가상 실험

## 조성과 공정 공동 탐색

`--joint`를 지정하면 [공동 탐색 전략](04_real_sdl/joint.py)이 매 라운드에 **조성 번호와 공정 번호를 한 쌍으로** 4개씩 선택합니다. 예를 들어 스핀 코팅의 같은 조성을 3,000 rpm과 4,000 rpm으로 시험하면 예산 2개를 씁니다. 이미 측정한 조합의 중복 선택은 차단합니다.

| 조절 변수 | 선택 가능한 값 |
|---|---|
| 혼합 시간 | 6분, 10분 |
| 도포량 | 60 μL, 75 μL |
| 회전 속도 | 스핀에서만 3,000 rpm, 4,000 rpm |
| 열처리 온도 | 110°C, 125°C |
| 열처리 시간 | 12분, 20분 |

1. 같은 시드의 모든 전략이 같은 4개 시료로 시작합니다. 첫 배치에서 각 공정 변수의 두 값을 모두 사용합니다.
2. 완료한 시료의 배합 오차, 혼합 균일도, 평균 두께, 두께 변동계수, 전환율, 열 손상과 모의 T80을 기록합니다. 의사결정 시점은 배치 종료 후입니다. 제조 도중 같은 시료의 공정을 다시 설정하지 않습니다.
3. LLM은 조성표, 고온 수명, 공정표와 누적 관측 기록을 보고 다음 배치를 정합니다. BO는 완료한 시료에 릿지 회귀를 맞춰 미측정 조합의 중간 결과를 추정합니다. 이 값과 조성, 공정 조건을 가우스 과정에 입력해 기대 개선량을 계산합니다. MF-BO는 고온 수명도 사용합니다. BO를 결합한 LLM에는 기대 개선량 상위 12개 조합을 알려 줍니다. 무작위와 고온 순위 전략은 피드백을 사용하지 않는 대조군입니다.
4. 총 12개를 측정한 뒤 드롭 1,024개 또는 스핀 2,048개 조합을 같은 시드로 채점합니다. 상위 3개는 서로 다른 **조합**이며 같은 조성이 여러 번 들어갈 수 있습니다. 두 모드는 탐색 공간과 모형이 달라 성공률을 직접 비교하기 어렵습니다.

```sh
# 기준 전략으로 실행한 뒤 같은 시드에 CLI 실험 추가
.venv/bin/python 04_real_sdl/benchmark.py --joint --seeds 2 --resume
.venv/bin/python 04_real_sdl/benchmark.py --joint --only-llm --llm-seeds 1 --providers codex claude agy --resume
.venv/bin/python 04_real_sdl/compare.py --out outputs/real_sdl/joint --baselines-only

# http://127.0.0.1:8766/real?mode=joint
.venv/bin/python 03_sdl/dashboard.py --real-root outputs/real_sdl --port 8766
```

결과는 `outputs/real_sdl/joint/`에 저장됩니다. 세 CLI의 공통 결과가 준비되기 전에는 대시보드에서 기준 전략만 표시합니다. 라운드별로 공정 번호(P)와 중간 결과를 펼쳐 보고 시료를 눌러 같은 공정을 재현할 수 있습니다. 고정 공정의 개별 설정 옵션은 공동 탐색에서 사용할 수 없습니다.

공동 탐색의 `film-v2`는 배합에 따라 혼합 속도, 박막 두께, 열처리 전환 속도와 열 손상 민감도가 달라진다고 가정합니다. 계수는 실측으로 보정하지 않았습니다. 논문의 코팅별 수명을 기준으로 감쇠를 모의하므로 이 결과만으로 실제 최적 제조 조건을 결정할 수 없습니다.

## 고정 공정에서 조성 탐색

[논문 부록](https://pmc.ncbi.nlm.nih.gov/articles/PMC8044090/)의 드롭 캐스팅(`drop`)과 스핀 코팅(`spin`) 데이터에서 조성 64개 중 12개를 측정할 때 얼마나 안정적인 박막을 찾는지 비교합니다. 후보를 선택하면 가상 실험실에서 **배합 → 코팅 → 열처리 → 85°C 열화 측정**을 실행합니다. 논문의 85°C 실측 평균 수명으로 열화 속도의 기준을 정하고 공정 효과를 모의합니다. 목표값은 모의 흡광도가 처음의 80%가 되는 시간(T80)입니다. 모델 입력표의 `T85`가 이 모의 수명입니다.

같은 시드에서는 모든 방법이 같은 4개 조성으로 시작합니다. 이후 4개씩 두 번 선택하며, 선택 전에는 해당 후보의 85°C 측정값을 숨깁니다. 고온 측정치는 `drop`에 100°C와 140°C, `spin`에 140°C가 있습니다.

| 방법 | 선택에 쓰는 정보 |
|---|---|
| `random`, `hot` | 무작위 선택 또는 고온 측정 순위의 평균 |
| `bo`, `mf_bo` | 조성과 관측한 목표값을 이용한 기대 개선량 순위. `mf_bo`는 고온 측정치도 입력에 포함 |
| `llm`, `llm_bo` | CLI 모델이 조성, 고온 측정치, 관측한 목표값을 보고 선택. `llm_bo`에는 `bo` 순위도 제공 |
| `blind_llm`, `blind_llm_bo` | 같은 조건에서 원소와 성분 이름을 A–F로 대체하고 소재명을 숨김 |

```sh
# 저장소에 포함된 CSV로 기준 실험 재개
.venv/bin/python 04_real_sdl/benchmark.py --seeds 256 --resume

# 로그인된 CLI 3개로 공통 시드 1개 실행
.venv/bin/python 04_real_sdl/benchmark.py --only-llm --llm-seeds 1 --providers codex claude agy --resume

# 웹 대시보드에서 코팅 방식, 전략, 라운드별 측정 결과 비교
# http://127.0.0.1:8765/real
.venv/bin/python 03_sdl/dashboard.py --real-root outputs/real_sdl --port 8765

# 모든 방법이 완료한 공통 시드만 비교
.venv/bin/python 04_real_sdl/compare.py > outputs/real_sdl/simulated/comparison.md

# 테스트와 선택적 원본 엑셀 재집계
.venv/bin/python -m unittest discover -s 04_real_sdl -v
uv run --no-project --with openpyxl==3.1.5 python 04_real_sdl/prepare.py
```

모델과 추론 강도는 [03_sdl의 CLI 설정](03_sdl/llm_agent.py)을 사용합니다. 세 CLI에 보내는 표에는 익명화한 후보 ID를 사용합니다. 시드는 초기 조성과 ID 배치를 고정하며 모델 응답은 실행마다 달라질 수 있습니다. 시드당 CLI별 8개 실험과 최소 16회 호출이 발생합니다. `--providers`로 실행할 CLI를 선택할 수 있습니다.

결과는 `outputs/real_sdl/simulated/`과 그 아래 `codex/`, `claude/`, `agy/`에 나누어 저장합니다. `--resume`은 입력 CSV 해시, 모델, 추론 강도, 전략, 시드를 확인하고 완료된 실험을 건너뜁니다. 생략하면 같은 경로의 결과를 덮어씁니다. 시드를 늘릴 때는 `--llm-seeds`에 누적 목표 수를 지정합니다.

`hit`은 선택한 12개에 전체 상위 3개 중 하나 이상이 포함됐는지, `regret`은 전체 최고 T80과 선택한 최고 T80의 차이(시간)를 나타냅니다. 모델 간 비교에는 같은 데이터셋과 공통 시드를 사용합니다.

## 04 가상 실험실

대시보드에서 [박막 가상 실험실](http://127.0.0.1:8765/real/lab)을 열거나, 전략별 라운드에서 조성 번호를 눌러 같은 시드와 공정 조건을 불러옵니다. 첫 화면은 선택한 조건으로 실험을 한 번 실행한 결과입니다. **처음부터**를 누르면 현재 설정으로 배합부터 한 단계씩 진행할 수 있습니다. 시드를 고정하고 온도만 바꾸면 동일한 배합과 박막에서 열처리 효과를 비교할 수 있습니다. 실험 기록은 브라우저 탭의 메모리에 최근 12건까지 남고 페이지를 새로고침하면 사라집니다.

| 단계 | 조작 | 모형이 계산하는 값 |
|---|---|---|
| 용액 배합 | 조성 번호, 시드, 혼합 시간 | Pb 기준 몰비의 분주 오차, 혼합 균일도 |
| 코팅 | 드롭 또는 스핀, 도포량, 스핀 회전수 | 9×9 구역의 두께와 변동계수 |
| 열처리 | 설정 온도, 시간 | 1분 간격의 온도 변화, 전환율, 열 손상 |
| 85°C 열화 측정 | 앞 단계의 시료 사용 | 상대 흡광도 곡선과 80% 지점의 보간 시간 |

**모형의 한계** — 각 조성 및 코팅 방식의 논문 T80을 기준으로 구역별 지수 감쇠 속도를 정합니다. 두께 편차, 혼합 불균일, 불완전 전환과 열 손상은 감쇠를 가속하도록 가정했습니다. 따라서 이 버전에서 모의 T80은 실측 기준을 넘지 않습니다. 공정 계수와 장비 편차는 교육용 가정입니다. 이 계산으로 미지의 조성 수명을 독립적으로 예측하거나 실제 제조 공정을 검증할 수 없습니다.

```sh
# 네 가지 기준 전략은 모든 공통 시드로 별도 집계
.venv/bin/python 04_real_sdl/compare.py --baselines-only > outputs/real_sdl/simulated/baselines.md

# 다른 조건은 별도 경로에 저장
.venv/bin/python 04_real_sdl/benchmark.py --seeds 8 --mix-minutes 10 \
  --volume 60 --rpm 3000 --temperature 130 --minutes 20 --out outputs/anneal130
```

고정 공정 벤치마크는 항상 가상 공정을 실행하며 `--out` 아래 `simulated/`에 저장합니다. 예전 명령에 포함된 `--simulate`도 허용합니다. `--resume` 시 공정 설정과 모형 버전도 검사합니다. 웹 실험실의 설정은 CLI 실행에 자동으로 전달되지 않습니다. 고정 공정 모드에서는 캠페인마다 설정을 고정하고 전략이 조성을 선택합니다. 같은 시드와 조성에는 전략과 무관하게 같은 장비 편차가 적용됩니다. 각 라운드는 선택한 4개 조성의 **모의 T80**을 다음 판단에 사용합니다. 고온 참고값은 기존 데이터입니다. 12개 조성을 측정한 후 남은 후보도 같은 조건으로 계산해 모의 상위 3개 발견 여부와 격차를 채점합니다. 위의 `--llm-seeds`, `--providers`도 함께 사용할 수 있습니다.

---

# 05 촉매 흡착 에너지 예측

[실험 설계와 결과](05_property/README.md) · [웹 대시보드](http://127.0.0.1:8765/property) · [오프라인 보고서](outputs/property/pilot/report.html)

[후속 실험](05_property/SPATIAL.md)은 Codex와 eSCN이 같은 원자 배치를 다르게 표현했을 때 일관되게 예측하는지 확인합니다. [공간 구조 화면](http://127.0.0.1:8765/property/spatial)에서는 실제 배치가 다른 두 구조의 에너지도 비교할 수 있습니다.

OC20의 원자 구조 64건에서 Meta eSCN, Codex, eSCN + Codex, Random Forest, 가우시안 프로세스(GP)가 각각 한 시점의 에너지(eV)를 예측합니다. 다섯 방법을 같은 DFT 계산값으로 채점합니다. RF와 GP의 학습 예시를 8건에서 2,048건까지 늘린 결과도 따로 확인할 수 있습니다.

기록된 예측으로 보고서를 다시 만들려면 다음 명령을 실행합니다. 첫 실행에 공개 데이터 30 MiB가 필요하며 Codex를 호출하지 않습니다. 기존 SDL 서버가 실행 중이면 대시보드에서 **05 물성 예측**을 선택합니다.

```sh
test -x outputs/property/.venv/bin/python || uv venv --python 3.11 outputs/property/.venv
uv pip install --python outputs/property/.venv/bin/python -r 05_property/requirements.txt
outputs/property/.venv/bin/python 05_property/replay.py
outputs/property/.venv/bin/python 05_property/spatial.py --replay
```

---

# 06 가설 기반 촉매 탐색

[설계와 결과](06_hypothesis/README.md) · [웹 대시보드](http://127.0.0.1:8765/hypothesis) · [오프라인 보고서](outputs/hypothesis/report.html)

OC20의 CH 흡착 구조 500개에서 eSCN 단독, BO 보정, Codex 결과 해석, Codex 가설 기반 탐색을 같은 관측 예산으로 비교합니다. 관측마다 기존 DFT 계산값을 공개하고, 추가로 탐색할 영역을 무작위로 고른 경우도 비교합니다.

```sh
outputs/property/.venv/bin/python 06_hypothesis/benchmark.py --replay
```
