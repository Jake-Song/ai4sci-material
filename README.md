# ai4sci-material

소재 탐색과 물성 예측에서 수치 모델과 LLM의 역할을 비교합니다. 저장소 루트에서 실행합니다.

| 실험 | 코드와 결과 | 대시보드 |
|---|---|---|
| 01 · 박막 공정과 조성 탐색 | [가상 실험](labs/01_real_sdl/) | [전략 비교](http://127.0.0.1:8765/real) · [가상 실험실](http://127.0.0.1:8765/real/lab) |
| 02 · OC20 흡착 에너지 예측 | [파일럿과 추론 강도 비교](labs/02_property/README.md) · [공간 구조](labs/02_property/SPATIAL.md) | [에너지](http://127.0.0.1:8765/property) · [공간 구조](http://127.0.0.1:8765/property/spatial) |
| 03 · 가설 기반 탐색 | [설계와 결과](labs/03_hypothesis/README.md) | [가설 검증](http://127.0.0.1:8765/hypothesis) |
| 04 · 가설 2.0 (다중 흡착종 · Batch BO 원인 분리) | [설계와 결과](labs/04_hypothesis_v2/README.md) | [가설 2.0](http://127.0.0.1:8765/hypothesis-v2) |
| 05 · 실험 설계 | [실측 T80과 비용](labs/05_design/README.md) | [조성과 온도 선택](http://127.0.0.1:8765/design) |
| 06 · 인과관계 발견 | [인과 그래프와 개입](labs/06_causal/README.md) | [개입 실험](http://127.0.0.1:8765/causal) |
| 07 · AI Scientist | [네 과제의 채점 기준과 결과](labs/07_scientist/README.md) | [종합점수](http://127.0.0.1:8765/scientist) · [법칙 발견과 실험 복구](http://127.0.0.1:8765/scientist/lab) |

## 환경과 대시보드

01, 05–07과 [대시보드 서버](dashboard.py)는 루트 가상환경을 사용합니다. 02–04는 FAIR-Chem과 PyTorch 버전을 고정한 별도 환경을 공유합니다. 결과와 캐시는 `outputs/`에 저장합니다.

```sh
test -x .venv/bin/python || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python dashboard.py --port 8765
```

상단 탭에서 01–07을 선택합니다. 01의 **가상 실험실**과 02의 **공간 구조**는 각 실험 제목 옆 링크로 열 수 있습니다. 05–07의 네 실험실은 별도 벤치마크 실행 없이 바로 사용할 수 있습니다.

새 체크아웃에서는 아래 01 기준 전략을 실행하고 02·03 재생 명령으로 보고서를 생성하세요. 02·03 재생에는 Codex 호출이 필요 없습니다.

### Lab 01과 07 공정 복구

[박막 가상 실험실](http://127.0.0.1:8765/real/lab)에서 **공정 복구 · film-v2**를 선택하면 해당 조성과 공정으로 [고장 복구 실험](http://127.0.0.1:8765/scientist/lab?task=film)을 시작합니다. 배합부터 열화까지 관찰하고 수리 후 새 시료 3개의 T80을 검증합니다. [고장 모형과 벤치마크 실행법](labs/07_scientist/RECOVERY.md)에 가정과 비용, 비교 방법을 정리했습니다.

### AI Scientist 실행

같은 초기 관측과 예산으로 네 과제에서 실험 선택 전략을 비교합니다. A는 논문 데이터를 재생하며 B·C·D는 합성 환경입니다. 기본 실행에는 LLM 호출이 없습니다.

```sh
.venv/bin/python labs/07_scientist/benchmark.py --seeds 250
.venv/bin/python labs/07_scientist/benchmark.py --replay
```

[종합 화면](http://127.0.0.1:8765/scientist)에서 과제별 지표와 시드별 대응 비교를 확인합니다. [상세 실행 안내](labs/07_scientist/README.md)에 비용 변경, 과제 선택, 선택적 CLI 에이전트 평가와 결과 파일 형식을 정리했습니다.

## 테스트

두 가상환경을 준비한 후 저장소 루트에서 실행합니다.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s labs/01_real_sdl -v
outputs/property/.venv/bin/python -m unittest discover -s labs/02_property -v
outputs/property/.venv/bin/python -m unittest discover -s labs/03_hypothesis -v
outputs/property/.venv/bin/python -m unittest discover -s labs/04_hypothesis_v2 -v
.venv/bin/python -m unittest discover -s labs/05_design -v
.venv/bin/python -m unittest discover -s labs/06_causal -v
.venv/bin/python -m unittest discover -s labs/07_scientist -v
```

## 공통 코드

- [CLI 제공자](common/llm.py)와 [Codex 실행기](common/codex.py)가 모델 설정, 격리 실행, 요청 식별과 응답 검증을 담당합니다. 01은 관측마다 새 응답을 받고 02·03은 요청별 캐시와 보관 기록을 지원합니다.
- [OC20](common/oc20.py)과 [원자 구조](common/geometry.py)에서 검증 자료 로딩, 주기 경계 거리, eSCN 추론과 캐시를 공유합니다. [수치 계산 설정](common/runtime.py)은 모델 라이브러리를 읽기 전에 적용합니다.
- [결과 저장](common/artifacts.py)과 [화면 메뉴](common/navigation.py)는 보고서와 대시보드에서 공유합니다. 실험별 목표 함수, 후보 선정 규칙과 채점 기준은 각 실험에 둡니다.
- [논문 메모](papers/)에는 소재 탐색 관련 연구를 정리했습니다.

# 01 페로브스카이트 박막 가상 실험

## 조성과 공정 공동 탐색

`--joint`를 지정하면 [공동 탐색 전략](labs/01_real_sdl/joint.py)이 매 라운드에 **조성 번호와 공정 번호를 한 쌍으로** 4개씩 선택합니다. 예를 들어 스핀 코팅의 같은 조성을 3,000 rpm과 4,000 rpm으로 시험하면 예산 2개를 씁니다. 이미 측정한 조합의 중복 선택은 차단합니다.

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
.venv/bin/python labs/01_real_sdl/benchmark.py --joint --seeds 256 --resume
.venv/bin/python labs/01_real_sdl/benchmark.py --joint --only-llm --llm-seeds 1 --providers codex claude agy --resume
.venv/bin/python labs/01_real_sdl/compare.py --out outputs/real_sdl/joint --baselines-only

# http://127.0.0.1:8766/real?mode=joint
.venv/bin/python dashboard.py --real-root outputs/real_sdl --port 8766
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
.venv/bin/python labs/01_real_sdl/benchmark.py --seeds 256 --resume

# 로그인된 CLI 3개로 공통 시드 1개 실행
.venv/bin/python labs/01_real_sdl/benchmark.py --only-llm --llm-seeds 1 --providers codex claude agy --resume

# 웹 대시보드에서 코팅 방식, 전략, 라운드별 측정 결과 비교
# http://127.0.0.1:8765/real
.venv/bin/python dashboard.py --real-root outputs/real_sdl --port 8765

# 모든 방법이 완료한 공통 시드만 비교
.venv/bin/python labs/01_real_sdl/compare.py > outputs/real_sdl/simulated/comparison.md

# 테스트와 선택적 원본 엑셀 재집계
.venv/bin/python -m unittest discover -s labs/01_real_sdl -v
uv run --no-project --with openpyxl==3.1.5 python labs/01_real_sdl/prepare.py
```

모델과 추론 강도는 [공통 CLI 설정](common/llm.py)을 사용합니다. 세 CLI에 보내는 표에는 익명화한 후보 ID를 사용합니다. 시드는 초기 조성과 ID 배치를 고정하며 모델 응답은 실행마다 달라질 수 있습니다. 시드당 CLI별 8개 실험과 최소 16회 호출이 발생합니다. `--providers`로 실행할 CLI를 선택할 수 있습니다.

결과는 `outputs/real_sdl/simulated/`과 그 아래 `codex/`, `claude/`, `agy/`에 나누어 저장합니다. `--resume`은 입력 CSV 해시, 모델, 추론 강도, 전략, 시드를 확인하고 완료된 실험을 건너뜁니다. 생략하면 같은 경로의 결과를 덮어씁니다. 시드를 늘릴 때는 `--llm-seeds`에 누적 목표 수를 지정합니다.

`hit`은 선택한 12개에 전체 상위 3개 중 하나 이상이 포함됐는지, `regret`은 전체 최고 T80과 선택한 최고 T80의 차이(시간)를 나타냅니다. 모델 간 비교에는 같은 데이터셋과 공통 시드를 사용합니다.

## 01 가상 실험실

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
.venv/bin/python labs/01_real_sdl/compare.py --baselines-only > outputs/real_sdl/simulated/baselines.md

# 다른 조건은 별도 경로에 저장
.venv/bin/python labs/01_real_sdl/benchmark.py --seeds 8 --mix-minutes 10 \
  --volume 60 --rpm 3000 --temperature 130 --minutes 20 --out outputs/anneal130
```

고정 공정 벤치마크는 항상 가상 공정을 실행하며 `--out` 아래 `simulated/`에 저장합니다. 예전 명령에 포함된 `--simulate`도 허용합니다. `--resume` 시 공정 설정과 모형 버전도 검사합니다. 웹 실험실의 설정은 CLI 실행에 자동으로 전달되지 않습니다. 고정 공정 모드에서는 캠페인마다 설정을 고정하고 전략이 조성을 선택합니다. 같은 시드와 조성에는 전략과 무관하게 같은 장비 편차가 적용됩니다. 각 라운드는 선택한 4개 조성의 **모의 T80**을 다음 판단에 사용합니다. 고온 참고값은 기존 데이터입니다. 12개 조성을 측정한 후 남은 후보도 같은 조건으로 계산해 모의 상위 3개 발견 여부와 격차를 채점합니다. 위의 `--llm-seeds`, `--providers`도 함께 사용할 수 있습니다.

---

# 02 촉매 흡착 에너지 예측

[실험 설계와 결과](labs/02_property/README.md) · [웹 대시보드](http://127.0.0.1:8765/property) · [오프라인 보고서](outputs/property/pilot/report.html)

[후속 실험](labs/02_property/SPATIAL.md)은 Codex와 eSCN이 같은 원자 배치를 다르게 표현했을 때 일관되게 예측하는지 확인합니다. [공간 구조 화면](http://127.0.0.1:8765/property/spatial)에서는 실제 배치가 다른 두 구조의 에너지도 비교할 수 있습니다.

OC20의 원자 구조 64건에서 Meta eSCN, Codex, eSCN + Codex, Random Forest, 가우시안 프로세스(GP)가 각각 한 시점의 에너지(eV)를 예측합니다. 다섯 방법을 같은 DFT 계산값으로 채점합니다. RF와 GP의 학습 예시를 8건에서 2,048건까지 늘린 결과도 따로 확인할 수 있습니다.

기록된 예측으로 보고서를 다시 만들려면 다음 명령을 실행합니다. 첫 실행에 공개 데이터 30 MiB가 필요하며 Codex를 호출하지 않습니다. 기존 SDL 서버가 실행 중이면 대시보드에서 **02 물성**을 선택합니다.

```sh
test -x outputs/property/.venv/bin/python || uv venv --python 3.11 outputs/property/.venv
uv pip install --python outputs/property/.venv/bin/python -r labs/02_property/requirements.txt
outputs/property/.venv/bin/python labs/02_property/replay.py
outputs/property/.venv/bin/python labs/02_property/spatial.py --replay
```

---

# 03 가설 기반 촉매 탐색

[설계와 결과](labs/03_hypothesis/README.md) · [웹 대시보드](http://127.0.0.1:8765/hypothesis) · [오프라인 보고서](outputs/hypothesis/report.html)

OC20의 CH 흡착 구조 500개에서 eSCN 단독, BO 보정, Codex 결과 해석, Codex 가설 기반 탐색을 같은 관측 예산으로 비교합니다. 관측마다 기존 DFT 계산값을 공개하고, 추가로 탐색할 영역을 무작위로 고른 경우도 비교합니다.

```sh
outputs/property/.venv/bin/python labs/03_hypothesis/benchmark.py --replay
```
