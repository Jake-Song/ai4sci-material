# 01. Bayesian Optimization for Self-Driving Materials Laboratories: From Algorithms to Physics-Informed Workflows

- **저자**: Yuki K. Wakabayashi, Takuma Otsuka
- **발표**: 2026 (`arXiv:2608.26016`)
- **분야**: Self-Driving Materials Laboratories, Physics-Informed Bayesian Optimization (PIBO)

---

## 1. 문제 의식
- LLM 에이전트가 가설 수립과 워크플로우 조율에서 주목받고 있지만, **소규모·고비용·고노이즈 물리 실험에서 다음 조건을 수치적으로 결정하는 핵심 엔진은 여전히 베이지안 최적화(BO)**입니다.
- 그러나 교과서적 블랙박스 BO는 실제 소재 실험실의 핵심 난제(합성 실패로 인한 결측 데이터, 측정 노이즈와 장비 드리프트, 측정 방식별 서로 다른 비용, 다목적 성능·안정성 트레이드오프)를 그대로 다루기 어렵습니다.

## 2. 핵심 방법론
1. **Physics-Informed BO (PIBO)**:
   - 물리 법칙·계산(DFT/MLIP) 사전 지식을 GP의 **사전 평균(Prior Mean)**, **물리 기반 커널(Physics-Informed Kernel)**, **획득 함수 제약**에 직접 결합해 초기 탐색 비용을 크게 줄입니다.
2. **실전 실험실 제약 모델링**:
   - **Failure-aware / Constrained BO**: 합성 실패 영역을 분류기로 학습해 획득 함수에 $P(\text{feasible}\mid x)$ 가중.
   - **Cost-aware & Multi-fidelity BO**: 저비용 빠른 스크리닝과 고비용 정밀 측정의 비용 차이를 획득 함수($\alpha(x) / \text{cost}(x)$)에 반영.
   - **Multi-objective BO (qEHVI 등)**: 단일 물성이 아닌 성능·안정성·원가 간의 파레토 프론트(Pareto front) 동시 최적화.
   - **Batch & Asynchronous Scheduling**: 합성 시간과 분석 시간이 다른 장비들을 유휴 시간 없이 병렬·비동기로 스케줄링.

## 3. 우리 프로젝트(`03_sdl`)와의 비교 및 적용 방안

### 이미 반영된 요소
- [gnn_prior.py](file:///home/jake/ai4sci-material/03_sdl/gnn_prior.py) + [planners.py](file:///home/jake/ai4sci-material/03_sdl/planners.py)의 **Residual GNN+GP (Prior-Mean BO)**와 **FeasibilityClassifier 기반 Constrained EI**는 본 논문의 PIBO 방향과 정확히 일치합니다.

### 새로 적용할 수 있는 개선안
1. **비용 인식 획득 함수 (`cEI / cost` & VoI 기반 보정 결정)** — 대상: [planners.py](file:///home/jake/ai4sci-material/03_sdl/planners.py)
   - 현재 `fast`(비용 1), `precise`(비용 4), `calibrate`(비용 2) 선택이 고정 임계치/주기 규칙에 의존합니다.
   - 각 후보에 대해 **단위 비용당 기대 정보 이득**($\text{VoI}(x, f) / \text{cost}(f)$)과 보정의 기대 편향 감소 효과를 하나의 수식으로 비교해, 예산과 드리프트 수준에 따라 `fast`/`precise`/`calibrate`를 자동 최적화할 수 있습니다.
2. **다목적 파레토 최적화 (성능 vs 원가/에너지)** — 대상: [lab.py](file:///home/jake/ai4sci-material/03_sdl/lab.py), [planners.py](file:///home/jake/ai4sci-material/03_sdl/planners.py)
   - `VirtualLab`에 원소별 단가와 열처리 에너지 비용($T \times t$)을 2번째 목적함수로 추가하고, Hypervolume Improvement 기반 2목적 BO와 대시보드 파레토 차트를 붙일 수 있습니다.
3. **비동기 Job Queue 스케줄링** — 대상: [lab.py](file:///home/jake/ai4sci-material/03_sdl/lab.py), [orchestrator.py](file:///home/jake/ai4sci-material/03_sdl/orchestrator.py)
   - `execute_experiment()`를 `submit_job()` / `poll_results()` 비동기 상태로 분리하고, 진행 중인(pending) 시료 위치를 Kriging Believer로 반영해 배치 충돌을 막을 수 있습니다.
