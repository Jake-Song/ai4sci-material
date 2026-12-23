# 03. MASTER: Hierarchical Multi-agent Large Language Model Reasoning for Autonomous Functional Materials Discovery

- **저자**: Samuel Rothfarb, Wilton J.M. Kort-Kamp et al. (Los Alamos National Laboratory)
- **발표**: 2025년 12월 (`arXiv:2512.13930`)
- **분야**: Hierarchical Multi-Agent LLM Reasoning, Active Learning, Electronic-Structure Simulation

---

## 1. 문제 의식
- 단일 LLM 에이전트가 혼자 가설을 세우고 다음 실험/계산을 결정하면, 확증 편향(confirmation bias)에 빠지거나 미세한 물리적 오류·리스크를 놓쳐 비싼 계산/실험 예산을 낭비하는 문제가 발생합니다.
- 실제 과학계처럼 **제안 → 동료 심사(Peer Review) → 우선순위 심의(Triage)** 구조를 LLM 멀티에이전트 추론에 도입하면 탐색 효율을 크게 높일 수 있는지 검증했습니다.

## 2. 핵심 방법론 (MASTER 계층적 추론 토폴로지)
1. **Multimodal / Structured Translation Subsystem**:
   - 자연어 연구 목표를 검증된 시뮬레이션/실험 설정과 수렴 파라미터로 변환.
2. **계층적 멀티에이전트 협업 패턴**:
   - **Peer Review (동료 심사)**: 한 에이전트가 세운 가설과 실험안을 다른 비평가(Critic) 에이전트가 물리적 타당성·실패 위험·비용 관점에서 반박·보완.
   - **Triage-Ranking (트리아지 순위화)**: 여러 후보 실험안을 구조화된 평가 기준표(Triage-Forms)로 점수화해 가장 정보 가치가 높은 소수만 실행 큐에 올림.
3. **능동 학습(Active Learning) 결합**:
   - 집단 추론을 통과한 최상위 후보만 고비용 DFT/원자 시뮬레이션에 투입하고, 결과를 다시 에이전트 위원회에 피드백.

## 3. 주요 결과
- 전이금속 단일원자 흡착(CO adsorption) 및 M-N-C 촉매 탐색 문제에서, 시행착오 기반 기준선 대비 **고비용 DFT 시뮬레이션 횟수를 최대 90% 절감**.
- 단일 에이전트 대비 계층적 동료 심사·트리아지 구조가 불필요한 실패 시도를 크게 줄임을 입증.

## 4. 우리 프로젝트(`03_sdl`)에 적용할 수 있는 방안

우리 프로젝트는 이미 API 키 없이 로컬에서 실행 가능한 **3개의 서로 다른 모델 CLI(`agy` Gemini Neon, `claude` Opus 5.6, `codex` Astra 6.3)**를 [llm_agent.py](file:///home/jake/ai4sci-material/03_sdl/llm_agent.py)에 통합해 두었습니다. MASTER의 핵심 아이디어를 **가장 적은 비용으로 바로 적용**할 수 있는 최적의 환경입니다.

1. **이종 3모델 교차 동료 심사 (Cross-Model Peer Review)** — 대상: [llm_agent.py](file:///home/jake/ai4sci-material/03_sdl/llm_agent.py)
   - 예: **제안자(Proposer)**로 `claude(Opus 5.6)` 또는 `gnn_bo`가 후보와 가설을 내놓으면, **비평가(Reviewer)**로 `agy(Neon)` 또는 `codex(Astra 6.3)`가 “과도한 보정 낭비인지, 실패 경계 리스크를 과소평가했는지, `precise`를 쓸 타이밍인지”를 짧은 JSON으로 비평.
   - 단일 모델의 고유 편향(예: 이번 실험에서 `agy`가 보정을 4회나 과하게 수행해 실험 횟수가 줄었던 경향)을 다른 모델의 비평으로 바로 교정할 수 있습니다.
2. **구조화 트리아지 폼(Triage-Form) 도입** — 대상: [llm_agent.py](file:///home/jake/ai4sci-material/03_sdl/llm_agent.py), [dashboard.html](file:///home/jake/ai4sci-material/03_sdl/dashboard.html)
   - `bo_advisor_candidates` Top-5에 대해 LLM이 단순히 1개만 찍는 대신, 각 후보의 `탐색 가치 / 실패 리스크 / 비용 효율`을 1~5점으로 채점한 뒤 최종 1건을 선택하도록 JSON 스키마를 확장하면, 대시보드에서도 **왜 1순위가 2순위보다 나았는지** 투명하게 시각화할 수 있습니다.
3. **성공률·비용 트레이드오프 메타 감독관 (Budget Governor)** — 대상: [llm_agent.py](file:///home/jake/ai4sci-material/03_sdl/llm_agent.py)
   - 남은 예산 구간(초반 탐색 / 중반 집중 / 막판 검증)에 따라 심의 기준 가중치를 자동으로 전환해, 3모델 합의 기반의 안정적 폐루프를 구축할 수 있습니다.
