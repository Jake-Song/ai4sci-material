# 02. MAPPS: Toward Greater Autonomy in Materials Discovery Agents: Unifying Planning, Physics, and Scientists

- **저자**: Lianhao Zhou et al.
- **발표**: 2025 (`arXiv:2506.05616`)
- **분야**: Autonomous Materials Discovery Agents, Multi-Agent Planning, Physics Foundation Models

---

## 1. 문제 의식
- 기존 소재 탐색용 LLM 에이전트들은 미리 하드코딩된 고정 파이프라인(1단계→2단계→3단계) 안에서만 움직여, 예기치 못한 실험 실패나 새로운 목표에 유연하게 대응하지 못했습니다.
- 또한 물리 시뮬레이션(MLIP/DFT) 결과 해석, 오류 복구, 인간 연구자의 도메인 직관을 하나의 폐루프 안에 통합하는 구조가 부족했습니다.

## 2. 핵심 아키텍처 (MAPPS 3계층)
1. **Workflow Planner**:
   - 고수준 연구 목표를 받아 필요한 탐색·계산·검증 단계를 동적으로 계획.
2. **Tool Code Generator**:
   - 정해진 고정 함수만 호출하는 대신, 필요에 따라 머신러닝 힘장(MLIP) 등 물리 파운데이션 모델을 호출하는 실행 코드를 생성·실행.
3. **Scientific Mediator**:
   - 실행 오류·합성 실패를 분석하는 **자동 성찰(Error Reflection) 및 복구 루프**를 담당.
   - 중간 지점에서 **인간 연구자의 피드백(Human-in-the-Loop, HITL)**을 받아 제약 조건이나 탐색 방향을 자연스럽게 반영.

## 3. 주요 결과
- MP-20 결정 소재 벤치마크에서 기존 생성 모델 기준선 대비 구조적 안정성·고유성·신규성(SUN) 지표를 **최대 5배 향상**.
- 에이전트가 실패 로그를 스스로 성찰하고 다음 스텝을 수정할 때 전체 탐색 효율과 성공률이 크게 개선됨을 입증.

## 4. 우리 프로젝트(`03_sdl`)에 적용할 수 있는 방안

1. **실패 원인 성찰(Error Reflection) 메모리 추가** — 대상: [llm_agent.py](file:///home/jake/ai4sci-material/03_sdl/llm_agent.py), [orchestrator.py](file:///home/jake/ai4sci-material/03_sdl/orchestrator.py)
   - 현재 `llm_agent.py`는 최근 10~12개 원시 로그만 프롬프트에 넣습니다.
   - `FAILED_PHASE_SEPARATION`, `FAILED_THERMAL_CRACKING`, `FAILED_INCOMPLETE_SYNTHESIS`가 발생할 때마다 짧은 **성찰(Reflection) 요약**을 `memory.jsonl`에 누적해 다음 턴 프롬프트에 주입하면, 긴 캠페인(예산 60+)에서도 앞서 발견한 실패 경계 지식을 잊지 않습니다.
2. **대시보드 Human-in-the-Loop(HITL) 지침 주입** — 대상: [dashboard.py](file:///home/jake/ai4sci-material/03_sdl/dashboard.py), [dashboard.html](file:///home/jake/ai4sci-material/03_sdl/dashboard.html), [llm_agent.py](file:///home/jake/ai4sci-material/03_sdl/llm_agent.py)
   - 웹 대시보드에서 사람이 중간에 메모(예: *“온도 400°C 이상은 시도하지 말고 A 30~45% 구간을 집중 검증해”*)를 입력해 `guidance.txt`에 저장하면, 다음 스텝 LLM 프롬프트가 이를 자동으로 읽어 탐색에 반영하는 Scientific Mediator 기능을 구현할 수 있습니다.
3. **외부 물리 파운데이션 모델 플러그인화** — 대상: [gnn_prior.py](file:///home/jake/ai4sci-material/03_sdl/gnn_prior.py)
   - `GNNPriorModel` 인터페이스를 추상화해, 로컬 합성 GNN뿐 아니라 MACE-MP-0 / MatterSim / CHGNet 같은 실제 사전학습 MLIP를 교체해 붙일 수 있게 확장할 수 있습니다.
