# SDL 최신 연구 논문 정리 (`papers/`)

Self-Driving Lab(SDL) 최신 논문 3편을 정리하고, 작성 당시 실험에 적용할 아이디어를 정리한 디렉토리입니다.

## 논문 목록

| 번호 | 파일 | 논문 | 핵심 키워드 | 당시 실험 핵심 적용 포인트 |
|---|---|---|---|---|
| 1 | [01_pibo_sdl_wakabayashi_2026.md](01_pibo_sdl_wakabayashi_2026.md) | Wakabayashi & Otsuka (2026, `arXiv:2608.26016`) | Physics-Informed BO, Cost-Aware Acquisition, Multi-Objective | `cEI / cost` 통합 비용-정보이득 획득 함수, 다목적 파레토(qEHVI) |
| 2 | [02_mapps_zhou_2025.md](02_mapps_zhou_2025.md) | Zhou et al. (2025, `arXiv:2506.05616`, **MAPPS**) | Dynamic Planning, MLIP Tooling, Scientific Mediator | 실패 원인 성찰(Reflection) 메모리, 대시보드 Human-in-the-Loop 피드백 |
| 3 | [03_master_rothfarb_2025.md](03_master_rothfarb_2025.md) | Rothfarb, Kort-Kamp et al. (2025, `arXiv:2512.13930`, **MASTER**) | Hierarchical Multi-Agent, Peer Review, Triage-Ranking | `agy`·`claude`·`codex` 3모델 교차 비평(Peer Review) 및 순위 심의 |

## 당시 실험 적용 우선순위 로드맵

> 아래 제안과 파일명은 [작성 당시 코드](https://github.com/Jake-Song/ai4sci-material/tree/052bb8772457021219bb8e7691c2855eafca3440)를 기준으로 합니다.

1. **P1 · 비용 인식 획득 함수 (`planners.py`)**: `fast`(1) · `precise`(4) · `calibrate`(2) 선택을 휴리스틱 대신 단위 비용당 정보 이득(VoI / cost)으로 통합.
2. **P1 · 멀티모델 Peer Review (`llm_agent.py`)**: 이미 연동된 `agy(Neon)` · `claude(Opus 5.6)` · `codex(Astra 6.3)` 중 한 모델이 제안하고 다른 모델이 비평·검증하는 2단계 심의 모드 구현.
3. **P2 · 실패 성찰 메모리 & HITL (`llm_agent.py`, `dashboard.py`)**: 합성 실패 직후 원인 성찰 요약을 누적하고, 웹 대시보드에서 사람이 제약·힌트를 주입할 수 있는 입력창 추가.
4. **P2 · 다목적 파레토 최적화 (`lab.py`, `planners.py`)**: 단일 성능 최대화에서 `성능(최대화) + 원재료/열처리 비용(최소화)` 2목적 최적화로 확장.
5. **P3 · 비동기 장비 큐 & 오픈소스 MLIP 어댑터 (`lab.py`, `gnn_prior.py`)**: 비동기 Job Queue 및 MACE-MP-0 / MatterSim 사전학습 모델 어댑터 연결.
