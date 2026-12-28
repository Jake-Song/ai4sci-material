# ai4sci-material · AI Scientist Loop

과학 실험 선택·가설 제출·재현 검증·대시보드 시각화를 위한 **AI Scientist 루프** 구현입니다.

## 구조

- `common/`: 상태 비저장 실험 프로토콜(`sdl.py`), 멀티 CLI LLM 백엔드(`llm.py`, `codex.py`), 아티팩트/내비게이션 유틸리티
- `scientist/`:
  - 루프 엔진: `benchmark.py`(캠페인 실행·재생·집계), `planner.py`(LLM/Hybrid 플래너), `metrics.py`, `blind.py`, `compare_recovery.py`
  - 기본 실험 환경 4종 + 박막 공정 복구: `design.py`, `causal.py`, `discovery.py`, `recovery.py`, `film_recovery.py`, `process_lab.py`, `data/`
  - 웹 UI: `dashboard.html`, `labs.html`, `design.html`, `causal.html`
- `dashboard.py`: 로컬 웹 대시보드 서버 (`/scientist`, `/scientist/lab`, `/design`, `/causal`)

## 설치 및 실행

```sh
test -x .venv/bin/python || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 수치 대조군 벤치마크 실행 및 재생 검증 (네트워크·LLM 호출 없음)
.venv/bin/python scientist/benchmark.py --seeds 250
.venv/bin/python scientist/benchmark.py --replay

# 대시보드 실행
.venv/bin/python dashboard.py --port 8765
```

자세한 실행 옵션(비용·예산 변경, 박막 공정 복구, Full vs Blind LLM 비교)은 [scientist/README.md](scientist/README.md)와 [scientist/RECOVERY.md](scientist/RECOVERY.md)를 참고하세요.

## 테스트

```sh
.venv/bin/python -m unittest discover -s tests -t . -v
```
