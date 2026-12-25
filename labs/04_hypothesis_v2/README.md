# 04 · 가설 2.0: Batch BO 대비 원인 분리와 다중 흡착종 검증

[대시보드](http://127.0.0.1:8765/hypothesis-v2) · [오프라인 보고서](../../outputs/hypothesis_v2/report.html) · [아카이브 풀](data/pool.json) · [아카이브 호출](data/calls.json)

## 2026-12-25 결과

OC20 OOD 3종 흡착종(`CH · CHO · NH2`, 총 900개 구조, 9그룹 × 2초기조건 = 18회 탐색, 14건 예산)에서 6개 전략을 비교한 결과입니다.

| 전략 | 목표 도달 (`±0.05 eV`) | 성공 시 첫 도달 | 상위 1% | 최종 거리 평균 | AUC (`6→14건`) |
|---|---:|---:|---:|---:|---:|
| A · GNN only | 14/18 (77.8%) | 9.3건 | 16/18 | 0.0299 eV | 0.0864 eV |
| B1 · Vanilla BO | 14/18 (77.8%) | 9.6건 | 12/18 | 0.0323 eV | 0.0980 eV |
| B2 · Batch BO (KB) | 13/18 (72.2%) | 9.4건 | 11/18 | 0.0373 eV | 0.0950 eV |
| C · 무작위 영역 | 628/900 (69.8%) | 9.5건 | 429/900 | 0.0384 eV | 0.1011 eV |
| D1 · LLM 고정+화학/2D | 12/18 (66.7%) | 8.5건 | 12/18 | 0.0385 eV | 0.0913 eV |
| D2 · LLM 적응형+Prior | 13/18 (72.2%) | 9.4건 | 11/18 | 0.0373 eV | 0.0953 eV |

- **인과 분리**: `D1 − B2` 평균 `+0.0013 eV` (95% CI `[-0.0106, +0.0153]`, 3승 13무 2패), `D2 − B2` 평균 `0.0000 eV` (0승 18무 0패). `CHO`와 `NH2`에서는 frozen eSCN 자체(`A`)가 이미 상위 1% 12/12로 매우 정확해 최종 거리 기준 LLM 우위가 일반화되지 않았다.
- **초기 탐색 vs 보수적 게이팅**: `D1`은 2D 복합 화학/기하 조건을 62.5%(45/72회) 활용하며 최단 첫 도달(8.5건)과 개별 라운드 KB 2위 추월 38/72회(평균 배치 이득 `+0.0253 eV`)를 보였다. `D2`는 7/72회(9.7%)만 개입하고 65회는 Batch BO를 유지해 보수적 안전장치로 작동했다.
- **가설 적중률**: 동시 적중은 `D1` 24/72 (기준선 22/72), `D2` 31/72 (기준선 30/72)였다.

## 실험 목적

Lab 03(`03_hypothesis`)에서 `GNN + BO + LLM 가설` 전략(D)이 가장 좋은 최종 거리를 기록했지만, 두 가지 질문이 남았습니다.

1. **원인 분리 (RQ1)**: 성능 향상이 *물리적 가설의 적중* 덕분인가, 아니면 *BO 상위 4개 밖을 강제로 열어준 배치 다양성* 덕분인가?
2. **파이프라인 고도화 및 일반화 (RQ2·RQ3)**: 화학·전자 서술자(d-전자 수, 전기음성도, 전이금속 비율), 1D/2D 복합 조건 영역, **적응형 개입(Adaptive Gating) + 잔차 Prior 선택**을 적용하고 다중 흡착종(`CH`, `CHO`, `NH2`)과 더 긴 예산(`6→14건`)으로 확장했을 때도 Batch BO를 유의하게 이기는가?

## 데이터와 전략

- **데이터**: OC20 S2EF `val_ood_both`에서 3종 흡착종(`CH`, `CHO`, `NH2`) × 3그룹 × 100개 = 총 **900개** 구조 (Lab 02 제외 목록 반영, 중복 시스템 없음). 목표 에너지는 `-0.50 eV` (`±0.05 eV` 이내 성공).
- **예산**: 그룹별 무작위 초기 6건 × 2개 초기 조건 = **18회 탐색**, 라운드당 2건 × 4라운드 (총 14건 관측).
- **비교 전략 (6개)**:
  - `A · GNN only`: Frozen eSCN 단독 Top-2
  - `B1 · Vanilla BO`: 잔차 GP + Expected Improvement Top-2
  - `B2 · Batch BO (Kriging Believer)`: 1번 후보를 GP 평균으로 가상 관측해 분산을 줄인 뒤 2번 후보 선택 (순수 통계적 배치 다양성 대조군)
  - `C · Random Region`: BO 1위 + 무작위 1D/2D 영역 1위 (그룹·초기조건당 50회 반복)
  - `D1 · LLM Fixed + Chem/2D`: BO 1위 + LLM이 고른 화학/기하 1D·2D 영역의 BO 1위
  - `D2 · LLM Adaptive + Prior`: LLM이 `Batch BO 2위 유지(override=false)` vs `가설 영역에 잔차 방향/강도 Prior를 반영해 교체(override=true)`를 스스로 결정

## 실행

```sh
# 1) 다중 흡착종 풀 준비 (CH는 Lab 03 eSCN 캐시 재사용)
outputs/property/.venv/bin/python labs/04_hypothesis_v2/pool.py --workers 8

# 2) 무비용 기준선(A, B1, B2, random) 검증
outputs/property/.venv/bin/python labs/04_hypothesis_v2/benchmark.py --baselines-only

# 3) 전체 라이브 실행 (Codex CLI 로그인 필요)
outputs/property/.venv/bin/python labs/04_hypothesis_v2/benchmark.py --live --effort medium --workers 6

# 4) 저장된 호출 검증 재생 및 단위 테스트
outputs/property/.venv/bin/python labs/04_hypothesis_v2/benchmark.py --replay
outputs/property/.venv/bin/python -m unittest discover -s labs/04_hypothesis_v2 -v
```
