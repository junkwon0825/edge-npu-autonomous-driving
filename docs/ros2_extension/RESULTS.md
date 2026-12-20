구현 코드는 비공개 저장소, 이 폴더는 결과와 근거 요약

# ROS 2 확장: 결과 요약 (2026-12-19)

**출처**
- 구현과 run별 기록은 비공개 저장소 `carla-npu-driving`에 있습니다.
- 이 폴더에는 다음만 둡니다:
  - 결과 요약 CSV(`results/`)
  - 핵심 그림(`img/`)
  - 조사 요약([`INVESTIGATION.md`](INVESTIGATION.md))
- CSV에 없는 숫자에는 비공개 저장소의 출처 파일 이름을 적었습니다.

**범위**
- 시뮬레이션 전용입니다(CARLA 0.9.16). 실차에서 검증하지 않았습니다.
- ROS 2 스택은 GPU 경로(mode A)만 다룹니다. **RNGD NPU 경로는 이 비교에 포함되지 않습니다.**
- min_gap은 시뮬레이터 내부 상대 비교용입니다. 절댓값은 실제 제동 여유가 아닙니다(미끄러짐 물리 포함, [INVESTIGATION.md](INVESTIGATION.md) §4).

## 구조
![ROS graph](img/rqt_graph.png)

- **노드 4개:** V3 GPU 루프(YOLO26n + Lane U-Net, AEB, LKA)를 WSL 2의 ROS 2 Jazzy 노드 4개로 나눴습니다:
  - `carla_bridge` → `perception` → `planner_control`
  - 관측용 `latency_monitor`. lockstep 밖에서 돕니다.
- **lockstep:** bridge는 step n의 ControlCmd를 받은 뒤 다음 tick을 진행합니다.
- **결과 사용 규칙:** 인지 결과는 원래 V3 규칙대로 지연 L의 `ceil(L / 10 ms)` 틱 뒤에 쓰고, stale 기준은 0.3 s입니다.
- **가용성 모드:**
  - `inference_only`: L로 추론 시간을 넣습니다.
  - `end_to_end`: 이미지 수신 → 명령 발행 전체(CLOCK_MONOTONIC)를 넣습니다.
- **동등성 검증:** fake CARLA 월드에서 노드 코어의 결과가 원본 `v3.run()`과 모든 틱·모든 필드에서 같았습니다.

## 1. 공정 비교: 모든 조건 warm-up 2 (조건당 N = 10, curve_lead_brake 50 km/h)
출처: [`results/fair_summary.csv`](results/fair_summary.csv), [`results/fair_tests.csv`](results/fair_tests.csv)

![min_gap per run](img/fair_min_gap.png)

| 시스템 | 단일 제동 | 첫 제동 s | 검출 Data Age p50 / p95 (sim, ms) |
|---|---|---|---|
| A Windows, 원본 스크립트 | 6/10 | 0.634 | 30 / 30 |
| B WSL, 원본 스크립트 | 3/10 | 0.638 | 20 / 40 |
| C ROS 2 reliable / inference_only | 7/10 | 0.632 | 20 / 35 |
| C ROS 2 reliable / end_to_end | 3/10 | 0.543 | 35 / 50 |

**읽는 법**
- 쌍별 Fisher p는 0.18–1.0입니다. **N = 10에서 시스템 간 차이를 확인하지 못했습니다.** 같음을 보인 것은 아닙니다.
- end_to_end는 inference_only보다 첫 제동이 0.089 s 빨랐습니다(CI 0.069–0.109).
- min_gap 평균은 두 제동 경로(단일 / 두 번)의 혼합이라 경로 비율을 주로 반영합니다.
- 그림의 회색 띠는 v3.1 기준선 범위(3.98–5.91 m, [`experiments/results/v3_1_summary.md`](../../experiments/results/v3_1_summary.md))입니다.

## 2. warm-up 대조 (4조건 × N = 10)
출처: [`results/warmup_summary.csv`](results/warmup_summary.csv), [`results/warmup_tests.csv`](results/warmup_tests.csv)

![warm-up control](img/warmup_min_gap.png)

| 조건 | 단일 제동 | 첫 검출 추론 ms (범위) | 첫 검출 수락 s (범위) |
|---|---|---|---|
| B cold(원본) | 0/10 | 373.5–486.0 | 0.40–0.52 |
| B + warm-up 2 | 3/10 | 16.0–33.1 | 0.02–0.04 |
| C warm-up 2(기본값) | 7/10 | 17.3–38.4 | 0.02–0.04 |
| C cold(warm-up 0) | 0/10 | 490.7–1072.1 | 0.51–1.09 |

- **C에서 warm-up을 끄면 단일 제동이 7/10 → 0/10으로 줄었습니다(Fisher p = 0.003).**
- 틱별 추적으로 첫 추론 지연(GPU warm-up)에서 갈라지는 것을 찾고, warm-up을 끄면 차이가 사라짐을 대조 실험으로 확인했습니다([INVESTIGATION.md](INVESTIGATION.md) §1–2).

## 3. ROS 경로 지연 주입 (end_to_end, warm-up 2)
출처: 비공개 저장소 `experiments/results/inject50+inject50w_summary.md`, `inject30_summary.md`

![delay injection](img/inject50_inject50w_inject30_curve.png)

| 주입 ms (50 km/h) | N | 충돌 | 검출 Data Age p50 ms | capture→cmd p50 ms |
|---|---|---|---|---|
| 0 | 10 | 0 | 40 | 35.2 |
| 25 | 10 | 0 | 70 | 62.8 |
| 50 | 10 | 0 | 90 | 86.0 |
| 100 | 10 | 0 | 140 | 135.0 |
| 200 | 10 | 0 | 250 | 241.9 |
| 250 | 5 | 0 | 290 | 289.9 |
| 300 | 10 | 10 | 수락 0건 | 340.3 |

- **절벽은 250~300 ms 사이입니다.** 경로 지연이 stale 기준 0.3 s를 넘는 구간입니다.
  - 250 ms에서는 run당 56–95건이 stale로 버려졌지만 충돌은 0/5였습니다.
  - 300 ms에서는 수락된 검출이 0건이었고 10/10 충돌했습니다.
- **30 km/h(N = 3):** 주입 지연이 늘수록 여유가 줄어드는 경향만 봅니다.

## 4. 전송 비용과 QoS
출처: [`results/be_resend_summary.csv`](results/be_resend_summary.csv), 비공개 저장소 `experiments/results/transport_modes.md`

- **단계별 전송 시간**(reliable, run p50):
  - 이미지 bridge → perception: 약 13.5 ms 또는 3.3 ms. run마다 대체로 둘 중 하나이고 원인은 미확인입니다.
  - perception → planner: 0.8 ms
  - 명령: 0.4 ms
- **best_effort / depth 1:**
  - tick 재발행이 없으면 완주 0/20이었습니다. 이미지 하나만 잃어도 lockstep이 멈춥니다.
  - opt-in tick 재발행(200 ms)으로 20/20 완주했습니다.
  - end_to_end에서는 재발행 대기가 가용성 지연에 들어가므로, 순수한 QoS 비교가 아닙니다.

## 한계
- 시뮬레이션 전용이고 실차 미검증입니다. RNGD 경로는 ROS 2 스택에 없습니다.
- 조건당 N = 10입니다(지연 주입 30 km/h는 N = 3). "차이를 확인하지 못함"은 "같음"이 아닙니다.
- 이미지 전송이 두 값으로 갈리는 원인은 확인하지 못했습니다.
- 미끄러짐 물리 때문에 min_gap 절댓값은 부풀려진 값입니다([INVESTIGATION.md](INVESTIGATION.md) §4).
