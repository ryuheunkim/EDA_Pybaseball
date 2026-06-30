# pitch_dataset 컬럼 설명서

`build_pitch_dataset.py`로 생성되는 `pitch_dataset.parquet`의 전체 컬럼 설명.  
각 행은 MLB 정규시즌의 **투구(pitch) 1개**를 나타내며, 모든 피처는 해당 투구가 **던져지기 이전** 상태를 기준으로 계산됩니다.

---

## 목차

1. [식별자 / 컨텍스트](#1-식별자--컨텍스트)
2. [Dataset 1 — 경기 상황](#2-dataset-1--경기-상황)
3. [Dataset 2 — 경기 중요도](#3-dataset-2--경기-중요도)
4. [Dataset 3 — 과거 이력](#4-dataset-3--과거-이력)
5. [Dataset 4 — Trackman 피지컬](#5-dataset-4--trackman-피지컬)
6. [타겟 변수](#6-타겟-변수)

---

## 1. 식별자 / 컨텍스트

모델 학습에 직접 사용하지 않고 필터링·조인·분석에 활용하는 메타 정보.

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `game_date` | datetime | 경기 날짜 |
| `game_year` | int | 시즌 연도 (2019~2024) |
| `game_pk` | int | MLB 경기 고유 ID |
| `pitcher` | int | 투수 MLBAM ID |
| `batter` | int | 타자 MLBAM ID |
| `player_name` | str | 투수 이름 (성, 이름 순) |
| `p_throws` | str | 투수 투구 손 (`R` / `L`) |
| `stand` | str | 타자 타격 방향 (`R` / `L`) |
| `home_team` | str | 홈팀 약어 (예: `NYY`) |
| `away_team` | str | 원정팀 약어 |
| `at_bat_number` | int | 해당 경기에서 몇 번째 타석인지 |
| `pitch_number` | int | 해당 타석에서 몇 번째 투구인지 |
| `pitch_type` | str | 구종 코드 (예: `FF`, `SL`, `CH`) |
| `pitch_name` | str | 구종 이름 (예: `4-Seam Fastball`) |
| `description` | str | 투구 결과 상세 (예: `swinging_strike`, `called_strike`, `ball`) |
| `events` | str | 타석 종료 이벤트 (아웃·안타 등, 타석이 끝난 마지막 투구에만 기록) |
| `type` | str | 투구 결과 요약 (`S`=스트라이크, `B`=볼, `X`=인플레이) |

### 구종 코드 목록

| 코드 | 구종 |
|------|------|
| `FF` | 4심 패스트볼 |
| `SI` | 싱커 (2심) |
| `FC` | 커터 |
| `SL` | 슬라이더 |
| `CH` | 체인지업 |
| `CU` | 커브 |
| `KC` | 너클커브 |
| `FS` | 스플리터 |
| `ST` | 스위퍼 |
| `SV` | 스윕 (신형) |
| `EP` | 에퍼스 |
| `FO` | 포크볼 |
| `KN` | 너클볼 |
| `CS` | 슬로커브 (구분류) |
| `FA` | 패스트볼 (비분류) |

---

## 2. Dataset 1 — 경기 상황

투구 직전의 볼카운트·이닝·점수·주자 상황. Statcast 원본 제공 + 파생 피처.

### 볼카운트

| 컬럼 | 타입 | 설명 | 범위 |
|------|------|------|------|
| `balls` | int | 현재 볼 수 | 0–3 |
| `strikes` | int | 현재 스트라이크 수 | 0–2 |
| `outs_when_up` | int | 현재 아웃 수 | 0–2 |
| `pitcher_ahead` | int(0/1) | 스트라이크 > 볼 (투수 우세 카운트) | — |
| `pitcher_behind` | int(0/1) | 볼 > 스트라이크 (투수 불리 카운트) | — |
| `full_count` | int(0/1) | 풀카운트 (3B 2S) | — |
| `two_strikes` | int(0/1) | 투 스트라이크 (결정구 상황) | — |
| `two_outs` | int(0/1) | 투 아웃 | — |

### 이닝

| 컬럼 | 타입 | 설명 | 범위 |
|------|------|------|------|
| `inning` | int | 현재 이닝 번호 | 1– |
| `is_top_inning` | int(0/1) | 1 = 초 (원정팀 공격), 0 = 말 (홈팀 공격) | — |
| `is_late_inning` | int(0/1) | 7이닝 이후 여부 (후반 긴박 상황) | — |

### 점수

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `bat_score` | int | 공격팀(타자팀) 점수 |
| `fld_score` | int | 수비팀(투수팀) 점수 |
| `score_diff` | int | 투수팀 점수 − 타자팀 점수 (양수 = 투수팀 리드) |

### 주자 상황

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `on_1b_flag` | int(0/1) | 1루 주자 유무 |
| `on_2b_flag` | int(0/1) | 2루 주자 유무 |
| `on_3b_flag` | int(0/1) | 3루 주자 유무 |
| `runner_situation` | int | 주자 상황 3비트 인코딩: 1루=+1, 2루=+2, 3루=+4 (0~7) |
| `risp` | int(0/1) | 득점권 주자 (2루 또는 3루에 주자) |

> `runner_situation` 값 해석:  
> 0=주자 없음, 1=1루만, 2=2루만, 3=1·2루, 4=3루만, 5=1·3루, 6=2·3루, 7=만루

---

## 3. Dataset 2 — 경기 중요도

기대 승률(Win Expectancy) 기반 상황 중요도. Baseball Savant 원본 + 파생.

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `home_win_exp` | float | 투구 **직전** 홈팀 기대 승률 (0~1). Statcast 원본 제공 |
| `pitcher_team_win_exp` | float | 투수팀 기준으로 변환한 기대 승률. 홈팀이 투수면 `home_win_exp`, 원정팀이 투수면 `1 − home_win_exp` |
| `delta_home_win_exp` | float | 해당 투구로 인한 홈팀 기대 승률 변화량. Statcast 원본 제공 |
| `abs_delta_win_exp` | float | `delta_home_win_exp`의 절댓값. 해당 투구의 경기 영향도 proxy |
| `delta_run_exp` | float | 해당 투구로 인한 기대 득점 변화량. Statcast 원본 제공 |
| `abs_delta_run_exp` | float | `delta_run_exp`의 절댓값 |
| `game_decided` | int(0/1) | 투수팀 기대 승률이 95% 초과 또는 5% 미만 ('사실상 결정된 경기') |

> **레버리지 인덱스(LI)**: Statcast에서 직접 제공하지 않습니다. `abs_delta_win_exp`를 LI의 근사치로 활용하거나, `pitcher_team_win_exp`가 0.5에 가까울수록 상황 중요도가 높다고 해석할 수 있습니다.

---

## 4. Dataset 3 — 과거 이력

**데이터 리케이지 방지**: 모든 이력 피처는 `shift(1)`을 적용하여 현재 투구를 포함하지 않고 **이전 투구까지의 정보**만 반영합니다. 따라서 첫 번째 투구는 `NaN`입니다.

---

### 4-1. asof 누적 통계 (`asof_*`)

해당 투수의 데이터 시작 시점부터 **현재 투구 직전까지의 전체 누적 평균** (expanding mean).  
데이터가 쌓일수록 안정적인 "커리어 평균" 수준으로 수렴합니다.

#### 성과 지표

| 컬럼 | 설명 |
|------|------|
| `asof_strike_rate` | 누적 스트라이크 비율 (called + swinging + foul) |
| `asof_ball_rate` | 누적 볼 비율 |
| `asof_whiff_rate` | 누적 헛스윙 비율 (swinging_strike + swinging_strike_blocked + missed_bunt) |
| `asof_called_strike_rate` | 누적 낫아웃(루킹) 비율 |
| `asof_in_play_rate` | 누적 인플레이 타구 비율 |
| `asof_mean_release_speed` | 누적 평균 구속 (mph) |
| `asof_mean_release_spin_rate` | 누적 평균 회전수 (rpm) |

#### 구종 사용 비율 (`asof_pct_*`)

투수가 해당 구종을 **얼마나 자주 던져왔는지**의 누적 비율.

| 컬럼 | 설명 |
|------|------|
| `asof_pct_FF` | 4심 패스트볼 사용 비율 |
| `asof_pct_SI` | 싱커 사용 비율 |
| `asof_pct_FC` | 커터 사용 비율 |
| `asof_pct_SL` | 슬라이더 사용 비율 |
| `asof_pct_CH` | 체인지업 사용 비율 |
| `asof_pct_CU` | 커브 사용 비율 |
| `asof_pct_KC` | 너클커브 사용 비율 |
| `asof_pct_FS` | 스플리터 사용 비율 |
| `asof_pct_ST` | 스위퍼 사용 비율 |
| `asof_pct_SV` | 스윕 사용 비율 |
| `asof_pct_KN` | 너클볼 사용 비율 |
| (기타) | 해당 투수가 실제로 사용한 구종만 컬럼 생성됨 |

---

### 4-2. 최근 N구 이동평균 (`recent_*`)

직전 **300구**(기본값)의 rolling 평균. 투수의 **최근 상태**를 반영합니다.  
`--recent-window` 옵션으로 변경 가능. 최소 10구 이상 있어야 계산됩니다.

| 컬럼 | 설명 |
|------|------|
| `recent_strike_rate` | 최근 N구 스트라이크 비율 |
| `recent_whiff_rate` | 최근 N구 헛스윙 비율 |
| `recent_called_strike_rate` | 최근 N구 낫아웃 비율 |
| `recent_mean_release_speed` | 최근 N구 평균 구속 (mph) |
| `recent_mean_release_spin_rate` | 최근 N구 평균 회전수 (rpm) |
| `recent_pct_FF` | 최근 N구 중 4심 패스트볼 비율 |
| `recent_pct_SL` | 최근 N구 중 슬라이더 비율 |
| `recent_pct_CH` | 최근 N구 중 체인지업 비율 |
| (기타 구종) | 동일한 패턴으로 생성 |

> `asof_*` vs `recent_*`: `asof_*`는 시즌 전체 통산 성향, `recent_*`는 컨디션 변화·슬럼프 등 단기 트렌드를 포착합니다.

---

### 4-3. 직전 투구 정보 (`prev_*`)

**같은 경기 내** 바로 직전 투구의 특성. 배터리 구성·배구 패턴 피처로 활용.

| 컬럼 | 설명 |
|------|------|
| `prev_release_speed` | 직전 투구 구속 (mph) |
| `prev_release_spin_rate` | 직전 투구 회전수 (rpm) |
| `prev_pfx_x` | 직전 투구 수평 무브먼트 |
| `prev_pfx_z` | 직전 투구 수직 무브먼트 |
| `prev_plate_x` | 직전 투구 홈플레이트 좌우 위치 |
| `prev_plate_z` | 직전 투구 홈플레이트 상하 위치 |
| `prev_pitch_type` | 직전 구종 코드 (예: `FF`) |
| `prev_pitch_result` | 직전 투구 결과 (`S` / `B` / `X`) |
| `velo_diff_from_prev` | 현재 구속 − 직전 구속 (구속 변화량) |

> 경기 첫 투구에는 직전 투구가 없으므로 `NaN`.

---

### 4-4. 경기 내 누적 정보

| 컬럼 | 설명 |
|------|------|
| `pitches_in_game` | 이 투수가 해당 경기에서 **현재까지 던진 투구 수** (0-indexed, 현재 투구 미포함) |
| `pitches_in_inning` | 이 투수가 현재 이닝에서 던진 투구 수 (현재 투구 미포함) |
| `times_faced_batter_game` | 이 경기에서 현재 타자와 대면한 횟수 (0-indexed) |

> `pitches_in_game`은 투수 **피로도·투구 수 제한** 모델링에 활용합니다.  
> `times_faced_batter_game`이 0이면 처음 맞는 타자, 1이면 두 번째 대면.

---

## 5. Dataset 4 — Trackman 피지컬

MLB Statcast(Hawkeye/Trackman 시스템)가 측정한 투구의 **물리적 특성**. 모두 원본 제공.

### 구속

| 컬럼 | 단위 | 설명 |
|------|------|------|
| `release_speed` | mph | 릴리스 직후 구속 |
| `effective_speed` | mph | 타자가 실제로 반응해야 하는 체감 구속 (릴리스 포인트 거리 보정) |

### 회전

| 컬럼 | 단위 | 설명 |
|------|------|------|
| `release_spin_rate` | rpm | 릴리스 직후 회전수 |
| `spin_dir` | 도(°) | 스핀 축의 방향 (0~360°) |

### 무브먼트

PITCHf/x 좌표계 기준: X축=포수 오른쪽, Y축=홈→마운드, Z축=위.

| 컬럼 | 단위 | 설명 |
|------|------|------|
| `pfx_x` | inches | 수평 무브먼트 (중력·공기저항 제거 후, 회전에 의한 순수 횡방향 변화) |
| `pfx_z` | inches | 수직 무브먼트 (중력 제거 후, 회전에 의한 순수 종방향 변화) |

> `pfx_x` 양수 = 포수 기준 오른쪽(우투수 팔쪽), 음수 = 왼쪽(우투수 몸쪽)

### 홈플레이트 통과 위치

| 컬럼 | 단위 | 설명 |
|------|------|------|
| `plate_x` | feet | 홈플레이트 중앙 기준 좌우 위치 (포수 시점, 양수=오른쪽) |
| `plate_z` | feet | 홈플레이트 통과 높이 (지면 기준, 약 0.15~5.0 ft) |
| `sz_top` | feet | 타자별 스트라이크존 상단 높이 |
| `sz_bot` | feet | 타자별 스트라이크존 하단 높이 |

### 릴리스 포인트

| 컬럼 | 단위 | 설명 |
|------|------|------|
| `release_pos_x` | feet | 릴리스 포인트 좌우 위치 |
| `release_pos_y` | feet | 릴리스 포인트 전후 위치 (홈플레이트까지의 거리, 약 54~55 ft) |
| `release_pos_z` | feet | 릴리스 포인트 높이 |
| `release_extension` | feet | 투수판에서 릴리스 포인트까지의 거리 (클수록 타자에게 더 빠르게 느껴짐) |

### 초기 속도 벡터 (릴리스 순간)

| 컬럼 | 단위 | 설명 |
|------|------|------|
| `vx0` | ft/s | X방향(좌우) 속도 성분 |
| `vy0` | ft/s | Y방향(홈→마운드) 속도 성분 (음수, 공이 타자 쪽으로 이동) |
| `vz0` | ft/s | Z방향(상하) 속도 성분 |

### 가속도 벡터

| 컬럼 | 단위 | 설명 |
|------|------|------|
| `ax` | ft/s² | X방향 가속도 (공기저항 + 마그누스 효과 합산) |
| `ay` | ft/s² | Y방향 가속도 |
| `az` | ft/s² | Z방향 가속도 (중력 −32.174 ft/s² 포함) |

---

## 6. 타겟 변수

투구 성공 여부를 다양한 기준으로 정의. 실험 목적에 따라 선택.

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `pitch_success` | int(0/1) | **주 타겟**. 스트라이크(`is_strike=1`) 이거나 인플레이 타구 중 아웃(`type=X` AND `at_bat_is_out=1`). 투수 관점의 '유리한 투구' |
| `is_strike` | int(0/1) | `type == 'S'` 여부 (called strike + swinging strike + foul) |
| `is_whiff` | int(0/1) | 헛스윙 여부 (`swinging_strike`, `swinging_strike_blocked`, `missed_bunt`) |
| `is_called_strike` | int(0/1) | 낫아웃(루킹) 여부 (`description == 'called_strike'`) |
| `at_bat_is_out` | int(0/1) | 해당 타석이 아웃으로 끝났는지 (타석 마지막 투구에만 유의미) |

### 타겟 선택 가이드

| 목적 | 권장 타겟 |
|------|----------|
| 가장 일반적인 투구 성공 예측 | `pitch_success` |
| 스트라이크존 컨트롤 집중 분석 | `is_strike` |
| 구위(공의 힘) 분석 | `is_whiff` |
| 배구 전략 분석 (루킹) | `is_called_strike` |

> **주의**: `at_bat_is_out`은 타석 단위 결과를 투구 행에 붙인 것입니다.  
> 타석의 마지막 투구가 아닌 경우 `events`가 비어 있으므로, 단독 타겟으로는 부적합합니다. `pitch_success` 산출에 보조적으로 사용됩니다.

---

## 부록: `description` 값 목록

`description` 컬럼에 들어올 수 있는 주요 값과 의미.

| 값 | 의미 | type |
|----|------|------|
| `called_strike` | 낫아웃 | S |
| `swinging_strike` | 헛스윙 | S |
| `swinging_strike_blocked` | 포수가 블로킹한 헛스윙 | S |
| `foul` | 파울 | S |
| `foul_tip` | 파울팁 (포수 직접 잡으면 탈삼진) | S |
| `foul_bunt` | 번트 파울 | S |
| `missed_bunt` | 번트 헛스윙 | S |
| `ball` | 볼 | B |
| `blocked_ball` | 포수가 블로킹한 볼 | B |
| `hit_by_pitch` | 몸에 맞는 공 | B |
| `hit_into_play` | 인플레이 타구 | X |
| `hit_into_play_score` | 인플레이 타구 (득점) | X |
| `hit_into_play_no_out` | 인플레이 타구 (아웃 없음) | X |
