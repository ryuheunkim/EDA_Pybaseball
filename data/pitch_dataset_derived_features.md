# pitch_dataset 파생(engineered) 피처 문서

`build_pitch_dataset.py`가 Statcast 원본 컬럼을 가공해서 **직접 계산/생성**한 피처만 정리합니다.
Statcast에서 그대로 가져온 원본 컬럼(`release_speed`, `pfx_x`, `home_win_exp`, `balls`, `pitch_type` 등)은 제외했습니다.
전체 컬럼(원본 + 파생) 설명은 [pitch_dataset_columns.md](pitch_dataset_columns.md) 참고.

---

## 1. 전처리 단계 (`preprocess`)

| 피처 | 계산 로직 | 코드 위치 |
|------|----------|----------|
| `on_1b_flag` / `on_2b_flag` / `on_3b_flag` | 원본 `on_1b`/`on_2b`/`on_3b`(주자 선수 ID, 없으면 NaN)를 `notna()`로 0/1 플래그 변환 | [build_pitch_dataset.py:195-199](build_pitch_dataset.py#L195-L199) |

`game_year`는 수집 단계(`pull_statcast_month`)에서 연도 루프 값을 그대로 주입한 컬럼이라 파생이라기보다 태깅에 가깝지만, Statcast 응답에 없는 값이므로 참고로 표기합니다 ([build_pitch_dataset.py:126-131](build_pitch_dataset.py#L126-L131)).

---

## 2. Dataset 1: 경기 상황 (`build_game_situation_features`)

| 피처 | 계산 로직 |
|------|----------|
| `score_diff` | `fld_score(수비=투수팀) - bat_score(공격=타자팀)`. 양수 = 투수팀 리드 |
| `runner_situation` | `on_1b_flag*1 + on_2b_flag*2 + on_3b_flag*4` (3비트 인코딩, 0~7) |
| `risp` | `on_2b_flag==1 OR on_3b_flag==1` |
| `is_top_inning` | `inning_topbot == "Top"` |
| `is_late_inning` | `inning >= 7` |
| `pitcher_ahead` | `strikes > balls` |
| `pitcher_behind` | `balls > strikes` |
| `full_count` | `balls==3 AND strikes==2` |
| `two_strikes` | `strikes == 2` |
| `two_outs` | `outs_when_up == 2` |

코드 위치: [build_pitch_dataset.py:217-242](build_pitch_dataset.py#L217-L242)

---

## 3. Dataset 2: 경기 중요도 (`build_importance_features`)

| 피처 | 계산 로직 |
|------|----------|
| `pitcher_team_win_exp` | Top이닝(원정 공격)이면 `home_win_exp` 그대로, Bot이닝(홈 공격)이면 `1 - home_win_exp` — 즉 항상 **투수팀 기준**으로 재정렬한 기대승률 |
| `game_decided` | `pitcher_team_win_exp > 0.95 OR < 0.05` (사실상 승부가 결정된 경기 근사) |
| `abs_delta_win_exp` | `delta_home_win_exp`의 절댓값 (투구 영향도 proxy) |
| `abs_delta_run_exp` | `delta_run_exp`의 절댓값 |

코드 위치: [build_pitch_dataset.py:269-292](build_pitch_dataset.py#L269-L292)

---

## 4. Dataset 3: 과거 이력 (`build_pitcher_history_features`)

**공통 원칙**: 모든 이력 피처는 투수별로 정렬 후 `shift(1)`을 적용 — 현재 투구를 제외한 **이전 시점까지의** 값만 사용 (레이키지 방지).

### 4-1. `asof_*` — 투수별 누적 평균 (expanding mean, shift(1))

이진 지표(`_strike`, `_ball`, `_whiff`, `_called_strike`, `_in_play`)와 실수 지표(`release_speed`, `release_spin_rate`), 구종 원-핫(`_pt_{PITCH_TYPE}`)에 대해 `groupby("pitcher").expanding().mean().shift(1)` 적용.

| 피처 | 원본 소스 컬럼 | 의미 |
|------|--------------|------|
| `asof_strike_rate` | `type == "S"` | 통산 스트라이크 비율 |
| `asof_ball_rate` | `type == "B"` | 통산 볼 비율 |
| `asof_whiff_rate` | `description ∈ WHIFF_DESCRIPTIONS` | 통산 헛스윙 비율 |
| `asof_called_strike_rate` | `description == "called_strike"` | 통산 루킹 비율 |
| `asof_in_play_rate` | `type == "X"` | 통산 인플레이 비율 |
| `asof_mean_release_speed` | `release_speed` | 통산 평균 구속 |
| `asof_mean_release_spin_rate` | `release_spin_rate` | 통산 평균 회전수 |
| `asof_pct_{PT}` (예: `asof_pct_FF`) | `pitch_type == PT` | 통산 해당 구종 사용 비율. 실제 등판에서 던진 구종만 컬럼 생성 |

코드 위치: [build_pitch_dataset.py:320-352](build_pitch_dataset.py#L320-L352)

### 4-2. `recent_*` — 최근 N구 rolling 평균 (shift(1), 기본 window=300, `--recent-window`로 조정)

`groupby("pitcher").rolling(window=recent_window, min_periods=10).mean().shift(1)` 적용. 대상: `_strike`, `_whiff`, `_called_strike`, `release_speed`, `release_spin_rate`, 구종 원-핫.

| 피처 | 의미 |
|------|------|
| `recent_strike_rate` | 최근 N구 스트라이크 비율 |
| `recent_whiff_rate` | 최근 N구 헛스윙 비율 |
| `recent_called_strike_rate` | 최근 N구 루킹 비율 |
| `recent_mean_release_speed` | 최근 N구 평균 구속 |
| `recent_mean_release_spin_rate` | 최근 N구 평균 회전수 |
| `recent_pct_{PT}` | 최근 N구 중 해당 구종 비율 |

`asof_*`(통산)와 달리 `recent_*`는 최소 10구 미만이면 `NaN`. 코드 위치: [build_pitch_dataset.py:354-377](build_pitch_dataset.py#L354-L377)

### 4-3. `prev_*` — 같은 경기 내 직전 투구 정보 (`groupby(["pitcher","game_pk"]).shift(1)`)

| 피처 | 소스 컬럼 |
|------|----------|
| `prev_release_speed` | `release_speed` |
| `prev_release_spin_rate` | `release_spin_rate` |
| `prev_pfx_x` / `prev_pfx_z` | `pfx_x` / `pfx_z` |
| `prev_plate_x` / `prev_plate_z` | `plate_x` / `plate_z` |
| `prev_pitch_type` | `pitch_type` |
| `prev_pitch_result` | `type` |
| `velo_diff_from_prev` | `release_speed - prev_release_speed` (2차 파생: prev_* 위에 추가 계산) |

경기 첫 투구는 직전 투구가 없어 전부 `NaN`. 코드 위치: [build_pitch_dataset.py:388-399](build_pitch_dataset.py#L388-L399)

### 4-4. 경기 내 누적 카운트

| 피처 | 계산 로직 |
|------|----------|
| `pitches_in_game` | `groupby(["pitcher","game_pk"]).cumcount()` — 현재 투구 미포함, 0부터 시작 |
| `pitches_in_inning` | `groupby(["pitcher","game_pk","inning"]).cumcount()` |
| `times_faced_batter_game` | `groupby(["pitcher","batter","game_pk"]).cumcount()` — 같은 타자와 이번 경기 몇 번째 대면인지 |

코드 위치: [build_pitch_dataset.py:380-386](build_pitch_dataset.py#L380-L386)

---

## 5. 타겟 변수 (`add_target_variables`)

| 피처 | 계산 로직 |
|------|----------|
| `is_strike` | `type == "S"` |
| `is_whiff` | `description ∈ {swinging_strike, swinging_strike_blocked, missed_bunt}` |
| `is_called_strike` | `description == "called_strike"` |
| `at_bat_is_out` | `events ∈ OUT_EVENTS` (타석 마지막 투구에만 유의미) |
| `pitch_success` (주 타겟) | `is_strike==1 OR (type=="X" AND at_bat_is_out==1)` — 2차 파생: 위 `is_strike`, `at_bat_is_out`을 조합 |

코드 위치: [build_pitch_dataset.py:425-436](build_pitch_dataset.py#L425-L436)

---

## 파생 피처 의존 관계 요약

```
전처리:        on_1b/2b/3b_flag
                  │
경기상황:      runner_situation, risp  (flag 조합)
                  │
경기중요도:    pitcher_team_win_exp → game_decided
               abs_delta_win_exp / abs_delta_run_exp  (원본 delta의 절댓값)
                  │
과거이력:      is_strike/is_whiff/... (임시 _strike 등) → asof_*, recent_*  (rolling/expanding)
               prev_release_speed → velo_diff_from_prev  (2차 파생)
                  │
타겟:          is_strike, at_bat_is_out → pitch_success  (2차 파생)
```
