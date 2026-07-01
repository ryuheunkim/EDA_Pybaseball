#!/usr/bin/env python3
"""
LG Aimers 9기 야구 해커톤 - 투수 다음 투구 성공확률 예측 데이터셋 생성 스크립트

MLB Statcast 데이터(2019-2024)를 수집하고 아래 4가지 피처 그룹을 구성합니다:
  Dataset 1: 경기 상황 정보 (볼카운트, 이닝, 점수차, 주자상황)
  Dataset 2: 경기 중요도 정보 (기대 승률, 상황 중요도 근사)
  Dataset 3: 과거 이력 정보 (asof 누적통계, 최근 성과, 구종 사용 패턴)
  Dataset 4: Trackman 피지컬 데이터 (구속, 회전수, 무브먼트, 릴리스 정보)

사용법:
  python scripts/build_pitch_dataset.py                         # 2019-2024 전체
  python scripts/build_pitch_dataset.py --years 2023 2024      # 특정 연도
  python scripts/build_pitch_dataset.py --test                  # 소량 테스트 (2024-06-01~07)
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

import pybaseball
from pybaseball import statcast, cache

# pybaseball 내부의 pd.to_datetime errors='ignore' FutureWarning 억제
warnings.filterwarnings(
    "ignore",
    message="errors='ignore' is deprecated",
    category=FutureWarning,
    module="pybaseball",
)

# ─── 캐시 활성화 (대용량 쿼리 재다운로드 방지) ────────────────────────────────
cache.enable()

# =============================================================================
# 설정 상수
# =============================================================================

# 정규시즌 날짜 범위
SEASON_DATES = {
    2019: ("2019-03-20", "2019-09-29"),
    2020: ("2020-07-23", "2020-09-27"),  # COVID 단축시즌
    2021: ("2021-04-01", "2021-10-03"),
    2022: ("2022-04-07", "2022-10-05"),
    2023: ("2023-03-30", "2023-10-01"),
    2024: ("2024-03-20", "2024-09-29"),
    2025: ("2025-03-18", "2025-09-28"),  # 3/18-19 도쿄 개막전 포함
}

# Statcast에서 직접 제공되는 Trackman 컬럼 (Dataset 4)
TRACKMAN_COLS = [
    "release_speed",      # 릴리스 구속 (mph)
    "effective_speed",    # 체감 구속
    "release_spin_rate",  # 회전수 (rpm)
    "spin_dir",           # 스핀 방향
    "pfx_x",             # 수평 무브먼트 (inches, gravity 제거)
    "pfx_z",             # 수직 무브먼트 (inches, gravity 제거)
    "plate_x",           # 홈플레이트 위치 좌우
    "plate_z",           # 홈플레이트 위치 상하
    "sz_top",            # 스트라이크존 상단
    "sz_bot",            # 스트라이크존 하단
    "release_pos_x",     # 릴리스 포인트 X
    "release_pos_y",     # 릴리스 포인트 Y (투수판까지 거리)
    "release_pos_z",     # 릴리스 포인트 Z (높이)
    "release_extension", # 릴리스 익스텐션 (ft)
    "vx0", "vy0", "vz0",# 릴리스 순간 속도 벡터
    "ax", "ay", "az",   # 가속도 벡터
]

# 타겟 계산에 사용할 out 이벤트 목록
OUT_EVENTS = {
    "field_out", "grounded_into_double_play", "force_out",
    "sac_bunt", "sac_fly", "sac_fly_double_play",
    "strikeout", "strikeout_double_play",
    "double_play", "triple_play",
    "fielders_choice_out", "fielders_choice",
    "other_out",
}

# 헛스윙 description 목록
WHIFF_DESCRIPTIONS = {
    "swinging_strike", "swinging_strike_blocked", "missed_bunt",
}

# 구종 코드 전체 목록 (Statcast 기준)
PITCH_TYPES = [
    "FF",  # 4심 패스트볼
    "SI",  # 싱커
    "FC",  # 커터
    "SL",  # 슬라이더
    "CH",  # 체인지업
    "CU",  # 커브
    "KC",  # 너클커브
    "FS",  # 스플리터
    "ST",  # 스위퍼
    "SV",  # 스위프 (신형)
    "EP",  # 엡퍼스
    "FO",  # 포크볼
    "KN",  # 너클볼
    "CS",  # 커브(구분류)
    "FA",  # 패스트볼 (일반)
]


# =============================================================================
# Step 1: 데이터 수집
# =============================================================================

def _month_sub_ranges(start_dt: str, end_dt: str, months: Optional[List[int]] = None):
    """시즌 날짜 범위를 월 단위 (연, 월, sub_start, sub_end) 구간으로 쪼갠다.

    months가 주어지면 해당 월만 (시즌 범위와 교집합으로) 반환한다.
    """
    start = pd.Timestamp(start_dt)
    end = pd.Timestamp(end_dt)
    ranges = []
    cursor = start.replace(day=1)
    while cursor <= end:
        month_start = max(cursor, start)
        month_end = min(cursor + pd.offsets.MonthEnd(0), end)
        if months is None or cursor.month in months:
            ranges.append((cursor.year, cursor.month, month_start.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d")))
        cursor = cursor + pd.offsets.MonthBegin(1)
    return ranges


def pull_statcast_month(year: int, month: int, sub_start: str, sub_end: str, verbose: bool = True) -> pd.DataFrame:
    """단일 시즌의 특정 월 구간 Statcast 데이터 수집."""
    print(f"  [{year}-{month:02d}] {sub_start} → {sub_end} 수집 중...", flush=True)
    df = statcast(start_dt=sub_start, end_dt=sub_end, verbose=verbose)
    if df is not None and not df.empty:
        df["game_year"] = year
    return df


def pull_raw_statcast(
    years: List[int],
    raw_cache_dir: str,
    months: Optional[List[int]] = None,
) -> pd.DataFrame:
    """여러 시즌 데이터 수집. 연도(-월)별 parquet 캐시로 중간 저장.

    months가 주어지면 해당 시즌 내 지정된 월만 수집하며, 월 단위로 캐시/재시도가
    가능해 특정 월 수집 실패 시 그 달만 다시 받으면 된다.
    """
    dfs = []
    for year in years:
        start_dt, end_dt = SEASON_DATES[year]
        for y, m, sub_start, sub_end in _month_sub_ranges(start_dt, end_dt, months):
            parquet_path = Path(raw_cache_dir) / f"statcast_{y}_{m:02d}.parquet"
            if parquet_path.exists():
                print(f"  [{y}-{m:02d}] 캐시에서 로드: {parquet_path}")
                df = pd.read_parquet(parquet_path)
            else:
                df = pull_statcast_month(y, m, sub_start, sub_end)
                if df is not None and not df.empty:
                    df.to_parquet(parquet_path, index=False)
                    print(f"  [{y}-{m:02d}] 저장 완료: {parquet_path} ({len(df):,}행)")
            if df is not None and not df.empty:
                dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"  전체 합산: {len(combined):,}행")
    return combined


# =============================================================================
# Step 2: 전처리
# =============================================================================

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """기본 정제 및 정렬."""
    df = df.copy()

    # 날짜 타입 통일
    df["game_date"] = pd.to_datetime(df["game_date"])

    # 유효한 투구만 유지 (구종/구속/투수 필수)
    df = df.dropna(subset=["pitch_type", "release_speed", "pitcher"])
    df = df[df["pitch_type"].str.strip() != ""]

    # 시간순 정렬 (rolling 계산에 필수)
    df = df.sort_values(
        ["game_date", "game_pk", "at_bat_number", "pitch_number"],
        ascending=True,
    ).reset_index(drop=True)

    # 주자 여부를 정수 플래그로 변환
    for base in ["on_1b", "on_2b", "on_3b"]:
        if base in df.columns:
            df[f"{base}_flag"] = df[base].notna().astype(np.int8)
        else:
            df[f"{base}_flag"] = np.int8(0)

    return df


# =============================================================================
# Dataset 1: 경기 상황 피처
# =============================================================================

def build_game_situation_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    볼카운트, 이닝, 점수차, 주자상황 등 투구 시점의 경기 상황 피처.
    모든 값은 투구 직전 상태(Statcast 기본 제공).
    """
    df = df.copy()

    # ── 점수차 (투수 팀 기준: 양수 = 리드) ──────────────────────────
    # fld_score = 수비팀(투수팀) 점수, bat_score = 공격팀(타자팀) 점수
    df["score_diff"] = (df["fld_score"] - df["bat_score"]).astype(np.int16)

    # ── 주자 상황 (3비트 정수: 1루=1, 2루=2, 3루=4) ────────────────
    df["runner_situation"] = (
        df["on_1b_flag"] * 1
        + df["on_2b_flag"] * 2
        + df["on_3b_flag"] * 4
    ).astype(np.int8)

    # 득점권 주자 (2루 또는 3루)
    df["risp"] = (
        (df["on_2b_flag"] == 1) | (df["on_3b_flag"] == 1)
    ).astype(np.int8)

    # ── 이닝 관련 ──────────────────────────────────────────────────
    df["is_top_inning"] = (df["inning_topbot"] == "Top").astype(np.int8)
    df["is_late_inning"] = (df["inning"] >= 7).astype(np.int8)

    # ── 볼카운트 상황 플래그 ────────────────────────────────────────
    df["pitcher_ahead"] = (df["strikes"] > df["balls"]).astype(np.int8)
    df["pitcher_behind"] = (df["balls"] > df["strikes"]).astype(np.int8)
    df["full_count"] = (
        (df["balls"] == 3) & (df["strikes"] == 2)
    ).astype(np.int8)
    df["two_strikes"] = (df["strikes"] == 2).astype(np.int8)
    df["two_outs"] = (df["outs_when_up"] == 2).astype(np.int8)

    return df


# =============================================================================
# Dataset 2: 경기 중요도 피처
# =============================================================================

def build_importance_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    기대 승률 및 상황 중요도 피처.

    Statcast가 제공하는 컬럼:
      - home_win_exp: 투구 전 홈팀 기대 승률 (0~1)
      - delta_home_win_exp: 해당 투구가 기대 승률에 미친 변화량
      - delta_run_exp: 해당 투구가 기대 득점에 미친 변화량

    레버리지 인덱스(LI)는 Statcast에서 직접 제공하지 않으므로
    상황별 기대 승률과 볼카운트·아웃·주자 조합으로 근사합니다.
    """
    df = df.copy()

    if "home_win_exp" in df.columns:
        # 투수 팀 기준 기대 승률
        # - Top(원정팀 공격) → 홈팀이 수비(투수) → home_win_exp = 투수팀 WE
        # - Bot(홈팀 공격) → 원정팀이 수비(투수) → 투수팀 WE = 1 - home_win_exp
        df["pitcher_team_win_exp"] = np.where(
            df["inning_topbot"] == "Top",
            df["home_win_exp"],
            1.0 - df["home_win_exp"],
        )
        # 기대 승률이 극단값(0.05 미만 또는 0.95 초과)이면 '이미 결정된 경기'
        df["game_decided"] = (
            (df["pitcher_team_win_exp"] > 0.95)
            | (df["pitcher_team_win_exp"] < 0.05)
        ).astype(np.int8)
    else:
        df["pitcher_team_win_exp"] = np.nan
        df["game_decided"] = np.int8(0)

    # delta_home_win_exp의 절댓값 → 해당 투구의 중요도 proxy
    if "delta_home_win_exp" in df.columns:
        df["abs_delta_win_exp"] = df["delta_home_win_exp"].abs()
    else:
        df["abs_delta_win_exp"] = np.nan

    if "delta_run_exp" in df.columns:
        df["abs_delta_run_exp"] = df["delta_run_exp"].abs()
    else:
        df["abs_delta_run_exp"] = np.nan

    return df


# =============================================================================
# Dataset 3: 과거 이력 피처
# =============================================================================

def build_pitcher_history_features(
    df: pd.DataFrame,
    recent_window: int = 300,
) -> pd.DataFrame:
    """
    투수별 누적 통계(as-of) 및 최근 N구 이동평균, 구종 사용 패턴.

    데이터 리케이지 방지: shift(1)로 항상 현재 투구 이전 정보만 사용.

    Args:
        recent_window: 최근 N구 rolling 윈도우 크기 (기본값 300 ≈ 스타터 2경기분)
    """
    df = df.copy()

    # 시간 순서 정렬 (투수별)
    df = df.sort_values(
        ["pitcher", "game_date", "game_pk", "at_bat_number", "pitch_number"]
    ).reset_index(drop=True)

    # ── (A) 임시 이진 컬럼 생성 (rolling 대상) ──────────────────────
    df["_strike"] = (df["type"] == "S").astype(np.float32)
    df["_ball"] = (df["type"] == "B").astype(np.float32)
    df["_whiff"] = df["description"].isin(WHIFF_DESCRIPTIONS).astype(np.float32)
    df["_called_strike"] = (df["description"] == "called_strike").astype(np.float32)
    df["_in_play"] = (df["type"] == "X").astype(np.float32)

    # 구종 이진 컬럼
    active_pitch_types = [pt for pt in PITCH_TYPES if pt in df["pitch_type"].values]
    for pt in active_pitch_types:
        df[f"_pt_{pt}"] = (df["pitch_type"] == pt).astype(np.float32)

    # rolling 계산 대상 컬럼 목록
    perf_cols = ["_strike", "_ball", "_whiff", "_called_strike", "_in_play",
                 "release_speed", "release_spin_rate"]
    pt_cols = [f"_pt_{pt}" for pt in active_pitch_types]
    all_roll_cols = [c for c in perf_cols + pt_cols if c in df.columns]

    # ── (B) Expanding cumulative mean (asof_*) ─────────────────────
    print("    asof 누적 평균 계산 중...", flush=True)
    for col in all_roll_cols:
        if col.startswith("_pt_"):
            out_name = f"asof_pct_{col[4:]}"
        elif col.startswith("_"):
            out_name = f"asof_{col[1:]}_rate"
        else:
            out_name = f"asof_mean_{col}"

        df[out_name] = (
            df.groupby("pitcher")[col]
            .transform(lambda x: x.expanding().mean().shift(1))
            .astype(np.float32)
        )

    # ── (C) Rolling recent mean (recent_*) ─────────────────────────
    print(f"    최근 {recent_window}구 rolling 평균 계산 중...", flush=True)
    recent_targets = [
        "_strike", "_whiff", "_called_strike",
        "release_speed", "release_spin_rate",
    ] + pt_cols

    for col in recent_targets:
        if col not in df.columns:
            continue
        if col.startswith("_pt_"):
            out_name = f"recent_pct_{col[4:]}"
        elif col.startswith("_"):
            out_name = f"recent_{col[1:]}_rate"
        else:
            out_name = f"recent_mean_{col}"

        df[out_name] = (
            df.groupby("pitcher")[col]
            .transform(
                lambda x: x.rolling(window=recent_window, min_periods=10).mean().shift(1)
            )
            .astype(np.float32)
        )

    # ── (D) 경기 내 누적 투구 수 (피로도 근사) ─────────────────────
    df["pitches_in_game"] = df.groupby(["pitcher", "game_pk"]).cumcount()
    df["pitches_in_inning"] = df.groupby(["pitcher", "game_pk", "inning"]).cumcount()

    # ── (E) 이번 경기에서 해당 타자와의 대면 횟수 ──────────────────
    df["times_faced_batter_game"] = df.groupby(
        ["pitcher", "batter", "game_pk"]
    ).cumcount()

    # ── (F) 직전 투구 정보 (같은 경기 내) ──────────────────────────
    for col in ["release_speed", "pfx_x", "pfx_z", "plate_x", "plate_z",
                "release_spin_rate"]:
        if col in df.columns:
            df[f"prev_{col}"] = df.groupby(["pitcher", "game_pk"])[col].shift(1)

    df["prev_pitch_type"] = df.groupby(["pitcher", "game_pk"])["pitch_type"].shift(1)
    df["prev_pitch_result"] = df.groupby(["pitcher", "game_pk"])["type"].shift(1)

    # 직전 투구와 구속 차이
    if "release_speed" in df.columns:
        df["velo_diff_from_prev"] = df["release_speed"] - df["prev_release_speed"]

    # ── 임시 컬럼 제거 ───────────────────────────────────────────────
    tmp_cols = [c for c in df.columns if c.startswith("_")]
    df = df.drop(columns=tmp_cols)

    return df


# =============================================================================
# 타겟 변수 정의
# =============================================================================

def add_target_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    투구 성공 여부 타겟 변수.

    pitch_success (주 타겟):
        투수 관점에서 '유리한' 결과:
        스트라이크(called/swinging/foul) 또는 아웃 처리된 인플레이 타구

    추가 타겟 (세부 분석용):
        is_strike, is_whiff, is_called_strike, at_bat_is_out
    """
    df = df.copy()

    df["is_strike"] = (df["type"] == "S").astype(np.int8)
    df["is_whiff"] = df["description"].isin(WHIFF_DESCRIPTIONS).astype(np.int8)
    df["is_called_strike"] = (df["description"] == "called_strike").astype(np.int8)

    # 타석 결과가 아웃인지 (pitch가 아닌 PA 수준)
    df["at_bat_is_out"] = df["events"].isin(OUT_EVENTS).astype(np.int8)

    # 주 타겟: 스트라이크 또는 인플레이 아웃
    df["pitch_success"] = (
        (df["is_strike"] == 1)
        | ((df["type"] == "X") & (df["at_bat_is_out"] == 1))
    ).astype(np.int8)

    return df


# =============================================================================
# 최종 컬럼 선택
# =============================================================================

def select_final_columns(df: pd.DataFrame) -> pd.DataFrame:
    """최종 출력 컬럼을 그룹별로 정리해 반환."""

    # 식별자 / 컨텍스트
    id_cols = [
        "game_date", "game_year", "game_pk",
        "pitcher", "batter", "player_name",
        "p_throws", "stand",
        "home_team", "away_team",
        "at_bat_number", "pitch_number",
        "pitch_type", "pitch_name",
        "description", "events", "type",
    ]

    # Dataset 1: 경기 상황
    ds1_cols = [
        "balls", "strikes", "outs_when_up", "inning",
        "is_top_inning", "is_late_inning",
        "on_1b_flag", "on_2b_flag", "on_3b_flag",
        "runner_situation", "risp",
        "bat_score", "fld_score", "score_diff",
        "pitcher_ahead", "pitcher_behind", "full_count",
        "two_strikes", "two_outs",
    ]

    # Dataset 2: 경기 중요도
    ds2_cols = [
        c for c in [
            "home_win_exp", "pitcher_team_win_exp",
            "delta_home_win_exp", "abs_delta_win_exp",
            "delta_run_exp", "abs_delta_run_exp",
            "game_decided",
        ]
        if c in df.columns
    ]

    # Dataset 3: 과거 이력 (asof_*, recent_*, prev_*, 경기내 누적)
    ds3_cols = sorted([
        c for c in df.columns
        if c.startswith("asof_")
        or c.startswith("recent_")
        or c.startswith("prev_")
        or c in [
            "pitches_in_game", "pitches_in_inning",
            "times_faced_batter_game", "velo_diff_from_prev",
        ]
    ])

    # Dataset 4: Trackman
    ds4_cols = [c for c in TRACKMAN_COLS if c in df.columns]

    # 타겟 변수
    target_cols = [
        "is_strike", "is_whiff", "is_called_strike",
        "at_bat_is_out", "pitch_success",
    ]

    ordered = id_cols + ds1_cols + ds2_cols + ds3_cols + ds4_cols + target_cols
    final_cols = [c for c in ordered if c in df.columns]

    # 중복 제거 (순서 유지)
    seen = set()
    final_cols = [c for c in final_cols if not (c in seen or seen.add(c))]

    return df[final_cols]


# =============================================================================
# 메인 파이프라인
# =============================================================================

def build_dataset(
    years: List[int],
    raw_cache_dir: str = "./data/raw",
    output_path: str = "./data/pitch_dataset.parquet",
    recent_window: int = 300,
    months: Optional[List[int]] = None,
) -> pd.DataFrame:
    """전체 데이터셋 생성 파이프라인."""
    os.makedirs(raw_cache_dir, exist_ok=True)
    output_path_obj = Path(output_path)
    os.makedirs(output_path_obj.parent, exist_ok=True)

    print("=" * 60)
    print("LG Aimers 9 - Pitch Success Dataset Builder")
    print(f"대상 시즌: {years}")
    if months:
        print(f"대상 월: {months}")
    print(f"Recent window: {recent_window}구")
    print("=" * 60)

    # 1) 원시 데이터 수집
    print("\n[1/6] Statcast 데이터 수집...")
    raw = pull_raw_statcast(years, raw_cache_dir=raw_cache_dir, months=months)

    # 2) 전처리
    print("\n[2/6] 전처리 (정렬, 필터링, 기본 변환)...")
    df = preprocess(raw)
    print(f"  유효 투구 수: {len(df):,}")

    # 3) Dataset 1: 경기 상황 피처
    print("\n[3/6] Dataset 1: 경기 상황 피처 추가...")
    df = build_game_situation_features(df)

    # 4) Dataset 2: 경기 중요도 피처
    print("\n[4/6] Dataset 2: 경기 중요도 피처 추가...")
    df = build_importance_features(df)

    # 5) Dataset 3: 과거 이력 피처
    print("\n[5/6] Dataset 3: 과거 이력 피처 계산 (시간 소요)...")
    df = build_pitcher_history_features(df, recent_window=recent_window)

    # Dataset 4 (Trackman): Statcast에 이미 포함되어 있음

    # 6) 타겟 변수
    print("\n[6/6] 타겟 변수 추가...")
    df = add_target_variables(df)

    # 최종 컬럼 선택 및 정렬
    print("\n최종 컬럼 정리...")
    df = select_final_columns(df)

    print(f"\n최종 데이터셋 shape: {df.shape}")
    print(f"  행: {len(df):,} pitches")
    print(f"  열: {len(df.columns)} features")
    _print_column_summary(df)

    print(f"\n저장 중: {output_path}")
    df.to_parquet(output_path, index=False)
    size_mb = output_path_obj.stat().st_size / 1e6
    print(f"완료! 파일 크기: {size_mb:.1f} MB")

    return df


def _print_column_summary(df: pd.DataFrame) -> None:
    """컬럼 그룹별 개수 요약 출력."""
    groups = {
        "ID/Context": lambda c: c in [
            "game_date", "game_year", "game_pk", "pitcher", "batter",
            "player_name", "p_throws", "stand", "home_team", "away_team",
            "at_bat_number", "pitch_number", "pitch_type", "pitch_name",
            "description", "events", "type",
        ],
        "DS1 Game Situation": lambda c: c in [
            "balls", "strikes", "outs_when_up", "inning",
            "is_top_inning", "is_late_inning", "on_1b_flag", "on_2b_flag",
            "on_3b_flag", "runner_situation", "risp", "bat_score",
            "fld_score", "score_diff", "pitcher_ahead", "pitcher_behind",
            "full_count", "two_strikes", "two_outs",
        ],
        "DS2 Importance": lambda c: c in [
            "home_win_exp", "pitcher_team_win_exp", "delta_home_win_exp",
            "abs_delta_win_exp", "delta_run_exp", "abs_delta_run_exp",
            "game_decided",
        ],
        "DS3 History (asof)": lambda c: c.startswith("asof_"),
        "DS3 History (recent)": lambda c: c.startswith("recent_"),
        "DS3 History (prev/in-game)": lambda c: (
            c.startswith("prev_")
            or c in ["pitches_in_game", "pitches_in_inning",
                     "times_faced_batter_game", "velo_diff_from_prev"]
        ),
        "DS4 Trackman": lambda c: c in TRACKMAN_COLS,
        "Targets": lambda c: c in [
            "is_strike", "is_whiff", "is_called_strike",
            "at_bat_is_out", "pitch_success",
        ],
    }
    print("\n  [컬럼 그룹 요약]")
    for group_name, check in groups.items():
        cols = [c for c in df.columns if check(c)]
        print(f"    {group_name}: {len(cols)}개")


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LG Aimers 9 - 투수 다음 투구 성공확률 예측 데이터셋 생성",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(range(2019, 2025)),
        metavar="YEAR",
        help="수집할 시즌 연도 (기본값: 2019~2024)",
    )
    parser.add_argument(
        "--months",
        nargs="+",
        type=int,
        choices=range(1, 13),
        default=None,
        metavar="MONTH",
        help="수집할 월 (1~12, 기본값: 전체 월). 월 단위로 캐시/재시도되어 대용량 쿼리 실패 시 유용",
    )
    parser.add_argument(
        "--cache-dir",
        default="./data/raw",
        help="연도별 원시 parquet 캐시 저장 경로 (기본값: ./data/raw)",
    )
    parser.add_argument(
        "--output",
        default="./data/pitch_dataset.parquet",
        help="출력 parquet 파일 경로 (기본값: ./data/pitch_dataset.parquet)",
    )
    parser.add_argument(
        "--recent-window",
        type=int,
        default=300,
        help="최근 N구 rolling 통계 윈도우 (기본값: 300)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="테스트 모드: 2024년 6월 1~7일 소량 데이터만 수집",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.test:
        print("=== 테스트 모드 ===")
        SEASON_DATES[2024] = ("2024-06-01", "2024-06-07")
        years = [2024]
        output = args.output.replace(".parquet", "_test.parquet")
        cache_dir = args.cache_dir + "_test"
    else:
        years = args.years
        output = args.output
        cache_dir = args.cache_dir

        default_years = list(range(2019, 2025))
        if years != default_years:
            sorted_years = sorted(years)
            if sorted_years == list(range(sorted_years[0], sorted_years[-1] + 1)) and len(sorted_years) > 1:
                year_suffix = f"{sorted_years[0]}_{sorted_years[-1]}"
            else:
                year_suffix = "_".join(str(y) for y in sorted_years)
            output = output.replace(".parquet", f"_{year_suffix}.parquet")

        if args.months:
            sorted_months = sorted(args.months)
            month_suffix = "-".join(f"{m:02d}" for m in sorted_months)
            output = output.replace(".parquet", f"_m{month_suffix}.parquet")

    dataset = build_dataset(
        years=years,
        raw_cache_dir=cache_dir,
        output_path=output,
        recent_window=args.recent_window,
        months=args.months,
    )

    print("\n=== 데이터셋 미리보기 ===")
    print(dataset[["game_date", "player_name", "pitch_type",
                    "balls", "strikes", "score_diff",
                    "release_speed", "release_spin_rate",
                    "asof_strike_rate", "pitch_success"]].head(10).to_string())
    print(f"\n타겟 분포 (pitch_success):")
    print(dataset["pitch_success"].value_counts())
    print(f"  성공률: {dataset['pitch_success'].mean():.3f}")
