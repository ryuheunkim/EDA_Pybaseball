#!/usr/bin/env python3
"""
'Add features' 폴더의 pitch_dataset parquet들을 연도별로 합치고,
Dataset 1~4 그룹별로 쪼개서 연도당 4개의 CSV로 내보내는 스크립트.

입력 파일명 패턴 (build_pitch_dataset.py가 생성):
  pitch_dataset_{year}.parquet                  # 연 전체
  pitch_dataset_{year}_m{month}-{month}-...parquet  # 월 단위로 나뉜 조각

같은 연도의 조각들은 하나로 합친 뒤 game_date/game_pk/at_bat_number/pitch_number
순으로 정렬하고, 아래 4개 그룹 + 공통 ID/타겟 컬럼으로 나눠 저장합니다:
  dataset1_game_situation, dataset2_importance,
  dataset3_history, dataset4_trackman

사용법:
  python data/export_yearly_feature_groups.py
  python data/export_yearly_feature_groups.py --input-dir "data/Add features" --output-dir "data/Add features/by_year"
"""

import argparse
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent
DEFAULT_INPUT_DIR = DATA_DIR / "Add features"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "by_year"

FILENAME_RE = re.compile(r"^pitch_dataset_(\d{4})(?:_m[\d-]+)?$")

# 모든 CSV에 공통으로 포함할 식별자 / 타겟 컬럼
ID_COLS = [
    "game_date", "game_year", "game_pk",
    "pitcher", "batter", "player_name",
    "p_throws", "stand",
    "home_team", "away_team",
    "at_bat_number", "pitch_number",
    "pitch_type", "pitch_name",
    "description", "events", "type",
]

TARGET_COLS = [
    "is_strike", "is_whiff", "is_called_strike",
    "at_bat_is_out", "pitch_success",
]

# Dataset 그룹별 컬럼 (build_pitch_dataset.py의 select_final_columns와 동일 기준)
GROUP_COLS = {
    "dataset1_game_situation": [
        "balls", "strikes", "outs_when_up", "inning",
        "is_top_inning", "is_late_inning",
        "on_1b_flag", "on_2b_flag", "on_3b_flag",
        "runner_situation", "risp",
        "bat_score", "fld_score", "score_diff",
        "pitcher_ahead", "pitcher_behind", "full_count",
        "two_strikes", "two_outs",
    ],
    "dataset2_importance": [
        "home_win_exp", "pitcher_team_win_exp",
        "delta_home_win_exp", "abs_delta_win_exp",
        "delta_run_exp", "abs_delta_run_exp",
        "game_decided",
    ],
    "dataset3_history": None,  # asof_*, recent_*, prev_* 등은 접두어로 동적 매칭
    "dataset4_trackman": [
        "release_speed", "effective_speed",
        "release_spin_rate", "spin_dir",
        "pfx_x", "pfx_z",
        "plate_x", "plate_z", "sz_top", "sz_bot",
        "release_pos_x", "release_pos_y", "release_pos_z", "release_extension",
        "vx0", "vy0", "vz0", "ax", "ay", "az",
    ],
}

DS3_PREFIXES = ("asof_", "recent_", "prev_")
DS3_EXTRA_COLS = [
    "pitches_in_game", "pitches_in_inning",
    "times_faced_batter_game", "velo_diff_from_prev",
]


def parse_year(path: Path) -> int:
    m = FILENAME_RE.match(path.stem)
    if not m:
        raise ValueError(f"연도를 파싱할 수 없는 파일명: {path.name}")
    return int(m.group(1))


def group_files_by_year(input_dir: Path) -> dict[int, list[Path]]:
    files = sorted(input_dir.glob("pitch_dataset_*.parquet"))
    if not files:
        raise FileNotFoundError(f"{input_dir} 에서 pitch_dataset_*.parquet 파일을 찾을 수 없습니다.")

    by_year: dict[int, list[Path]] = {}
    for f in files:
        by_year.setdefault(parse_year(f), []).append(f)
    return dict(sorted(by_year.items()))


def load_and_merge_year(year: int, files: list[Path]) -> pd.DataFrame:
    parts = []
    for f in files:
        print(f"  읽는 중: {f.name}")
        parts.append(pd.read_parquet(f))

    df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    del parts
    sort_cols = [c for c in ["game_date", "game_pk", "at_bat_number", "pitch_number"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)
    print(f"  [{year}] {len(files)}개 조각 병합 -> {len(df):,}행")
    return df


def split_into_groups(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    common_cols = [c for c in ID_COLS + TARGET_COLS if c in df.columns]

    groups: dict[str, pd.DataFrame] = {}
    for group_name, cols in GROUP_COLS.items():
        if group_name == "dataset3_history":
            group_cols = sorted([
                c for c in df.columns
                if c.startswith(DS3_PREFIXES) or c in DS3_EXTRA_COLS
            ])
        else:
            group_cols = [c for c in cols if c in df.columns]

        final_cols = common_cols + [c for c in group_cols if c not in common_cols]
        groups[group_name] = df[final_cols]

    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description="연도별 파생 데이터셋을 Dataset 1~4 그룹 CSV로 내보내기")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="pitch_dataset parquet들이 있는 폴더")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="연도별 CSV를 저장할 폴더")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"입력 폴더: {input_dir}")
    files_by_year = group_files_by_year(input_dir)
    print(f"\n출력 폴더: {output_dir}")

    for year, files in files_by_year.items():
        df = load_and_merge_year(year, files)
        groups = split_into_groups(df)
        del df
        for group_name, group_df in groups.items():
            out_path = output_dir / f"{year}_{group_name}.csv"
            group_df.to_csv(out_path, index=False)
            print(f"  [{year}] {group_name}: {group_df.shape[0]:,}행 x {group_df.shape[1]}열 -> {out_path.name}")
        del groups


if __name__ == "__main__":
    main()
