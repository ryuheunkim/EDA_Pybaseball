#!/usr/bin/env python3
"""
raw 폴더의 Statcast 데이터 파일을 읽는 스크립트.

사용법:
  python read_raw.py                  # raw 폴더 자동 탐색
  python read_raw.py --dir raw_test   # 특정 폴더 지정
  python read_raw.py --year 2024      # 특정 연도 파일만
  python read_raw.py --info           # 컬럼 상세 정보 출력
  python read_raw.py --csv            # 상위 100행을 CSV로 저장
  python read_raw.py --csv --rows 50  # 저장할 행 수 지정
"""

import argparse
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent

# raw 폴더 우선순위: raw > raw_test
def find_raw_dir(base: Path, override: str | None = None) -> Path:
    if override:
        d = base / override
        if not d.exists():
            raise FileNotFoundError(f"지정한 폴더를 찾을 수 없음: {d}")
        return d
    for name in ("raw", "raw_test"):
        d = base / name
        if d.exists():
            return d
    raise FileNotFoundError(f"{base} 아래에 raw 또는 raw_test 폴더가 없습니다.")


def load_files(raw_dir: Path, year: int | None = None) -> dict[str, pd.DataFrame]:
    pattern = f"*{year}*.parquet" if year else "*.parquet"
    files = sorted(raw_dir.glob(pattern))

    if not files:
        alt = "*.csv"
        files = sorted(raw_dir.glob("*.csv" if not year else f"*{year}*.csv"))
        if not files:
            raise FileNotFoundError(f"{raw_dir} 에서 파일을 찾을 수 없습니다.")

    dfs: dict[str, pd.DataFrame] = {}
    for f in files:
        print(f"  읽는 중: {f.name}")
        if f.suffix == ".parquet":
            dfs[f.stem] = pd.read_parquet(f)
        else:
            dfs[f.stem] = pd.read_csv(f)
        print(f"    -> {dfs[f.stem].shape[0]:,}행 × {dfs[f.stem].shape[1]}열")
    return dfs


def print_summary(name: str, df: pd.DataFrame, detailed: bool = False) -> None:
    print(f"\n{'='*60}")
    print(f"[{name}]  {df.shape[0]:,}행 × {df.shape[1]}열")
    print(f"{'='*60}")

    # 날짜 범위
    if "game_date" in df.columns:
        dates = pd.to_datetime(df["game_date"])
        print(f"  기간: {dates.min().date()} ~ {dates.max().date()}")

    # 결측치 요약
    na = df.isna().sum()
    na_cols = na[na > 0]
    print(f"  결측 컬럼: {len(na_cols)}개 / {df.shape[1]}개")

    if detailed:
        print("\n  [컬럼 목록]")
        for col, dtype in df.dtypes.items():
            na_pct = df[col].isna().mean() * 100
            print(f"    {col:<40} {str(dtype):<15} 결측 {na_pct:5.1f}%")
    else:
        print(f"\n  [컬럼 처음 20개]")
        print(" ", list(df.columns[:20]))

    print(f"\n  [샘플 데이터 (상위 3행)]")
    print(df.head(3).to_string())


def export_csv(name: str, df: pd.DataFrame, rows: int, out_dir: Path) -> None:
    all_rows = rows == 0
    subset = df if all_rows else df.head(rows)
    suffix = "full" if all_rows else "preview"
    out_path = out_dir / f"{name}_{suffix}.csv"
    subset.to_csv(out_path, index=False)
    print(f"  저장 완료: {out_path}  ({len(subset):,}행)")


def main():
    parser = argparse.ArgumentParser(description="raw 폴더 데이터 읽기")
    parser.add_argument("--dir", default=None, help="raw 폴더 이름 (기본: raw 또는 raw_test)")
    parser.add_argument("--year", type=int, default=None, help="특정 연도 파일만 로드")
    parser.add_argument("--info", action="store_true", help="컬럼 상세 정보 출력")
    parser.add_argument("--csv", action="store_true", help="상위 N행을 CSV로 저장")
    parser.add_argument("--rows", type=int, default=100, help="CSV 저장 행 수 (기본: 100, 0 = 전체)")
    args = parser.parse_args()

    raw_dir = find_raw_dir(DATA_DIR, args.dir)
    print(f"\n데이터 폴더: {raw_dir}")

    dfs = load_files(raw_dir, args.year)

    for name, df in dfs.items():
        print_summary(name, df, detailed=args.info)

    if args.csv:
        print(f"\n[CSV 저장] 파일당 상위 {args.rows}행 →  {DATA_DIR}/")
        for name, df in dfs.items():
            export_csv(name, df, args.rows, DATA_DIR)

    # 여러 연도 파일이 있을 경우 병합 결과도 출력
    if len(dfs) > 1:
        merged = pd.concat(dfs.values(), ignore_index=True)
        print(f"\n{'='*60}")
        print(f"[전체 병합]  {merged.shape[0]:,}행 × {merged.shape[1]}열")
        print(f"{'='*60}")

    return dfs


if __name__ == "__main__":
    main()
