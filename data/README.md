# data/ 스크립트 설명

LG Aimers 9기 야구 해커톤 - MLB Statcast 데이터 수집 및 전처리 파이프라인

---

## 스크립트 목록

### `build_pitch_dataset.py` — 메인 데이터셋 생성기

MLB Statcast(2019~2024) 데이터를 수집해 투수의 **다음 투구 성공확률 예측**을 위한 피처셋을 만든다.

**처리 흐름 (6단계)**

| 단계 | 내용 |
|------|------|
| 1 | Statcast API로 원시 데이터 수집, 연도별 parquet 캐시 저장 |
| 2 | 전처리: 구종/구속/투수 결측 제거, 시간순 정렬 |
| 3 | Dataset 1 — 경기 상황 (볼카운트, 이닝, 점수차, 주자) |
| 4 | Dataset 2 — 경기 중요도 (기대 승률, 레버리지 근사) |
| 5 | Dataset 3 — 투수 이력 (누적 통계, 최근 300구 rolling, 직전 투구 정보) |
| 6 | 타겟 변수 생성 (`pitch_success`, `is_strike`, `is_whiff` 등) |

**타겟 변수**
- `pitch_success` (주 타겟): 스트라이크이거나 인플레이 아웃이면 1
- `is_strike` / `is_whiff` / `is_called_strike` / `at_bat_is_out`: 세부 분석용

**출력 파일**

| 파일 | 설명 |
|------|------|
| `data/raw/statcast_{year}.parquet` | 연도별 원시 Statcast 캐시 |
| `data/pitch_dataset.parquet` | 최종 피처 데이터셋 |

**사용법**

```bash
# 기본 실행 (2019~2024 전체)
python build_pitch_dataset.py

# 소량 테스트 (2024-06-01~07)
python build_pitch_dataset.py --test

# 특정 연도 + 옵션 조합
python build_pitch_dataset.py \
    --years 2023 2024 \
    --recent-window 500 \
    --cache-dir ./myraw \
    --output ./data/out.parquet
```

> `--test` 실행 시 캐시는 `data/raw_test/`, 출력은 `data/pitch_dataset_test.parquet`에 저장된다.

---

### `read_raw.py` — raw 데이터 확인 및 CSV 변환

`raw` / `raw_test` 폴더에 저장된 parquet 파일을 읽어 요약 정보를 출력하고, 필요 시 CSV로 내보낸다.

**사용법**

```bash
python read_raw.py                      # raw → raw_test 순으로 자동 탐색
python read_raw.py --dir raw_test       # 폴더 직접 지정
python read_raw.py --year 2024          # 특정 연도 파일만
python read_raw.py --info               # 전체 컬럼 + 결측률 상세 출력
python read_raw.py --csv                # 상위 100행을 CSV로 저장
python read_raw.py --csv --rows 0       # 전체를 CSV로 저장
python read_raw.py --csv --rows 500     # 행 수 지정
```

**출력 파일** (`--csv` 사용 시)

| 옵션 | 파일명 |
|------|--------|
| `--rows N` (N > 0) | `{파일명}_preview.csv` |
| `--rows 0` (전체) | `{파일명}_full.csv` |

---

### `validate_cache.py` — pybaseball 캐시 유효성 검사

pybaseball 캐시가 정상 동작하는지 확인한다. 2020시즌 타격/투구 통계를 각각 조회해 두 결과가 동일하게 반환되면(캐시 오염 의심) 비정상 종료한다.

```bash
python validate_cache.py
# exit 0 → 캐시 정상
# exit 1 → 캐시 오염 (batting과 pitching 결과가 동일)
```

---

### `statcast_timing.py` — Statcast 쿼리 응답속도 벤치마크

Statcast API 쿼리가 지정 시간 내에 완료되는지 측정한다. CI/CD 등에서 API 응답 지연을 감지하는 용도로 사용한다.

```bash
# 기본 실행 (2018-08-01~10, 30초 기준)
python statcast_timing.py

# 기간·기준 시간 변경
python statcast_timing.py \
    --start-date 2023-05-01 \
    --end-date   2023-05-07 \
    --time-threshold 60

# exit 0 → 기준 시간 이내 / exit 1 → 초과
```

---

### `statcast_valid_dates.py` — 연도별 유효 날짜 범위 탐색

2008~2020 사이 날짜를 멀티프로세스(8스레드)로 순회하며 Statcast 데이터가 존재하는 날을 확인한다. 결과를 `statcast_dates.csv`에 누적 저장하고, 연도별 유효 날짜 범위를 `statcast_valid_dates.json`으로 출력한다.

```bash
python statcast_valid_dates.py                         # 기본 (2008~2020)
python statcast_valid_dates.py --min-year 2015 \
                               --max-year 2019         # 범위 지정
```

**출력 파일**

| 파일 | 내용 |
|------|------|
| `statcast_dates.csv` | 날짜별 레코드 수 누적 결과 |
| `statcast_valid_dates.json` | 연도별 `min_valid_date` / `max_valid_date` |

---

## 디렉토리 구조

```
data/
├── build_pitch_dataset.py     # 메인 파이프라인
├── read_raw.py                # 데이터 확인 / CSV 변환
├── validate_cache.py          # 캐시 유효성 검사
├── statcast_timing.py         # API 응답속도 측정
├── statcast_valid_dates.py    # 유효 날짜 탐색
│
├── raw/                       # 연도별 원시 캐시 (gitignore)
├── raw_test/                  # 테스트 모드 캐시 (gitignore)
├── pitch_dataset.parquet      # 최종 출력 (gitignore)
└── pitch_dataset_test.parquet # 테스트 출력 (gitignore)
```
