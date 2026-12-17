#!/usr/bin/env python3
"""Split training_set.parquet into sequential windows by sample count.

- Maintains chronological order using detectStart column (YYYYMMDDHHMMSS).
- Writes each window to `windows/window_{idx:02d}.parquet` (snappy).
- Produces metadata CSV/JSON summarising counts and class ratios per window.

Usage:
    python 01_split_windows.py --window-size 1000000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WindowStats:
    window_id: int
    start_row: int
    end_row: int
    total_samples: int
    analyresult_1: int
    analyresult_2: int
    analyresult_other: int
    ratio_1: float
    ratio_2: float
    ratio_other: float
    start_timestamp: str | None
    end_timestamp: str | None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Split training_set.parquet by sample count")
    parser.add_argument(
        "--source",
        type=Path,
        default=base_dir / "training_set.parquet",
        help="Path to source parquet file (default: ./training_set.parquet)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=2_000_000,
        help="Minimum number of rows per window (last window may be smaller).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "windows",
        help="Directory to store window parquet files and metadata.",
    )
    return parser.parse_args()


def prepare_dataframe(source: Path) -> pd.DataFrame:
    df = pd.read_parquet(source)
    if "detectStart" not in df.columns:
        raise KeyError("'detectStart' column is required for chronological sorting")

    detect_start_dt = pd.to_datetime(
        df["detectStart"].astype(str),
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )
    df = df.assign(detectStart_dt=detect_start_dt)
    df = df.sort_values(["detectStart_dt", "detectStart"], na_position="last").reset_index(drop=True)
    return df


def compute_stats(window_id: int, start_row: int, end_row: int, df: pd.DataFrame) -> WindowStats:
    total = len(df)
    value_counts = df["analyResult"].value_counts(dropna=False)
    cnt1 = int(value_counts.get(1, 0))
    cnt2 = int(value_counts.get(2, 0))
    cnt_other = total - cnt1 - cnt2

    ratio_1 = (cnt1 / total * 100.0) if total else 0.0
    ratio_2 = (cnt2 / total * 100.0) if total else 0.0
    ratio_other = (cnt_other / total * 100.0) if total else 0.0

    if "detectStart_dt" in df.columns:
        start_ts = df["detectStart_dt"].min()
        end_ts = df["detectStart_dt"].max()
        start_ts_str = start_ts.isoformat() if pd.notna(start_ts) else None
        end_ts_str = end_ts.isoformat() if pd.notna(end_ts) else None
    else:
        start_ts_str = None
        end_ts_str = None

    return WindowStats(
        window_id=window_id,
        start_row=start_row,
        end_row=end_row,
        total_samples=total,
        analyresult_1=cnt1,
        analyresult_2=cnt2,
        analyresult_other=cnt_other,
        ratio_1=ratio_1,
        ratio_2=ratio_2,
        ratio_other=ratio_other,
        start_timestamp=start_ts_str,
        end_timestamp=end_ts_str,
    )


def write_window(df: pd.DataFrame, output_dir: Path, window_id: int) -> Path:
    output_path = output_dir / f"window_{window_id:02d}.parquet"
    df_to_save = df.drop(columns=["detectStart_dt"], errors="ignore")
    df_to_save.to_parquet(output_path, compression="snappy", index=False)
    return output_path


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    source = args.source
    window_size = args.window_size
    output_dir = args.output_dir

    if not source.exists():
        raise FileNotFoundError(f"Source parquet not found: {source}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading and sorting {source} chronologically ...")
    df = prepare_dataframe(source)
    total_rows = len(df)
    print(f"   Total rows: {total_rows:,}")

    stats: List[Dict[str, object]] = []

    for window_id, start_idx in enumerate(range(0, total_rows, window_size), start=1):
        end_idx = min(start_idx + window_size, total_rows)
        window_df = df.iloc[start_idx:end_idx].copy()
        stat_dict = compute_stats(window_id, start_idx, end_idx - 1, window_df).to_dict()
        stats.append(stat_dict)

        write_window(window_df, output_dir, window_id)
        print(
            f"  Window {window_id:02d}: rows {len(window_df):,} "
            f"({stat_dict['start_timestamp']} → {stat_dict['end_timestamp']})"
        )

    if stats:
        metadata_df = pd.DataFrame(stats)
        metadata_df.to_csv(output_dir / "window_summary.csv", index=False)
        metadata_df.to_json(output_dir / "window_summary.json", orient="records", indent=2, force_ascii=False)
        print(f"Summary saved: {output_dir / 'window_summary.csv'}")
    else:
        print("No windows created – check source data.")


if __name__ == "__main__":
    main()
