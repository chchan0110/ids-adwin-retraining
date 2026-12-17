#!/usr/bin/env python3
"""Chronological preprocessing for sampled windows.

Applies the same feature engineering as the ensemble study (ids-ensemble-xai):
- 시간 파생 변수 생성 (duration, hour, day_of_week, month, year)
- 민감/누수 가능 컬럼 제거
- 범주형 컬럼은 문자열로 변환 (One-Hot은 후속 ColumnTransformer에서 수행)

Outputs
-------
- features/window_XX.parquet               : 엔지니어드 (OHE 이전) 데이터
- preprocessor/column_transformer.joblib   : StandardScaler + OneHotEncoder
- preprocessor/preprocess_metadata.json    : 특성/범주형 정보 메타데이터
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 컬럼 제거 목록 (기존 실험 스크립트와 동일)
DROP_COLUMNS = [
    "payload",
    "detectName",
    "attackType",
    "sourceIP",
    "destinationIP",
    "uid",
]

# 범주형으로 취급할 컬럼
FORCE_CATEGORICAL = ["protocol", "directionType", "jumboPayloadFlag", "orgIDX"]


@dataclass
class PreprocessMetadata:
    window_paths: Dict[int, str]
    feature_columns: List[str]
    target_column: str
    numeric_features: List[str]
    categorical_features: List[str]
    train_windows: List[int]
    transformer_path: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Chronological preprocessing for sampled windows (legacy style)")
    parser.add_argument(
        "--window-dir",
        type=Path,
        default=base_dir / "windows",
        help="Directory containing window_XX.parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "features",
        help="Directory to save engineered feature parquet files",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=base_dir / "preprocessor",
        help="Directory to store the fitted preprocessor and metadata",
    )
    parser.add_argument(
        "--train-windows",
        type=str,
        default="1,2,3",
        help="Comma-separated list of window indices to use for fitting preprocessors",
    )
    return parser.parse_args()


def parse_window_list(value: str) -> List[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def load_window(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Window file not found: {path}")
    return pd.read_parquet(path)


def fast_parse_timestamp(value) -> pd.Timestamp | pd.NaT:
    if pd.isna(value):
        return pd.NaT
    text = str(value)
    if len(text) != 14:
        return pd.NaT
    try:
        return pd.Timestamp(
            year=int(text[0:4]),
            month=int(text[4:6]),
            day=int(text[6:8]),
            hour=int(text[8:10]),
            minute=int(text[10:12]),
            second=int(text[12:14]),
        )
    except Exception:
        return pd.NaT


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    detect_start_dt = df["detectStart"].apply(fast_parse_timestamp)
    detect_end_dt = df["detectEnd"].apply(fast_parse_timestamp)

    df["duration_seconds"] = (detect_end_dt - detect_start_dt).dt.total_seconds().fillna(0)
    df["hour"] = detect_start_dt.dt.hour.fillna(-1).astype(int)
    df["day_of_week"] = detect_start_dt.dt.dayofweek.fillna(-1).astype(int)
    df["month"] = detect_start_dt.dt.month.fillna(-1).astype(int)
    df["year"] = detect_start_dt.dt.year.fillna(-1).astype(int)

    df = df.drop(columns=["detectStart", "detectEnd"], errors="ignore")

    existing_drop = [col for col in DROP_COLUMNS if col in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop, errors="ignore")

    if "analyResult" not in df.columns:
        raise KeyError("'analyResult' column is required to derive target")
    df["target"] = (df["analyResult"] == 1).astype(int)
    df = df.drop(columns=["analyResult"], errors="ignore")

    for col in df.columns:
        if col == "target":
            continue
        if col in FORCE_CATEGORICAL or pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].astype(str).fillna("missing")
        elif pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(0)
        else:
            df[col] = df[col].astype(str).fillna("missing")

    return df


def split_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    features = [c for c in df.columns if c != "target"]
    numeric_features: List[str] = []
    categorical_features: List[str] = []

    for col in features:
        if col in FORCE_CATEGORICAL:
            categorical_features.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric_features.append(col)
        else:
            categorical_features.append(col)
    return numeric_features, categorical_features


def main() -> None:
    args = parse_args()
    window_dir: Path = args.window_dir
    output_dir: Path = args.output_dir
    model_dir: Path = args.model_dir
    train_windows: List[int] = parse_window_list(args.train_windows)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    window_paths = sorted(window_dir.glob("window_*.parquet"))
    if not window_paths:
        raise FileNotFoundError(f"No window_XX.parquet files found in {window_dir}")

    engineered_paths: Dict[int, str] = {}
    train_frames: List[pd.DataFrame] = []

    print(f"Engineering features for {len(window_paths)} windows ...")
    for path in window_paths:
        window_id = int(path.stem.split("_")[-1])
        df_raw = load_window(path)
        df_engineered = engineer_features(df_raw)

        save_path = output_dir / path.name
        df_engineered.to_parquet(save_path, compression="snappy", index=False)
        engineered_paths[window_id] = str(save_path)

        if window_id in train_windows:
            train_frames.append(df_engineered)

        print(f"  window_{window_id:02d}: {len(df_engineered):,} rows saved -> {save_path.name}")

    if not train_frames:
        raise RuntimeError("No training windows were loaded for fitting preprocessors")

    df_train = pd.concat(train_frames, ignore_index=True)
    numeric_features, categorical_features = split_feature_columns(df_train)

    print(f"Fitting ColumnTransformer on windows {train_windows} ...")
    print(f"   Numeric features    : {len(numeric_features)}")
    print(f"   Categorical features: {len(categorical_features)}")

    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("cat", ohe, categorical_features))

    if not transformers:
        raise RuntimeError("No features available to fit preprocessors")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    X_train = df_train.drop(columns=["target"])
    y_train = df_train["target"].values
    preprocessor.fit(X_train)

    transformer_path = model_dir / "column_transformer.joblib"
    joblib.dump(preprocessor, transformer_path)
    print(f" Preprocessor saved: {transformer_path}")

    train_features_path = model_dir / "train_features.parquet"
    df_train.to_parquet(train_features_path, compression="snappy", index=False)
    print(f" Aggregated training features saved: {train_features_path}")

    metadata = PreprocessMetadata(
        window_paths=engineered_paths,
        feature_columns=[c for c in df_train.columns if c != "target"],
        target_column="target",
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        train_windows=train_windows,
        transformer_path=str(transformer_path),
    )
    metadata_path = model_dir / "preprocess_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata.to_dict(), f, indent=2, ensure_ascii=False)
    print(f" Metadata saved: {metadata_path}")


if __name__ == "__main__":
    main()
