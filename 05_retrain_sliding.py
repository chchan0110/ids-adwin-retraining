#!/usr/bin/env python3
"""Sliding-window retraining strategy for window-based drift experiments.

Starts from static baseline models, evaluates sequential windows, detects drift
with ADWIN, and when drift is confirmed retrains the stacking ensemble on the most
recent k windows (default k=6).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from river.drift import ADWIN
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

BASE_MODEL_NAMES = ["catboost", "lightgbm", "xgboost"]


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Sliding-window retraining loop for drift evaluation")
    parser.add_argument("--features-dir", type=Path, default=base_dir / "features")
    parser.add_argument("--model-dir", type=Path, default=base_dir / "static_model")
    parser.add_argument("--preprocess-metadata", type=Path, default=base_dir / "preprocessor/preprocess_metadata.json")
    parser.add_argument("--transformer", type=Path, default=base_dir / "preprocessor/column_transformer.joblib")
    parser.add_argument("--static-summary", type=Path, default=base_dir / "static_model/training_summary_static.json")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "results_sliding")
    parser.add_argument("--eval-windows", type=str, default="")
    parser.add_argument("--delta", type=float, default=0.05, help="ADWIN delta")
    parser.add_argument("--grace-windows", type=int, default=2, help="Min windows between drift alarms")
    parser.add_argument("--allow-cpu-fallback", action="store_true", help="Allow CPU fallback if GPU training fails")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--secondary-drop-threshold", type=float, default=0.1, help="Meta F1 drop threshold for retraining")
    parser.add_argument("--sliding-size", type=int, default=6, help="Number of recent windows to use when retraining")
    parser.add_argument("--max-eval-window", type=int, default=None)
    return parser.parse_args()


def parse_window_list(value: str) -> List[int]:
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def load_metadata(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_window_frame(features_dir: Path, window_id: int) -> pd.DataFrame:
    path = features_dir / f"window_{window_id:02d}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Engineered window not found: {path}")
    return pd.read_parquet(path)


def ensure_package(name: str) -> None:
    try:
        __import__(name)
    except ImportError as exc:
        raise ImportError(
            f"Required package '{name}' is not installed. Install it via 'pip install {name}'."
        ) from exc


def make_catboost(random_seed: int, force_cpu: bool = False):
    ensure_package("catboost")
    from catboost import CatBoostClassifier

    params = dict(
        iterations=400,
        depth=6,
        learning_rate=0.1,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=random_seed,
        verbose=False,
        allow_writing_files=False,
    )
    if force_cpu:
        params.update(task_type="CPU")
    else:
        params.update(task_type="GPU", devices="0")
    return CatBoostClassifier(**params)


def make_lightgbm(random_seed: int, force_cpu: bool = False):
    ensure_package("lightgbm")
    import lightgbm as lgb

    params = dict(
        n_estimators=400,
        learning_rate=0.1,
        max_depth=6,
        num_leaves=31,
        objective="binary",
        random_state=random_seed,
        n_jobs=-1,
        verbose=-1,
    )
    if force_cpu:
        params.update(device_type="cpu")
    else:
        params.update(device_type="gpu", gpu_platform_id=0, gpu_device_id=0)
    return lgb.LGBMClassifier(**params)


def make_xgboost(random_seed: int, force_cpu: bool = False):
    ensure_package("xgboost")
    from xgboost import XGBClassifier

    params = dict(
        n_estimators=400,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_seed,
        n_jobs=-1,
    )
    if force_cpu:
        params.update(tree_method="hist", device="cpu")
    else:
        params.update(tree_method="hist", device="cuda")
    return XGBClassifier(**params)


MODEL_FACTORY = {
    "catboost": make_catboost,
    "lightgbm": make_lightgbm,
    "xgboost": make_xgboost,
}


def fit_model_gpu_preferred(
    name: str,
    seed: int,
    X: np.ndarray,
    y: np.ndarray,
    context: str,
    allow_cpu_fallback: bool,
):
    try:
        model = MODEL_FACTORY[name](seed, force_cpu=False)
        model.fit(X, y)
        return model, False
    except Exception as exc:
        if not allow_cpu_fallback:
            raise
        print(f"[WARN] {context}: GPU training failed for {name}. Retrying on CPU. Error: {exc}")
        model = MODEL_FACTORY[name](seed, force_cpu=True)
        model.fit(X, y)
        return model, True


def train_with_oof(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int,
    random_seed: int,
    allow_cpu_fallback: bool,
) -> Tuple[object, np.ndarray]:
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    oof = np.zeros(len(y), dtype=np.float32)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        context = f"{model_name} fold {fold_idx}"
        model_fold, _ = fit_model_gpu_preferred(
            model_name,
            seed=random_seed + fold_idx,
            X=X[train_idx],
            y=y[train_idx],
            context=context,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        prob = model_fold.predict_proba(X[val_idx])[:, 1]
        oof[val_idx] = prob.astype(np.float32)

    final_model, used_cpu = fit_model_gpu_preferred(
        model_name,
        seed=random_seed,
        X=X,
        y=y,
        context=f"{model_name} full fit",
        allow_cpu_fallback=allow_cpu_fallback,
    )
    if used_cpu:
        print(f"[INFO] {model_name} full fit used CPU fallback.")
    return final_model, oof


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    try:
        auc_roc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc_roc = float("nan")
    return {
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc_roc": auc_roc,
    }


def load_static_models(summary: Dict[str, object]) -> Dict[str, object]:
    models = {}
    for name in BASE_MODEL_NAMES:
        path = Path(summary["model_paths"][name])
        if name == "catboost":
            ensure_package("catboost")
            from catboost import CatBoostClassifier

            model = CatBoostClassifier()
            model.load_model(str(path))
        else:
            model = joblib.load(path)
        models[name] = model
    meta_model = joblib.load(Path(summary["meta_model_path"]))
    models["meta"] = meta_model
    return models


def train_models_on_windows(
    windows: List[int],
    features_dir: Path,
    transformer,
    metadata: Dict[str, object],
    random_seed: int,
    cv_folds: int,
    allow_cpu_fallback: bool,
) -> Tuple[Dict[str, object], LogisticRegression, Dict[str, Dict[str, float]], float, int]:
    start_time = time.time()
    frames = [load_window_frame(features_dir, w) for w in windows]
    df_train = pd.concat(frames, ignore_index=True)

    X_df = df_train[metadata["feature_columns"]]
    y = df_train[metadata["target_column"]].to_numpy(dtype=np.int32)

    X_transformed = transformer.transform(X_df)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    X_transformed = np.asarray(X_transformed, dtype=np.float32)

    trained_models: Dict[str, object] = {}
    oof_matrix = np.zeros((len(df_train), len(BASE_MODEL_NAMES)), dtype=np.float32)
    oof_metrics: Dict[str, Dict[str, float]] = {}

    for idx, name in enumerate(BASE_MODEL_NAMES):
        model, oof = train_with_oof(
            name,
            X_transformed,
            y,
            cv_folds=cv_folds,
            random_seed=random_seed,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        trained_models[name] = model
        oof_matrix[:, idx] = oof
        oof_metrics[name] = compute_metrics(y, oof)

    meta_model = LogisticRegression(
        penalty="l2",
        C=1.0,
        max_iter=500,
        solver="lbfgs",
        random_state=random_seed,
    )
    meta_model.fit(oof_matrix, y)

    elapsed = time.time() - start_time
    samples = int(len(df_train))
    del frames, df_train, X_df, X_transformed, oof_matrix
    import gc

    gc.collect()
    try:
        import torch  # pragma: no cover

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return trained_models, meta_model, oof_metrics, elapsed, samples


def select_sliding_windows(
    base_windows: List[int],
    processed_eval_windows: List[int],
    current_window: int,
    sliding_size: int,
) -> List[int]:
    combined = sorted(set(base_windows + processed_eval_windows + [current_window]))
    eligible = [w for w in combined if w <= current_window]
    if len(eligible) <= sliding_size:
        return eligible
    return eligible[-sliding_size:]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.preprocess_metadata)
    transformer = joblib.load(args.transformer)

    summary = load_metadata(args.static_summary)
    base_models = load_static_models(summary)
    base_train_windows = sorted(summary["train_windows"])
    current_train_windows = base_train_windows.copy()

    eval_windows = parse_window_list(args.eval_windows)
    if not eval_windows:
        eval_windows = sorted(summary["eval_windows"])
    if args.max_eval_window is not None:
        eval_windows = [w for w in eval_windows if w <= args.max_eval_window]

    print(f"Initial train windows: {current_train_windows}")
    print(f"Eval windows        : {eval_windows}")

    adwin = ADWIN(delta=args.delta)
    windows_since_last_alarm = 0
    processed_eval_windows: List[int] = []

    records: List[Dict[str, object]] = []
    drift_events: List[Dict[str, object]] = []

    for window_id in eval_windows:
        df_window = load_window_frame(args.features_dir, window_id)
        X_df = df_window[metadata["feature_columns"]]
        y_true = df_window[metadata["target_column"]].to_numpy(dtype=np.int32)

        X_transformed = transformer.transform(X_df)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()
        X_transformed = np.asarray(X_transformed, dtype=np.float32)

        base_probs = np.column_stack(
            [base_models[name].predict_proba(X_transformed)[:, 1].astype(np.float32) for name in BASE_MODEL_NAMES]
        )
        meta_prob = base_models["meta"].predict_proba(base_probs)[:, 1].astype(np.float32)

        metrics = compute_metrics(y_true, meta_prob)
        record = {
            "window": window_id,
            "samples": int(len(y_true)),
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "accuracy": metrics["accuracy"],
            "auc_roc": metrics["auc_roc"],
            "trained_windows": ";".join(str(w) for w in current_train_windows),
            "retrained": False,
            "retrain_seconds": None,
            "retrain_samples": None,
        }
        records.append(record)

        errors = (meta_prob >= 0.5).astype(int) != y_true
        change_flag = False
        for err in errors.astype(float):
            adwin.update(err)
            change_flag = change_flag or adwin.drift_detected

        windows_since_last_alarm += 1
        drift_reason = None

        if change_flag and windows_since_last_alarm >= args.grace_windows:
            current_meta_f1 = metrics["f1"]
            baseline_meta_f1 = summary["meta_metrics"]["f1"]
            drop_ratio = (baseline_meta_f1 - current_meta_f1) / baseline_meta_f1 if baseline_meta_f1 > 0 else float("inf")
            drift_reason = {
                "baseline_meta_f1": baseline_meta_f1,
                "current_meta_f1": current_meta_f1,
                "drop_ratio_meta": drop_ratio,
                "threshold": args.secondary_drop_threshold,
            }
            print(">> Drift detected (sliding retraining)")
            windows_since_last_alarm = 0
            selected_windows = select_sliding_windows(
                base_train_windows, processed_eval_windows, window_id, args.sliding_size
            )
            new_models, meta_model, oof_metrics, seconds, samples = train_models_on_windows(
                selected_windows,
                args.features_dir,
                transformer,
                metadata,
                random_seed=summary["random_seed"],
                cv_folds=args.cv_folds,
                allow_cpu_fallback=args.allow_cpu_fallback,
            )
            for name in BASE_MODEL_NAMES:
                base_models[name] = new_models[name]
            base_models["meta"] = meta_model
            current_train_windows = selected_windows

            record.update(
                {
                    "retrained": True,
                    "retrain_seconds": float(seconds),
                    "retrain_samples": samples,
                    "trained_windows": ";".join(str(w) for w in current_train_windows),
                }
            )
            drift_events.append(
                {
                    "window_id": window_id,
                    "detected_at": pd.Timestamp.utcnow().isoformat(),
                    "strategy": "sliding",
                    "details": {
                        "trained_windows": selected_windows,
                        "seconds": float(seconds),
                        "samples": samples,
                        "oof_metrics": oof_metrics,
                        "filter": drift_reason,
                    },
                }
            )
            adwin = ADWIN(delta=args.delta)

        processed_eval_windows.append(window_id)

    metrics_df = pd.DataFrame.from_records(records)
    metrics_path = args.output_dir / "metrics_sliding.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to {metrics_path}")

    drift_path = args.output_dir / "drift_events_sliding.json"
    with open(drift_path, "w", encoding="utf-8") as f:
        json.dump(drift_events, f, indent=2, ensure_ascii=False)
    print(f"Drift events saved to {drift_path}")


if __name__ == "__main__":
    main()
