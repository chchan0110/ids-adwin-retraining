#!/usr/bin/env python3
"""Train the initial stacking ensemble on the first windows (static baseline).

Usage
-----
    python 03_train_static_baseline.py --train-windows 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --eval-windows 16,17,18,19,20,21,22,23

CatBoost / LightGBM / XGBoost base learners are trained with 5-fold out-of-fold
predictions, and a LogisticRegression meta learner is fitted on those predictions.
The resulting models are the starting point of both retraining strategies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

BASE_MODEL_NAMES = ["catboost", "lightgbm", "xgboost"]


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train static stacking ensemble on sampled windows")
    parser.add_argument("--features-dir", type=Path, default=base_dir / "features")
    parser.add_argument("--model-dir", type=Path, default=base_dir / "preprocessor")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "static_model")
    parser.add_argument("--preprocess-metadata", type=Path, default=base_dir / "preprocessor/preprocess_metadata.json")
    parser.add_argument("--transformer", type=Path, default=base_dir / "preprocessor/column_transformer.joblib")
    parser.add_argument("--train-windows", type=str, default="")
    parser.add_argument("--eval-windows", type=str, default="")
    parser.add_argument("--train-fraction", type=float, default=0.8, help="If train/eval windows not provided, use this fraction of oldest windows for training (default: 0.8).")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--allow-cpu-fallback", action="store_true", help="Allow CPU fallback if GPU training fails")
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


def main() -> None:
    args = parse_args()
    explicit_train = parse_window_list(args.train_windows)
    explicit_eval = parse_window_list(args.eval_windows)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.preprocess_metadata)
    transformer = joblib.load(args.transformer)
    feature_columns: List[str] = metadata["feature_columns"]
    target_column: str = metadata["target_column"]
    available_windows = sorted(int(w) for w in metadata["window_paths"].keys())

    if explicit_train:
        train_windows = explicit_train
    else:
        total = len(available_windows)
        if total < 2:
            raise RuntimeError("Need at least two windows to split train/eval.")
        train_count = max(1, int(round(total * args.train_fraction)))
        if train_count >= total:
            train_count = total - 1
        train_windows = available_windows[:train_count]

    if explicit_eval:
        eval_windows = explicit_eval
    else:
        remaining = [w for w in available_windows if w not in set(train_windows)]
        if not remaining:
            raise RuntimeError("No evaluation windows left; adjust --train-fraction or specify --eval-windows.")
        eval_windows = remaining

    print(f"Train windows: {train_windows}")
    print(f"Eval windows : {eval_windows}")

    # Training data
    train_frames = [
        load_window_frame(args.features_dir, w)
        for w in train_windows
    ]
    df_train = pd.concat(train_frames, ignore_index=True)

    if args.max_samples is not None and len(df_train) > args.max_samples:
        df_train = df_train.sample(n=args.max_samples, random_state=args.random_seed).reset_index(drop=True)
        print(f"Downsampled training data to {args.max_samples:,} samples.")

    X_df = df_train[feature_columns]
    y = df_train[target_column].to_numpy(dtype=np.int32)

    X_transformed = transformer.transform(X_df)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    X_transformed = np.asarray(X_transformed, dtype=np.float32)

    oof_preds = np.zeros((len(df_train), len(BASE_MODEL_NAMES)), dtype=np.float32)
    trained_models: Dict[str, object] = {}
    oof_metrics: Dict[str, Dict[str, float]] = {}

    print(f"Training base models on windows {train_windows} ...")
    for idx, model_name in enumerate(BASE_MODEL_NAMES):
        model, oof = train_with_oof(
            model_name,
            X_transformed,
            y,
            cv_folds=args.cv_folds,
            random_seed=args.random_seed,
            allow_cpu_fallback=args.allow_cpu_fallback,
        )
        trained_models[model_name] = model
        oof_preds[:, idx] = oof
        oof_metrics[model_name] = compute_metrics(y, oof)

    meta_model = LogisticRegression(
        penalty="l2",
        C=1.0,
        max_iter=500,
        solver="lbfgs",
        random_state=args.random_seed,
    )
    meta_model.fit(oof_preds, y)
    meta_prob = meta_model.predict_proba(oof_preds)[:, 1]
    meta_metrics = compute_metrics(y, meta_prob)

    # Save models
    for model_name, model in trained_models.items():
        out_path = args.output_dir / f"base_{model_name}.joblib"
        if model_name == "catboost":
            model.save_model(str(out_path), format="cbm")
        else:
            joblib.dump(model, out_path)
        print(f"Saved {model_name} -> {out_path.name}")

    meta_path = args.output_dir / "meta_logreg.joblib"
    joblib.dump(meta_model, meta_path)
    print(f"Saved meta model -> {meta_path.name}")

    summary = {
        "train_windows": train_windows,
        "eval_windows": eval_windows,
        "oof_metrics": oof_metrics,
        "meta_metrics": meta_metrics,
        "model_paths": {name: str(args.output_dir / f"base_{name}.joblib") for name in BASE_MODEL_NAMES},
        "meta_model_path": str(meta_path),
        "random_seed": args.random_seed,
    }
    summary_path = args.output_dir / "training_summary_static.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Training summary saved -> {summary_path.name}")

    # Evaluation on future windows
    records = []
    for window_id in eval_windows:
        df_eval = load_window_frame(args.features_dir, window_id)
        X_eval_df = df_eval[feature_columns]
        y_eval = df_eval[target_column].to_numpy(dtype=np.int32)

        X_eval = transformer.transform(X_eval_df)
        if hasattr(X_eval, "toarray"):
            X_eval = X_eval.toarray()
        X_eval = np.asarray(X_eval, dtype=np.float32)

        base_probs = np.column_stack(
            [trained_models[name].predict_proba(X_eval)[:, 1].astype(np.float32) for name in BASE_MODEL_NAMES]
        )
        meta_prob_eval = meta_model.predict_proba(base_probs)[:, 1].astype(np.float32)

        metrics = compute_metrics(y_eval, meta_prob_eval)
        metrics.update({"window": window_id, "samples": int(len(y_eval))})
        records.append(metrics)
        print(f"Eval window {window_id:02d}: F1={metrics['f1']:.4f}, AUC={metrics['auc_roc']:.4f}")

    if records:
        eval_df = pd.DataFrame.from_records(records)
        eval_path = args.output_dir / "static_eval_metrics.csv"
        eval_df.to_csv(eval_path, index=False)
        print(f"Evaluation metrics saved -> {eval_path.name}")


if __name__ == "__main__":
    main()
