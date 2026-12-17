#!/usr/bin/env python3
"""Merge strategy-specific evaluation outputs and plot comparative metrics.

The script consumes the individual CSV / JSON artefacts produced by:
    - 03_train_static_baseline.py
    - 05_retrain_sliding.py
    - 04_retrain_cumulative.py

It standardises the schemas, concatenates all strategies into a single table,
derives retraining markers (from both the metrics CSV and optional drift-event
logs), and emits:
    1. combined_metrics.csv            # unified metrics table with strategy column
    2. combined_retrain_windows.json   # window -> strategies annotations
    3. figure_<metric>_by_window.png   # line chart per requested metric

Usage example:
    python plot_window_metrics.py \
        --static-metrics ../static_model/static_eval_metrics.csv \
        --sliding-metrics ../results_sliding/metrics_sliding.csv \
        --cumulative-metrics ../results_cumulative/metrics_cumulative.csv \
        --sliding-drift ../results_sliding/drift_events_sliding.json \
        --cumulative-drift ../results_cumulative/drift_events_cumulative.json \
        --window-summary ../windows/window_summary.json \
        --metric f1 \
        --output-dir combined \
        --figure-format pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

import matplotlib.pyplot as plt
import pandas as pd


# Columns expected after normalisation
ORDERED_COLUMNS: Sequence[str] = (
    "window",
    "strategy",
    "samples",
    "f1",
    "precision",
    "recall",
    "accuracy",
    "auc_roc",
    "trained_windows",
    "retrained",
    "retrain_seconds",
    "retrain_samples",
)


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Merge static/sliding/cumulative metrics and plot trends."
    )
    parser.add_argument(
        "--static-metrics",
        type=Path,
        default=base_dir.parent / "static_model" / "static_eval_metrics.csv",
        help="CSV with static baseline evaluation metrics.",
    )
    parser.add_argument(
        "--sliding-metrics",
        type=Path,
        default=base_dir.parent / "results_sliding" / "metrics_sliding.csv",
        help="CSV with sliding strategy metrics.",
    )
    parser.add_argument(
        "--cumulative-metrics",
        type=Path,
        default=base_dir.parent / "results_cumulative" / "metrics_cumulative.csv",
        help="CSV with cumulative strategy metrics.",
    )
    parser.add_argument(
        "--static-drift",
        type=Path,
        default=None,
        help="Optional drift-events JSON for the static strategy (usually absent).",
    )
    parser.add_argument(
        "--sliding-drift",
        type=Path,
        default=base_dir.parent / "results_sliding" / "drift_events_sliding.json",
        help="Optional drift-events JSON for the sliding strategy.",
    )
    parser.add_argument(
        "--cumulative-drift",
        type=Path,
        default=base_dir.parent / "results_cumulative" / "drift_events_cumulative.json",
        help="Optional drift-events JSON for the cumulative strategy.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="f1",
        choices=["f1", "precision", "recall", "accuracy", "auc_roc"],
        help="Metric to plot on the Y-axis.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "combined",
        help="Directory where combined CSV/figure will be written.",
    )
    parser.add_argument(
        "--window-summary",
        type=Path,
        default=base_dir.parent / "windows" / "window_summary.json",
        help="Optional JSON with window_id -> start/end timestamps (from 01_split_windows).",
    )
    parser.add_argument(
        "--figure-dpi",
        type=int,
        default=180,
        help="Resolution for the generated figure.",
    )
    parser.add_argument(
        "--annotate-windows",
        type=int,
        nargs="*",
        default=None,
        help="Specific window ids to annotate with dates (default: first and last window).",
    )
    parser.add_argument(
        "--figure-format",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Image format for the exported figure (default: png).",
    )
    return parser.parse_args()


def resolve_metrics_path(path: Path, strategy: str) -> Path:
    """Gracefully resolve the metrics path, looking for common fallbacks."""
    if path.exists():
        return path

    candidates: List[Path] = []
    parent = path.parent

    if strategy == "sliding":
        candidates.extend(
            [
                parent / "metrics_sliding.csv",
                parent / "metrics_sliding_size8.csv",
            ]
        )
    elif strategy == "static":
        candidates.extend(
            [
                parent / "static_eval_metrics.csv",
            ]
        )
    elif strategy == "cumulative":
        candidates.extend(
            [
                parent / "metrics_cumulative.csv",
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    available = sorted(str(p.name) for p in parent.glob("*.csv"))
    hint = f" Available CSVs: {available}" if available else ""
    raise FileNotFoundError(f"Metrics file not found for {strategy}: {path}.{hint}")


def normalise_metrics(path: Path, strategy: str) -> pd.DataFrame:
    """Load a metrics CSV and align its schema."""
    path = resolve_metrics_path(path, strategy)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found for {strategy}: {path}")

    df = pd.read_csv(path)
    if "window" not in df.columns:
        raise ValueError(f"'window' column missing in {path}")

    df = df.copy()
    df["strategy"] = strategy

    # Ensure required columns exist with sensible defaults
    if "samples" not in df.columns:
        df["samples"] = pd.NA
    if "trained_windows" not in df.columns:
        df["trained_windows"] = ""
    if "retrained" not in df.columns:
        df["retrained"] = False
    if "retrain_seconds" not in df.columns:
        df["retrain_seconds"] = pd.NA
    if "retrain_samples" not in df.columns:
        df["retrain_samples"] = pd.NA

    # Standardise dtypes
    df["window"] = df["window"].astype(int)
    df["samples"] = pd.to_numeric(df["samples"], errors="coerce")
    for col in ["f1", "precision", "recall", "accuracy", "auc_roc"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = pd.NA

    df["retrain_seconds"] = pd.to_numeric(df["retrain_seconds"], errors="coerce")
    df["retrain_samples"] = pd.to_numeric(df["retrain_samples"], errors="coerce")
    df["trained_windows"] = df["trained_windows"].fillna("")
    df["retrained"] = df["retrained"].fillna(False).map(
        lambda x: str(x).strip().lower() == "true" if isinstance(x, str) else bool(x)
    )

    # Reorder columns for consistency
    for col in ORDERED_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    return df[list(ORDERED_COLUMNS)]


def load_all_metrics(args: argparse.Namespace) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    frames.append(normalise_metrics(args.static_metrics, "static"))
    frames.append(normalise_metrics(args.sliding_metrics, "sliding"))
    frames.append(normalise_metrics(args.cumulative_metrics, "cumulative"))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["window", "strategy"]).reset_index(drop=True)
    return combined


def load_window_summary(path: Optional[Path]) -> Dict[int, Dict[str, object]]:
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fp:
        try:
            data = json.load(fp)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in window summary: {path}") from exc
    mapping: Dict[int, Dict[str, object]] = {}
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            window_id = item.get("window_id")
            if window_id is None:
                continue
            mapping[int(window_id)] = item
    return mapping


def load_drift_events(path: Optional[Path], fallback_strategy: str) -> Dict[int, Set[str]]:
    mapping: Dict[int, Set[str]] = {}
    if path is None or not path.exists():
        return mapping

    with open(path, "r", encoding="utf-8") as fp:
        try:
            data = json.load(fp)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}") from exc

    if not isinstance(data, list):
        return mapping

    for event in data:
        if not isinstance(event, dict):
            continue
        window_id = event.get("window_id")
        if window_id is None:
            continue
        strategy_name = (
            event.get("strategy") or fallback_strategy or "unknown"
        )
        mapping.setdefault(int(window_id), set()).add(str(strategy_name))
    return mapping


def merge_retrain_windows(
    metrics: pd.DataFrame,
    drift_maps: Iterable[Dict[int, Set[str]]],
) -> Dict[int, Set[str]]:
    merged: Dict[int, Set[str]] = {}

    # From metrics CSVs
    for row in metrics.itertuples(index=False):
        if getattr(row, "retrained", False):
            merged.setdefault(int(row.window), set()).add(str(row.strategy))

    # From drift logs
    for drift_map in drift_maps:
        for window_id, strategy_set in drift_map.items():
            merged.setdefault(int(window_id), set()).update(strategy_set)

    return merged


def save_outputs(
    metrics: pd.DataFrame,
    retrain_map: Dict[int, Set[str]],
    metric: str,
    output_dir: Path,
    figure_dpi: int,
    window_summary: Dict[int, Dict[str, object]],
    annotation_windows: Sequence[int],
    figure_format: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_csv = output_dir / "combined_metrics.csv"
    metrics.to_csv(combined_csv, index=False)

    retrain_json = {
        str(window): sorted(strategies) for window, strategies in sorted(retrain_map.items())
    }
    with open(output_dir / "combined_retrain_windows.json", "w", encoding="utf-8") as fp:
        json.dump(retrain_json, fp, indent=2, ensure_ascii=False)

    plot_metric(
        metrics,
        retrain_map,
        metric,
        output_dir,
        figure_dpi,
        window_summary,
        annotation_windows,
        figure_format,
    )


def plot_metric(
    metrics: pd.DataFrame,
    retrain_map: Dict[int, Set[str]],
    metric: str,
    output_dir: Path,
    dpi: int,
    window_summary: Dict[int, Dict[str, object]],
    annotation_windows: Sequence[int],
    figure_format: str,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "legend.fontsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    for strategy, group in metrics.groupby("strategy", sort=False):
        group_sorted = group.sort_values("window")
        ax.plot(
            group_sorted["window"],
            group_sorted[metric],
            marker="o",
            markersize=6,
            linewidth=2,
            label=strategy,
        )

    ymin, ymax = ax.get_ylim()
    y_span = ymax - ymin if ymax > ymin else 1.0
    label_y = ymax - 0.02 * y_span

    for window_id in sorted(retrain_map.keys()):
        ax.axvline(
            x=window_id,
            color="#c23b22",
            linestyle="--",
            linewidth=1.6,
            alpha=0.85,
            zorder=0,
        )
        strategies = ", ".join(sorted(retrain_map[window_id]))
        if strategies:
            ax.text(
                window_id + 0.05,
                label_y,
                strategies,
                rotation=90,
                va="top",
                ha="left",
                fontsize=10,
                color="#6b1b12",
            )

    annotation_map: Dict[int, str] = {}
    for window_id in annotation_windows:
        meta = window_summary.get(int(window_id), {})
        timestamp = meta.get("start_timestamp") or meta.get("end_timestamp")
        if isinstance(timestamp, str) and timestamp:
            annotation_map[int(window_id)] = timestamp.split("T")[0]

    unique_windows = sorted(metrics["window"].unique())
    ax.set_xlabel("Evaluation Window")
    ax.set_ylabel(metric.upper())
    ax.set_xticks(unique_windows)

    if annotation_map:
        xtick_labels: List[str] = []
        for w in unique_windows:
            if w in annotation_map:
                xtick_labels.append(f"{w}\n{annotation_map[w]}")
            else:
                xtick_labels.append(str(w))
        ax.set_xticklabels(xtick_labels)

    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(loc="lower right", frameon=True, borderpad=0.6, handlelength=2.0)

    fig.tight_layout()
    figure_path = output_dir / f"figure_{metric}_by_window.{figure_format}"
    save_kwargs = {}
    if figure_format == "png":
        save_kwargs["dpi"] = dpi
    save_kwargs.setdefault("bbox_inches", "tight")
    fig.savefig(figure_path, **save_kwargs)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    metrics = load_all_metrics(args)
    drift_static = load_drift_events(args.static_drift, "static")
    drift_sliding = load_drift_events(args.sliding_drift, "sliding")
    drift_cumulative = load_drift_events(args.cumulative_drift, "cumulative")

    retrain_map = merge_retrain_windows(
        metrics,
        [drift_static, drift_sliding, drift_cumulative],
    )

    window_summary = load_window_summary(args.window_summary)
    if args.annotate_windows:
        annotation_windows = sorted(set(args.annotate_windows))
    else:
        min_win = int(metrics["window"].min())
        max_win = int(metrics["window"].max())
        annotation_windows = [min_win, max_win]

    save_outputs(
        metrics,
        retrain_map,
        args.metric,
        args.output_dir,
        args.figure_dpi,
        window_summary,
        annotation_windows,
        args.figure_format,
    )

    print(f"Combined metrics saved to: {args.output_dir / 'combined_metrics.csv'}")
    print(f"Retrain annotations saved to: {args.output_dir / 'combined_retrain_windows.json'}")
    print(f"Figure saved to: {args.output_dir / f'figure_{args.metric}_by_window.{args.figure_format}'}")


if __name__ == "__main__":
    main()
