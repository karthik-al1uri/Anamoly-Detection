"""Calibrate per-pixel error statistics for a trained checkpoint and compare scoring methods.

    python -m ml.evaluation.calibrate_scoring --category bottle

What it does:
  1. Fits per-pixel reconstruction-error mean/std on the category's defect-free
     training images (train/good).
  2. Scores every test image two ways: the legacy whole-image mean MSE, and the
     normalised top-1% score (ml/inference/pixel_stats.py).
  3. Reports image-level ROC AUC for both, plus pixel-level ROC AUC against the
     MVTec ground-truth masks for the normalised maps.
  4. Picks the operating threshold from the training images only (a high percentile
     of their normalised scores), so the test labels are never used to choose it,
     and reports accuracy, precision, recall, F1 and balanced accuracy at that threshold.
  5. Writes the statistics, score type and threshold back into the checkpoint, which
     the streaming simulator then picks up automatically, and saves a JSON report.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ml.data.mvtec import create_evaluation_dataset, create_training_dataset
from ml.inference.pixel_stats import (
    DEFAULT_SIGMA,
    DEFAULT_TOP_FRACTION,
    anomaly_maps,
    fit_error_statistics,
    squared_error_map,
    top_fraction_score,
)
from ml.inference.score_frame import load_model_checkpoint
from ml.inference.thresholds import compute_binary_metrics, roc_auc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", default="data/raw/mvtec_ad")
    parser.add_argument("--category", required=True)
    parser.add_argument("--checkpoint-path", default=None, help="Defaults to artifacts/models/<category>_autoencoder.pt")
    parser.add_argument("--output-dir", default="artifacts/evaluation")
    parser.add_argument("--threshold-percentile", type=float, default=99.0,
                        help="Percentile of training-image scores used as the anomaly threshold.")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--top-fraction", type=float, default=DEFAULT_TOP_FRACTION)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-write-checkpoint", action="store_true")
    return parser.parse_args()


def load_mask(dataset_root: str, category: str, image_path: str, size: int) -> np.ndarray:
    path = Path(image_path)
    defect = path.parent.name
    if defect == "good":
        return np.zeros((size, size), dtype=bool)
    mask_path = Path(dataset_root) / category / "ground_truth" / defect / f"{path.stem}_mask.png"
    if not mask_path.exists():
        return np.zeros((size, size), dtype=bool)
    with Image.open(mask_path) as mask:
        return np.asarray(mask.convert("L").resize((size, size), Image.NEAREST)) > 127


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint_path or f"artifacts/models/{args.category}_autoencoder.pt"
    model, metadata = load_model_checkpoint(checkpoint_path)
    image_size = int(metadata.get("image_size") or 256)

    train_set = create_training_dataset(args.dataset_root, args.category, image_size=image_size)
    test_set = create_evaluation_dataset(args.dataset_root, args.category, image_size=image_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    error_mean, error_std = fit_error_statistics(train_loader, model)

    train_scores: list[float] = []
    with torch.no_grad():
        for batch in train_loader:
            train_scores += top_fraction_score(
                anomaly_maps(batch, model, error_mean, error_std, args.sigma), args.top_fraction)
    threshold = float(np.percentile(train_scores, args.threshold_percentile))

    labels: list[int] = []
    paths: list[str] = []
    mean_mse: list[float] = []
    normalized: list[float] = []
    pixel_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    with torch.no_grad():
        for frames, batch_labels, batch_paths in test_loader:
            mean_mse += squared_error_map(frames, model).flatten(1).mean(1).tolist()
            maps = anomaly_maps(frames, model, error_mean, error_std, args.sigma)
            normalized += top_fraction_score(maps, args.top_fraction)
            labels += [int(v) for v in batch_labels.tolist()]
            paths += list(batch_paths)
            for path, m in zip(batch_paths, maps[:, 0].numpy()):
                pixel_scores.append(m.ravel())
                pixel_labels.append(load_mask(args.dataset_root, args.category, path, image_size).ravel())

    predictions = [int(s > threshold) for s in normalized]
    metrics = compute_binary_metrics(labels, predictions)
    pix_s, pix_l = np.concatenate(pixel_scores), np.concatenate(pixel_labels).astype(int)
    pixel_auc = roc_auc(pix_l, pix_s) if pix_l.any() else None

    report = {
        "category": args.category,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint_path,
        "train_images": len(train_set),
        "test_images": len(test_set),
        "test_defective": int(sum(labels)),
        "scoring": {"sigma": args.sigma, "top_fraction": args.top_fraction},
        "image_roc_auc": {
            "mean_mse (legacy)": round(roc_auc(labels, mean_mse), 4),
            "normalized_top1pct": round(roc_auc(labels, normalized), 4),
        },
        "pixel_roc_auc_normalized": round(pixel_auc, 4) if pixel_auc is not None else None,
        "threshold": {"value": threshold, "source": f"p{args.threshold_percentile:g} of training-image scores"},
        "metrics_at_threshold": metrics,
        "per_image": [
            {"image_path": p, "label": y, "mean_mse": m, "score": s, "prediction": yhat}
            for p, y, m, s, yhat in zip(paths, labels, mean_mse, normalized, predictions)
        ],
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{args.category}_scoring.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.no_write_checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        checkpoint.update({
            "error_mean": error_mean,
            "error_std": error_std,
            "score_type": "normalized_top1pct",
            "scoring": report["scoring"],
            "threshold": threshold,
            "threshold_strategy": f"train_p{args.threshold_percentile:g}",
            "threshold_details": {"source": report["threshold"]["source"]},
        })
        torch.save(checkpoint, checkpoint_path)

    summary = {k: report[k] for k in ("image_roc_auc", "pixel_roc_auc_normalized", "threshold")}
    summary["metrics_at_threshold"] = {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1",
                                                                "balanced_accuracy")}
    print(json.dumps(summary, indent=2))
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
