"""Evaluation metrics for AUROC, AUPRO, and VLM hallucination rubric.
Will compute quantitative benchmarks across AeBAD-S domain shifts."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import auc, roc_auc_score


def compute_image_auroc(
    labels: np.ndarray,
    scores: np.ndarray,
) -> Optional[float]:
    """Compute image-level ROC-AUC; returns None if only one class is present."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    if labels_arr.size == 0 or np.unique(labels_arr).size < 2:
        return None
    return float(roc_auc_score(labels_arr, scores_arr))


def compute_pixel_auroc(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
) -> Optional[float]:
    """Compute pixel-level ROC-AUC over flattened binary masks and anomaly maps."""
    masks_flat = (np.asarray(masks) > 0).astype(np.uint8).ravel()
    maps_flat = np.asarray(anomaly_maps, dtype=np.float64).ravel()
    if masks_flat.size == 0 or np.unique(masks_flat).size < 2:
        return None
    return float(roc_auc_score(masks_flat, maps_flat))


def compute_aupro(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limit: float = 0.3,
    num_thresholds: int = 200,
) -> Optional[float]:
    """Compute Area Under the Per-Region Overlap (AUPRO) curve up to fpr_limit."""
    binary_masks = (np.asarray(masks) > 0).astype(np.uint8)
    maps = np.asarray(anomaly_maps, dtype=np.float64)

    if binary_masks.shape != maps.shape or binary_masks.size == 0:
        return None
    if np.sum(binary_masks) == 0 or np.sum(binary_masks == 0) == 0:
        return None

    # Pre-extract pixel values belonging to each connected ground-truth defect region
    structure = np.ones((3, 3), dtype=np.int32)
    region_scores: list[np.ndarray] = []
    for idx in range(binary_masks.shape[0]):
        if not np.any(binary_masks[idx]):
            continue
        labeled, num_regions = connected_components(binary_masks[idx], structure=structure)
        for region_id in range(1, num_regions + 1):
            region_scores.append(maps[idx][labeled == region_id])

    if not region_scores:
        return None

    bg_scores = maps[binary_masks == 0]
    total_bg = float(bg_scores.size)

    min_val = float(maps.min())
    max_val = float(maps.max())
    if max_val <= min_val:
        return 0.0

    # Combine uniform and quantile thresholds so the low-FPR region is well sampled
    uniform_th = np.linspace(min_val, max_val, num_thresholds // 2)
    quantile_th = np.quantile(maps, np.linspace(0.0, 1.0, num_thresholds // 2))
    thresholds = np.unique(np.concatenate([uniform_th, quantile_th]))[::-1]

    fprs: list[float] = []
    pros: list[float] = []

    for th in thresholds:
        fpr = float(np.sum(bg_scores >= th)) / total_bg
        region_overlaps = [
            float(np.mean(scores >= th)) for scores in region_scores
        ]
        pro = float(np.mean(region_overlaps))
        fprs.append(fpr)
        pros.append(pro)
        if fpr >= fpr_limit:
            break

    fpr_arr = np.asarray(fprs, dtype=np.float64)
    pro_arr = np.asarray(pros, dtype=np.float64)

    # Ensure monotonic FPR starting at 0.0 and interpolated cleanly at fpr_limit
    if fpr_arr[0] > 0.0:
        fpr_arr = np.insert(fpr_arr, 0, 0.0)
        pro_arr = np.insert(pro_arr, 0, 0.0)

    if fpr_arr[-1] > fpr_limit and fpr_arr.size >= 2:
        x0, x1 = fpr_arr[-2], fpr_arr[-1]
        y0, y1 = pro_arr[-2], pro_arr[-1]
        alpha = (fpr_limit - x0) / max(x1 - x0, 1e-12)
        fpr_arr[-1] = fpr_limit
        pro_arr[-1] = y0 + alpha * (y1 - y0)
    elif fpr_arr[-1] < fpr_limit:
        fpr_arr = np.append(fpr_arr, fpr_limit)
        pro_arr = np.append(pro_arr, pro_arr[-1])

    order = np.argsort(fpr_arr)
    fpr_sorted = fpr_arr[order]
    pro_sorted = pro_arr[order]
    return float(auc(fpr_sorted, pro_sorted) / fpr_limit)


def _metric_bundle(
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
) -> dict[str, Optional[float] | int]:
    return {
        "count": int(labels.size),
        "num_anomalous": int(np.sum(labels == 1)),
        "image_auroc": compute_image_auroc(labels, scores),
        "pixel_auroc": compute_pixel_auroc(masks, anomaly_maps),
        "pixel_aupro": compute_aupro(masks, anomaly_maps),
    }


def evaluate_predictions(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    domains: Sequence[str],
    defect_types: Sequence[str],
) -> dict[str, object]:
    """Compute overall, per-domain, and per-defect anomaly detection metrics."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    masks_arr = np.asarray(masks, dtype=np.uint8)
    maps_arr = np.asarray(anomaly_maps, dtype=np.float64)
    domains_arr = np.asarray(list(domains))
    defects_arr = np.asarray(list(defect_types))

    results: dict[str, object] = {
        "overall": _metric_bundle(labels_arr, scores_arr, masks_arr, maps_arr),
        "by_domain": {},
        "by_defect": {},
    }

    by_domain: dict[str, object] = {}
    for domain in sorted(set(domains)):
        idx = domains_arr == domain
        by_domain[domain] = _metric_bundle(
            labels_arr[idx], scores_arr[idx], masks_arr[idx], maps_arr[idx]
        )
    results["by_domain"] = by_domain

    by_defect: dict[str, object] = {}
    good_idx = defects_arr == "good"
    for defect in sorted(d for d in set(defect_types) if d != "good"):
        defect_idx = (defects_arr == defect) | good_idx
        by_defect[defect] = _metric_bundle(
            labels_arr[defect_idx],
            scores_arr[defect_idx],
            masks_arr[defect_idx],
            maps_arr[defect_idx],
        )
    results["by_defect"] = by_defect

    return results
