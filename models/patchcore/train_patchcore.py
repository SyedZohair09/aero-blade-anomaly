"""Phase 1: PatchCore training and evaluation on AeBAD-S.
Will handle model setup, training loop, and checkpoint export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np
from sklearn.metrics import precision_recall_curve
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.aebad_loader import (
    AeBADSDataset,
    collect_aebad_s_samples,
    summarize_aebad_s,
)
from src.evaluation.metrics import evaluate_predictions
from src.inference.patchcore_infer import (
    PatchCoreConfig,
    PatchCoreModel,
    build_image_transform,
    create_heatmap_overlay,
)


def greedy_coreset_subsampling(
    features: torch.Tensor,
    coreset_ratio: float,
    proj_dim: int = 128,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> torch.Tensor:
    """Select a representative coreset via Johnson-Lindenstrauss projection + k-center greedy."""
    num_samples, feat_dim = features.shape
    target_count = max(1, int(num_samples * coreset_ratio))
    if target_count >= num_samples:
        return features

    rng = torch.Generator(device="cpu").manual_seed(seed)
    proj_matrix = torch.randn(feat_dim, proj_dim, generator=rng, dtype=torch.float32)
    proj_matrix /= np.sqrt(proj_dim)

    # Project features in chunks to avoid high peak memory
    projected_chunks = []
    for start in range(0, num_samples, 50000):
        chunk = features[start : start + 50000].float()
        projected_chunks.append(chunk @ proj_matrix)
    projected = torch.cat(projected_chunks, dim=0).to(device)

    selected_indices = torch.empty(target_count, dtype=torch.long)
    first_idx = int(torch.randint(0, num_samples, (1,), generator=rng).item())
    selected_indices[0] = first_idx

    min_distances = torch.full((num_samples,), float("inf"), device=device, dtype=torch.float32)
    last_center = projected[first_idx : first_idx + 1]

    for i in tqdm(range(1, target_count), desc="Coreset subsampling", leave=False):
        dists = torch.cdist(projected, last_center, p=2.0).squeeze(1)
        min_distances = torch.minimum(min_distances, dists)
        next_idx = int(torch.argmax(min_distances).item())
        selected_indices[i] = next_idx
        last_center = projected[next_idx : next_idx + 1]

    return features[selected_indices.cpu()]


def compute_optimal_threshold(labels: np.ndarray, norm_scores: np.ndarray) -> float:
    """Compute F1-maximizing threshold on normalized scores."""
    if np.unique(labels).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, norm_scores)
    if thresholds.size == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-8)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def format_metric(value: Optional[float]) -> str:
    return f"{value:.4f}" if value is not None else "N/A   "


def print_evaluation_report(metrics: dict[str, object]) -> None:
    """Print readable overall, domain-shift, and defect-type benchmark tables."""
    print("\n=== PatchCore Evaluation Results (AeBAD-S) ===")
    overall = metrics["overall"]
    print(
        f"Overall (n={overall['count']}, anom={overall['num_anomalous']}): "
        f"Img AUROC={format_metric(overall['image_auroc'])} | "
        f"Pix AUROC={format_metric(overall['pixel_auroc'])} | "
        f"Pix AUPRO={format_metric(overall['pixel_aupro'])}"
    )

    print("\n--- By Domain Shift ---")
    for domain, m in metrics["by_domain"].items():
        print(
            f"  {domain:<14} (n={m['count']:<4}, anom={m['num_anomalous']:<4}): "
            f"Img AUROC={format_metric(m['image_auroc'])} | "
            f"Pix AUROC={format_metric(m['pixel_auroc'])} | "
            f"Pix AUPRO={format_metric(m['pixel_aupro'])}"
        )

    print("\n--- By Defect Class (vs good) ---")
    for defect, m in metrics["by_defect"].items():
        print(
            f"  {defect:<14} (n={m['count']:<4}, anom={m['num_anomalous']:<4}): "
            f"Img AUROC={format_metric(m['image_auroc'])} | "
            f"Pix AUROC={format_metric(m['pixel_auroc'])} | "
            f"Pix AUPRO={format_metric(m['pixel_aupro'])}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate PatchCore on AeBAD-S.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "AeBAD_S",
        help="Path to AeBAD_S root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "patchcore",
        help="Directory to save checkpoint, metrics JSON, and overlays.",
    )
    parser.add_argument("--backbone", type=str, default="wide_resnet50_2")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--coreset-ratio", type=float, default=0.05)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument(
        "--max-raw-patches",
        type=int,
        default=400000,
        help="Cap total raw training patches before coreset to fit 16GB RAM (0 = no cap).",
    )
    parser.add_argument(
        "--train-domains",
        nargs="+",
        default=None,
        help="Optional domain filter for training split (e.g. same).",
    )
    parser.add_argument(
        "--test-domains",
        nargs="+",
        default=None,
        help="Optional domain filter for test split.",
    )
    parser.add_argument("--save-overlays", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.data_root.is_dir() or not (args.data_root / "train").is_dir():
        raise FileNotFoundError(
            f"AeBAD_S dataset not found under '{args.data_root}'. "
            "Expected train/, test/, ground_truth/ subfolders inside dataset/AeBAD_S/."
        )

    print("Dataset summary:", json.dumps(summarize_aebad_s(args.data_root), indent=2))

    train_samples = collect_aebad_s_samples(
        args.data_root,
        split="train",
        domains=args.train_domains,
        defect_types=("good",),
    )
    test_samples = collect_aebad_s_samples(
        args.data_root,
        split="test",
        domains=args.test_domains,
    )
    if not train_samples or not test_samples:
        raise RuntimeError(
            f"Insufficient samples found (train={len(train_samples)}, test={len(test_samples)})."
        )

    transform = build_image_transform(args.image_size)
    train_ds = AeBADSDataset(
        train_samples, image_transform=transform, mask_size=(args.image_size, args.image_size)
    )
    test_ds = AeBADSDataset(
        test_samples, image_transform=transform, mask_size=(args.image_size, args.image_size)
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    config = PatchCoreConfig(
        backbone=args.backbone,
        image_size=args.image_size,
        num_neighbors=args.num_neighbors,
    )
    model = PatchCoreModel(config=config, device=args.device)
    print(f"Using device: {model.device} | Backbone: {config.backbone} | Image size: {config.image_size}")

    # 1. Extract normal training patch embeddings (stored as float16 on CPU)
    patch_chunks: list[torch.Tensor] = []
    for batch in tqdm(train_loader, desc="Extracting train patches"):
        embeddings, _ = model.extract_patch_embeddings(batch["image"])
        patch_chunks.append(embeddings.reshape(-1, embeddings.shape[-1]).half().cpu())

    raw_bank = torch.cat(patch_chunks, dim=0)
    print(f"Extracted {raw_bank.shape[0]} raw training patches (dim={raw_bank.shape[1]}).")

    if args.max_raw_patches > 0 and raw_bank.shape[0] > args.max_raw_patches:
        perm = torch.randperm(raw_bank.shape[0])[: args.max_raw_patches]
        raw_bank = raw_bank[perm]
        print(f"Pre-sampled to {raw_bank.shape[0]} patches (--max-raw-patches={args.max_raw_patches}).")

    # 2. Greedy coreset subsampling
    coreset_bank = greedy_coreset_subsampling(
        raw_bank,
        coreset_ratio=args.coreset_ratio,
        device=model.device,
        seed=args.seed,
    )
    model.set_memory_bank(coreset_bank)
    print(f"Memory bank size after coreset ({args.coreset_ratio:.2%}): {coreset_bank.shape[0]} patches.")

    # 3. Evaluate on AeBAD-S test split
    all_labels: list[int] = []
    all_scores: list[float] = []
    all_masks: list[np.ndarray] = []
    all_maps: list[np.ndarray] = []
    all_domains: list[str] = []
    all_defects: list[str] = []
    all_paths: list[str] = []

    for batch in tqdm(test_loader, desc="Evaluating test set"):
        scores, maps = model.predict_batch(batch["image"])
        all_labels.extend(batch["label"].numpy().tolist())
        all_scores.extend(scores.tolist())
        all_masks.append(batch["mask"].numpy())
        all_maps.append(maps)
        all_domains.extend(list(batch["domain"]))
        all_defects.extend(list(batch["defect_type"]))
        all_paths.extend(list(batch["image_path"]))

    labels_np = np.asarray(all_labels, dtype=np.int64)
    scores_np = np.asarray(all_scores, dtype=np.float64)
    masks_np = np.concatenate(all_masks, axis=0)
    maps_np = np.concatenate(all_maps, axis=0)

    # Calibrate normalization range and F1-optimal threshold
    score_min = float(min(scores_np.min(), maps_np.min()))
    score_max = float(max(scores_np.max(), maps_np.max()))
    norm_scores = np.clip((scores_np - score_min) / max(score_max - score_min, 1e-8), 0.0, 1.0)
    model.config.score_min = score_min
    model.config.score_max = score_max
    model.config.threshold = compute_optimal_threshold(labels_np, norm_scores)

    metrics = evaluate_predictions(
        labels=labels_np,
        scores=scores_np,
        masks=masks_np,
        anomaly_maps=maps_np,
        domains=all_domains,
        defect_types=all_defects,
    )
    print_evaluation_report(metrics)

    # 4. Save checkpoint, metrics JSON, and sample overlays
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model.save_checkpoint(args.output_dir / "patchcore_aebad_s.pth")
    metrics_path = args.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")

    if args.save_overlays > 0:
        overlay_dir = args.output_dir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        anom_indices = [i for i, lbl in enumerate(all_labels) if lbl == 1]
        chosen = anom_indices[: args.save_overlays]
        denom = max(score_max - score_min, 1e-8)
        for idx in chosen:
            img_path = Path(all_paths[idx])
            orig_bgr = cv2.imread(str(img_path))
            if orig_bgr is None:
                continue
            orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
            norm_map = np.clip((maps_np[idx] - score_min) / denom, 0.0, 1.0)
            overlay_bgr = create_heatmap_overlay(orig_rgb, norm_map)
            out_name = f"{all_defects[idx]}_{all_domains[idx]}_{img_path.stem}.png"
            cv2.imwrite(str(overlay_dir / out_name), overlay_bgr)
        print(f"Saved {len(chosen)} sample overlays to: {overlay_dir}")


if __name__ == "__main__":
    main()
