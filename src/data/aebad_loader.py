"""Helper to collect nested AeBAD-S image and ground-truth paths.
Covers ablation/breakdown/fracture/groove across illumination/background/same/view."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFECT_CLASSES = ("good", "ablation", "breakdown", "fracture", "groove")
DOMAIN_SHIFTS = ("same", "illumination", "background", "view")


@dataclass(frozen=True)
class AeBADSample:
    """Single AeBAD-S image entry with optional ground-truth mask and metadata."""

    image_path: Path
    mask_path: Optional[Path]
    split: str
    defect_type: str
    domain: str
    label: int  # 0 = good (normal), 1 = anomalous


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _resolve_mask_path(
    gt_root: Path,
    defect_type: str,
    domain: str,
    image_path: Path,
) -> Optional[Path]:
    """Find matching ground-truth mask for an anomalous test image if present."""
    if defect_type == "good" or not gt_root.exists():
        return None

    search_dirs = []
    if domain != "unspecified":
        search_dirs.append(gt_root / defect_type / domain)
    search_dirs.append(gt_root / defect_type)

    candidates = [
        image_path.name,
        f"{image_path.stem}.png",
        f"{image_path.stem}_mask.png",
        f"{image_path.stem}_mask{image_path.suffix}",
    ]

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in candidates:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def collect_aebad_s_samples(
    root_dir: str | Path,
    split: str = "test",
    domains: Optional[Sequence[str]] = None,
    defect_types: Optional[Sequence[str]] = None,
) -> list[AeBADSample]:
    """Collect nested AeBAD-S image and mask paths for a split.

    Expected layout:
        AeBAD_S/{train, test, ground_truth}/{good, ablation, breakdown, fracture, groove}/{illumination, background, same, view}/
    """
    root = Path(root_dir)
    split_dir = root / split
    gt_root = root / "ground_truth"

    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"AeBAD-S split directory not found: {split_dir}. "
            "Place or link the AeBAD_S dataset into dataset/AeBAD_S/ first."
        )

    allowed_domains = set(domains) if domains is not None else None
    allowed_defects = set(defect_types) if defect_types is not None else None

    samples: list[AeBADSample] = []

    for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        defect_type = defect_dir.name
        if allowed_defects is not None and defect_type not in allowed_defects:
            continue

        label = 0 if defect_type == "good" else 1

        # Handle nested domain folders (illumination, background, same, view)
        domain_subdirs = sorted(p for p in defect_dir.iterdir() if p.is_dir())
        if domain_subdirs:
            for domain_dir in domain_subdirs:
                domain = domain_dir.name
                if allowed_domains is not None and domain not in allowed_domains:
                    continue
                for img_path in sorted(p for p in domain_dir.rglob("*") if _is_image_file(p)):
                    mask_path = (
                        _resolve_mask_path(gt_root, defect_type, domain, img_path)
                        if split == "test"
                        else None
                    )
                    samples.append(
                        AeBADSample(
                            image_path=img_path,
                            mask_path=mask_path,
                            split=split,
                            defect_type=defect_type,
                            domain=domain,
                            label=label,
                        )
                    )
        else:
            # Fallback if images sit directly inside split/defect_type/
            if allowed_domains is not None and "unspecified" not in allowed_domains:
                continue
            for img_path in sorted(p for p in defect_dir.iterdir() if _is_image_file(p)):
                mask_path = (
                    _resolve_mask_path(gt_root, defect_type, "unspecified", img_path)
                    if split == "test"
                    else None
                )
                samples.append(
                    AeBADSample(
                        image_path=img_path,
                        mask_path=mask_path,
                        split=split,
                        defect_type=defect_type,
                        domain="unspecified",
                        label=label,
                    )
                )

    return samples


def summarize_aebad_s(root_dir: str | Path) -> dict[str, dict[str, int]]:
    """Return image counts grouped by split, defect type, and domain shift."""
    summary: dict[str, dict[str, int]] = {}
    root = Path(root_dir)
    for split in ("train", "test"):
        if not (root / split).is_dir():
            continue
        samples = collect_aebad_s_samples(root, split=split)
        counts = Counter(f"{s.defect_type}/{s.domain}" for s in samples)
        summary[split] = dict(sorted(counts.items()))
    return summary


class AeBADSDataset:
    """PyTorch-compatible dataset yielding transformed images, labels, masks, and metadata."""

    def __init__(
        self,
        samples: Iterable[AeBADSample],
        image_transform: Optional[Callable[[Image.Image], object]] = None,
        mask_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self.samples = list(samples)
        self.image_transform = image_transform
        self.mask_size = mask_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        orig_w, orig_h = image.size

        if self.mask_size is not None:
            target_h, target_w = self.mask_size
        else:
            target_h, target_w = orig_h, orig_w

        if sample.mask_path is not None and sample.mask_path.is_file():
            mask_img = Image.open(sample.mask_path).convert("L")
            if mask_img.size != (target_w, target_h):
                mask_img = mask_img.resize((target_w, target_h), Image.NEAREST)
            mask = (np.asarray(mask_img, dtype=np.float32) > 127.5).astype(np.uint8)
        else:
            mask = np.zeros((target_h, target_w), dtype=np.uint8)

        transformed = self.image_transform(image) if self.image_transform else image

        return {
            "image": transformed,
            "label": sample.label,
            "mask": mask,
            "defect_type": sample.defect_type,
            "domain": sample.domain,
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path) if sample.mask_path else "",
        }
