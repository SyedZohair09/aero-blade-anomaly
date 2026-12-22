"""Single-image PatchCore inference and heatmap overlay export.
Will load trained checkpoints and generate visual anomaly maps."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PatchCoreConfig:
    """Configuration stored alongside a trained PatchCore memory bank."""

    backbone: str = "wide_resnet50_2"
    image_size: int = 224
    num_neighbors: int = 9
    gaussian_sigma: float = 4.0
    score_min: float = 0.0
    score_max: float = 1.0
    threshold: float = 0.5


def build_image_transform(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet preprocessing transform for PatchCore."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _create_backbone(name: str) -> nn.Module:
    if name == "wide_resnet50_2":
        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        return models.wide_resnet50_2(weights=weights)
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        return models.resnet50(weights=weights)
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        return models.resnet18(weights=weights)
    raise ValueError(f"Unsupported backbone: {name}")


class PatchCoreModel(nn.Module):
    """PatchCore feature extractor and memory-bank nearest-neighbor scorer."""

    def __init__(
        self,
        config: PatchCoreConfig,
        device: Optional[str | torch.device] = None,
    ) -> None:
        super().__init__()
        self.config = config
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.backbone = _create_backbone(config.backbone).to(self.device)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        self._features: dict[str, torch.Tensor] = {}
        self.backbone.layer2.register_forward_hook(self._save_hook("layer2"))
        self.backbone.layer3.register_forward_hook(self._save_hook("layer3"))

        self.patch_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.memory_bank: Optional[torch.Tensor] = None

    def _save_hook(self, layer_name: str):
        def hook(_module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
            self._features[layer_name] = output

        return hook

    @torch.no_grad()
    def extract_patch_embeddings(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract aligned layer2+layer3 patch embeddings: [B, H_p*W_p, C], (H_p, W_p)."""
        self._features.clear()
        images = images.to(self.device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            _ = self.backbone(images)

        feat_l2 = self._features["layer2"]
        feat_l3 = self._features["layer3"]

        target_hw = feat_l2.shape[-2:]
        feat_l3_up = F.interpolate(
            feat_l3, size=target_hw, mode="bilinear", align_corners=False
        )
        fused = torch.cat([feat_l2, feat_l3_up], dim=1)
        pooled = self.patch_pool(fused)

        b, c, h_p, w_p = pooled.shape
        embeddings = pooled.permute(0, 2, 3, 1).reshape(b, h_p * w_p, c)
        return embeddings, (h_p, w_p)

    def set_memory_bank(self, memory_bank: torch.Tensor) -> None:
        """Store memory bank on the active device in float32 for fast distance queries."""
        self.memory_bank = memory_bank.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def predict_batch(
        self,
        images: torch.Tensor,
        chunk_size: int = 4096,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute image anomaly scores [B] and pixel anomaly maps [B, H, W]."""
        if self.memory_bank is None:
            raise RuntimeError("Memory bank is not loaded or trained yet.")

        embeddings, (h_p, w_p) = self.extract_patch_embeddings(images)
        b, n_patches, _ = embeddings.shape
        flat_patches = embeddings.reshape(-1, embeddings.shape[-1]).float()

        bank = self.memory_bank
        k = min(self.config.num_neighbors, bank.shape[0])

        # Batched nearest-neighbor search to stay well within 6GB VRAM
        min_dists = []
        neighbor_dists_list = []
        for start in range(0, flat_patches.shape[0], chunk_size):
            query = flat_patches[start : start + chunk_size]
            dists = torch.cdist(query, bank, p=2.0)
            topk_dists, _ = torch.topk(dists, k=k, dim=1, largest=False)
            min_dists.append(topk_dists[:, 0])
            neighbor_dists_list.append(topk_dists)

        nearest_dists = torch.cat(min_dists, dim=0).view(b, h_p, w_p)
        topk_all = torch.cat(neighbor_dists_list, dim=0).view(b, n_patches, k)

        # PatchCore image-level re-weighting using k-nearest neighbors of the max patch
        max_patch_idx = torch.argmax(nearest_dists.view(b, -1), dim=1)
        batch_indices = torch.arange(b, device=self.device)
        max_patch_knn = topk_all[batch_indices, max_patch_idx]  # [B, k]
        s_star = max_patch_knn[:, 0]
        weights = F.softmax(max_patch_knn, dim=1)
        image_scores = s_star * (1.0 - weights[:, 0]) if k > 1 else s_star

        upsampled = F.interpolate(
            nearest_dists.unsqueeze(1),
            size=(self.config.image_size, self.config.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        maps_np = upsampled.cpu().numpy()
        smoothed_maps = np.stack(
            [
                gaussian_filter(m, sigma=self.config.gaussian_sigma)
                for m in maps_np
            ],
            axis=0,
        )
        return image_scores.cpu().numpy(), smoothed_maps

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save memory bank and config to a .pth checkpoint file."""
        if self.memory_bank is None:
            raise RuntimeError("Cannot save checkpoint before setting memory_bank.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "memory_bank": self.memory_bank.detach().cpu().half(),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: Optional[str | torch.device] = None,
    ) -> "PatchCoreModel":
        """Load a saved PatchCore checkpoint for inference."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = PatchCoreConfig(**ckpt["config"])
        model = cls(config=config, device=device)
        model.set_memory_bank(ckpt["memory_bank"])
        return model


def create_heatmap_overlay(
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a normalized anomaly heatmap onto an RGB image and return BGR for OpenCV."""
    h, w = image_rgb.shape[:2]
    resized_map = cv2.resize(anomaly_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    clipped = np.clip(resized_map, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * clipped)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(image_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0)


class PatchCorePredictor:
    """High-level single-image inference wrapper for Phase 1 & FastAPI integration."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Optional[str] = None,
    ) -> None:
        self.model = PatchCoreModel.from_checkpoint(checkpoint_path, device=device)
        self.transform = build_image_transform(self.model.config.image_size)

    def predict(
        self,
        image_path: str | Path,
        alpha: float = 0.45,
    ) -> dict[str, object]:
        """Run PatchCore inference on a single image and produce a heatmap overlay."""
        pil_img = Image.open(image_path).convert("RGB")
        orig_rgb = np.asarray(pil_img)
        tensor = self.transform(pil_img).unsqueeze(0)

        raw_scores, raw_maps = self.model.predict_batch(tensor)
        raw_score = float(raw_scores[0])
        raw_map = raw_maps[0]

        cfg = self.model.config
        denom = max(cfg.score_max - cfg.score_min, 1e-8)
        norm_score = float(np.clip((raw_score - cfg.score_min) / denom, 0.0, 1.0))
        norm_map = np.clip((raw_map - cfg.score_min) / denom, 0.0, 1.0)

        overlay_bgr = create_heatmap_overlay(orig_rgb, norm_map, alpha=alpha)

        return {
            "raw_score": raw_score,
            "anomaly_score": norm_score,
            "is_anomalous": norm_score >= cfg.threshold,
            "threshold": cfg.threshold,
            "anomaly_map": norm_map,
            "overlay_bgr": overlay_bgr,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image PatchCore inference.")
    parser.add_argument("--image", type=Path, required=True, help="Input blade image path.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "patchcore" / "patchcore_aebad_s.pth",
        help="Path to trained PatchCore .pth checkpoint.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to save the heatmap overlay image.",
    )
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = PatchCorePredictor(args.checkpoint, device=args.device)
    result = predictor.predict(args.image)

    print(
        f"Image: {args.image} | Raw Score: {result['raw_score']:.4f} | "
        f"Normalized Score: {result['anomaly_score']:.4f} | "
        f"Anomalous: {result['is_anomalous']}"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), result["overlay_bgr"])
        print(f"Saved heatmap overlay to: {args.out}")


if __name__ == "__main__":
    main()
