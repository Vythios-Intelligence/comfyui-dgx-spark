"""Lightweight CLAHE + unsharp for SAM3 count preprocessing."""

from __future__ import annotations

import numpy as np
import torch


def _tensor_to_u8(image: torch.Tensor) -> np.ndarray:
    arr = image[0] if image.dim() == 4 else image
    return (arr.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)


def _u8_to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0)


def apply_clahe_np(
    rgb: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
) -> np.ndarray:
    """CLAHE on L channel (LAB). clip_limit<=0 → passthrough."""
    if clip_limit <= 0:
        return rgb
    import cv2

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(max(2, int(tile_grid)), max(2, int(tile_grid))),
    )
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)


def apply_unsharp_np(
    rgb: np.ndarray,
    *,
    amount: float = 0.4,
    radius: float = 1.5,
    threshold: int = 0,
) -> np.ndarray:
    """Unsharp mask. amount<=0 → passthrough."""
    if amount <= 0:
        return rgb
    import cv2

    r = max(0.5, float(radius))
    # kernel size from sigma
    k = max(3, int(r * 4) | 1)
    blur = cv2.GaussianBlur(rgb, (k, k), r)
    sharp = cv2.addWeighted(rgb, 1.0 + float(amount), blur, -float(amount), 0)
    if threshold > 0:
        low = np.abs(rgb.astype(np.int16) - blur.astype(np.int16)) < int(threshold)
        sharp = np.where(low, rgb, sharp)
    return sharp.clip(0, 255).astype(np.uint8)


class ImageCLAHE:
    """Contrast-limited adaptive histogram equalization (LAB-L)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "clip_limit": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.0,
                        "max": 8.0,
                        "step": 0.1,
                        "tooltip": "0 = bypass (passthrough).",
                    },
                ),
                "tile_grid": (
                    "INT",
                    {"default": 8, "min": 2, "max": 32, "step": 1},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "synth_dataset/preprocess"

    def apply(self, image, clip_limit: float = 2.0, tile_grid: int = 8):
        rgb = _tensor_to_u8(image)
        out = apply_clahe_np(rgb, clip_limit=float(clip_limit), tile_grid=int(tile_grid))
        return (_u8_to_tensor(out),)


class ImageUnsharp:
    """Mild unsharp mask to recover soft edges (e.g. defocused metal/ends)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "amount": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "0 = bypass (passthrough).",
                    },
                ),
                "radius": (
                    "FLOAT",
                    {"default": 1.5, "min": 0.5, "max": 5.0, "step": 0.1},
                ),
                "threshold": (
                    "INT",
                    {"default": 0, "min": 0, "max": 50, "step": 1},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "synth_dataset/preprocess"

    def apply(
        self,
        image,
        amount: float = 0.35,
        radius: float = 1.5,
        threshold: int = 0,
    ):
        rgb = _tensor_to_u8(image)
        out = apply_unsharp_np(
            rgb,
            amount=float(amount),
            radius=float(radius),
            threshold=int(threshold),
        )
        return (_u8_to_tensor(out),)


NODE_CLASS_MAPPINGS = {
    "ImageCLAHE": ImageCLAHE,
    "ImageUnsharp": ImageUnsharp,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageCLAHE": "Image CLAHE",
    "ImageUnsharp": "Image Unsharp",
}
