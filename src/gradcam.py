from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from matplotlib import cm
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.dataset import build_eval_transform

# GradCAM was the hardest part of this project. Took me 3 days to get the overlay working properly


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    return np.array(image).astype(np.float32) / 255.0


def generate_gradcam_overlay(
    model: torch.nn.Module,
    image_path: str | Path,
    class_index: int,
    output_path: str | Path,
    device: torch.device,
) -> Path:
    model.eval()

    rgb_image = load_rgb_image(image_path)
    transform = build_eval_transform()
    input_tensor = transform(Image.fromarray((rgb_image * 255).astype(np.uint8))).unsqueeze(0).to(device)
    target_layers = [model.layer4[-1]]
    targets = [ClassifierOutputTarget(class_index)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    grayscale_cam = np.clip(grayscale_cam, 0, 1)
    heatmap_rgb = cm.get_cmap("RdYlGn_r")(grayscale_cam)[..., :3]
    heatmap_bgr = cv2.cvtColor((heatmap_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    original_bgr = cv2.cvtColor((rgb_image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    heatmap_bgr = cv2.resize(
        heatmap_bgr,
        (original_bgr.shape[1], original_bgr.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    overlay = cv2.addWeighted(original_bgr, 0.55, heatmap_bgr, 0.45, 0)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)
    return output_path
