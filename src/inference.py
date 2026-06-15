"""Single-image inference with calibrated probability + optional Grad-CAM.

Usage:
    python -m src.inference --checkpoint runs/best.pt --image slice.png --gradcam cam.png
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image

from .data import build_transforms
from .model import GradCAM
from .utils import get_logger

LOG = get_logger()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict on one image (research only).")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--gradcam", default=None, help="Path to save a Grad-CAM overlay PNG.")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Local import keeps evaluate/train importable without circular deps.
    from .evaluate import load_checkpoint

    model, ckpt = load_checkpoint(args.checkpoint, device)
    idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
    temperature = float(ckpt.get("temperature", 1.0))

    tf = build_transforms(int(ckpt["image_size"]), bool(ckpt["grayscale"]), train=False)
    img = Image.open(args.image).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x) / max(temperature, 1e-2)  # temperature-calibrated
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    order = np.argsort(probs)[::-1]
    LOG.info("Prediction for %s:", args.image)
    for i in order:
        LOG.info("  %-12s %6.2f%%", idx_to_class[int(i)], 100 * probs[int(i)])
    top = int(order[0])
    LOG.info("Top class: %s (calibrated p=%.3f, T=%.2f)",
             idx_to_class[top], probs[top], temperature)

    if args.gradcam:
        _save_gradcam(model, x, img, int(ckpt["image_size"]), args.gradcam, top)

    print(
        "\n[!] Research/educational output only. This is NOT a diagnosis and not a "
        "medical device. A positive score on a normal scan is a false positive, "
        "not early foresight. Always consult a qualified radiologist."
    )


def _save_gradcam(model, x, pil_img, image_size, out_path, class_idx) -> None:
    import matplotlib.cm as cm

    cam_engine = GradCAM(model)
    cam, _ = cam_engine(x, class_idx=class_idx)
    cam_engine.close()
    cam_np = cam.cpu().numpy()

    base = pil_img.convert("RGB").resize((image_size, image_size))
    base_np = np.asarray(base).astype(np.float32) / 255.0
    heat = cm.jet(cam_np)[..., :3]
    overlay = np.clip(0.55 * base_np + 0.45 * heat, 0, 1)
    Image.fromarray((overlay * 255).astype(np.uint8)).save(out_path)
    LOG.info("Saved Grad-CAM overlay -> %s", out_path)


if __name__ == "__main__":
    main()
