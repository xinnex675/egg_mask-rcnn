from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch
from torchvision.transforms import functional as F
from tqdm import tqdm

try:
    from .config import load_config
    from .model import build_model
    from .utils import draw_predictions, list_images, load_checkpoint
except ImportError:
    from config import load_config
    from model import build_model
    from utils import draw_predictions, list_images, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--weights", required=True, type=str)
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument(
        "--max-side",
        type=int,
        default=2000,
        help="Resize images so the longest side does not exceed this value. Use 0 to disable resizing.",
    )
    return parser.parse_args()


def resize_if_needed(image_bgr, max_side: int):
    if max_side <= 0:
        return image_bgr, 1.0

    height, width = image_bgr.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_side:
        return image_bgr, 1.0

    scale = max_side / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, scale


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_config(args.config)
    device_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(device)
    load_checkpoint(args.weights, model, map_location=device)
    model.eval()

    pred_cfg = cfg.get("predict", {})
    score_threshold = float(pred_cfg.get("score_threshold", 0.5))
    mask_threshold = float(pred_cfg.get("mask_threshold", 0.5))
    class_names = cfg.get("class_names", ["background", "egg"])
    count_results: list[dict[str, int | str]] = []

    for image_path in tqdm(list_images(args.input), desc="Predict"):
        image_bgr = cv2.imread(str(image_path))
        resized_bgr, scale = resize_if_needed(image_bgr, args.max_side)
        image_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        image_tensor = F.to_tensor(image_rgb).to(device)
        output = model([image_tensor])[0]
        boxes = output["boxes"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()
        masks = (output["masks"].detach().cpu().numpy()[:, 0] > mask_threshold) if len(output["masks"]) else []
        egg_count = int((scores >= score_threshold).sum())
        vis = draw_predictions(resized_bgr, boxes, masks, scores, class_names, score_threshold, count=egg_count)
        cv2.imwrite(str(output_dir / image_path.name), vis)
        count_results.append(
            {
                "image": image_path.name,
                "egg_count": egg_count,
                "original_size": [int(image_bgr.shape[1]), int(image_bgr.shape[0])],
                "inference_size": [int(resized_bgr.shape[1]), int(resized_bgr.shape[0])],
                "resize_scale": round(float(scale), 6),
            }
        )
        print(f"{image_path.name}: {egg_count} (size {image_bgr.shape[1]}x{image_bgr.shape[0]} -> {resized_bgr.shape[1]}x{resized_bgr.shape[0]})")

    summary_path = output_dir / "counts.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(count_results, f, indent=2, ensure_ascii=False)

    print(f"Saved visualized predictions to {output_dir}")
    print(f"Saved egg counts to {summary_path}")


if __name__ == "__main__":
    main()
