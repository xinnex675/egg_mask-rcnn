from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    return tuple(zip(*batch))


def move_targets_to_device(targets, device):
    moved = []
    for target in targets:
        moved.append({k: v.to(device) for k, v in target.items()})
    return moved


def save_checkpoint(path: str | Path, model, optimizer, scheduler, scaler, epoch: int, best_score: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "best_score": best_score,
        },
        path,
    )


def load_checkpoint(path: str | Path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union > 0 else 0.0


@torch.no_grad()
def evaluate_simple(model, data_loader, device) -> dict[str, float]:
    model.eval()
    total_match = 0
    total_gt = 0
    total_pred = 0

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for output, target in zip(outputs, targets):
            pred_masks = (output["masks"].detach().cpu().numpy()[:, 0] > 0.5) if len(output["masks"]) else np.zeros((0, 1, 1), dtype=bool)
            gt_masks = target["masks"].detach().cpu().numpy() > 0

            matched_gt = set()
            for pred_mask in pred_masks:
                best_j = -1
                best_iou = 0.0
                for j, gt_mask in enumerate(gt_masks):
                    if j in matched_gt:
                        continue
                    iou = mask_iou(pred_mask, gt_mask)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_iou >= 0.5 and best_j >= 0:
                    matched_gt.add(best_j)

            total_match += len(matched_gt)
            total_gt += len(gt_masks)
            total_pred += len(pred_masks)

    precision = total_match / max(total_pred, 1)
    recall = total_match / max(total_gt, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    return {"precision50": precision, "recall50": recall, "f1_50": f1}


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def draw_predictions(
    image_bgr: np.ndarray,
    boxes,
    masks,
    scores,
    class_names,
    score_threshold: float,
    count: int | None = None,
) -> np.ndarray:
    canvas = image_bgr.copy()
    overlay = image_bgr.copy()
    rng = np.random.default_rng(1234)

    for idx, score in enumerate(scores):
        if float(score) < score_threshold:
            continue

        color = rng.integers(30, 230, size=3).tolist()
        box = boxes[idx].astype(int).tolist()
        mask = masks[idx] > 0

        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array(color)).astype(np.uint8)
        cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), color, 2)
        label = f"{class_names[1]} {float(score):.2f}"
        cv2.putText(canvas, label, (box[0], max(box[1] - 8, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    canvas = cv2.addWeighted(canvas, 0.7, overlay, 0.3, 0)
    if count is not None:
        summary = f"Egg count: {count}"
        cv2.rectangle(canvas, (12, 12), (220, 52), (20, 20, 20), -1)
        cv2.putText(canvas, summary, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return canvas


def list_images(input_path: str | Path) -> list[Path]:
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in input_path.iterdir() if p.suffix.lower() in exts])
