from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import functional as F


@dataclass
class SampleInfo:
    image_id: int
    file_name: str
    ann_ids: list[int]
    overlap_score: float


def _decode_segmentation(segmentation: Any, height: int, width: int) -> np.ndarray:
    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
    elif isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        rle = mask_utils.frPyObjects(segmentation, height, width)
    else:
        rle = segmentation
    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        mask = np.any(mask, axis=2)
    return mask.astype(np.uint8)


def _segmentation_to_rle(segmentation: Any, height: int, width: int) -> dict[str, Any]:
    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        return mask_utils.merge(rles)
    if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        return mask_utils.frPyObjects(segmentation, height, width)
    return segmentation


def _bbox_xyxy_from_ann(ann: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = ann.get("bbox")
    if not bbox or len(bbox) != 4:
        return None
    x, y, w, h = bbox
    if w <= 1 or h <= 1:
        return None
    return float(x), float(y), float(x + w), float(y + h)


def _bbox_intersection_area(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = x2 - x1
    inter_h = y2 - y1
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    return inter_w * inter_h


def _compute_overlap_score(
    anns: list[dict[str, Any]],
    height: int,
    width: int,
) -> float:
    valid_entries: list[tuple[dict[str, Any], tuple[float, float, float, float]]] = []
    for ann in anns:
        if ann.get("area", 0) <= 0:
            continue
        bbox = _bbox_xyxy_from_ann(ann)
        if bbox is None:
            continue
        valid_entries.append((ann, bbox))

    if len(valid_entries) <= 1:
        return 0.0

    total_overlap = 0.0
    comparisons = 0
    encoded_masks: dict[int, dict[str, Any]] = {}
    for i in range(len(valid_entries)):
        ann_i, box_i = valid_entries[i]
        for j in range(i + 1, len(valid_entries)):
            ann_j, box_j = valid_entries[j]
            if _bbox_intersection_area(box_i, box_j) <= 0:
                comparisons += 1
                continue

            mask_i = encoded_masks.get(i)
            if mask_i is None:
                mask_i = _segmentation_to_rle(ann_i["segmentation"], height, width)
                encoded_masks[i] = mask_i

            mask_j = encoded_masks.get(j)
            if mask_j is None:
                mask_j = _segmentation_to_rle(ann_j["segmentation"], height, width)
                encoded_masks[j] = mask_j

            total_overlap += float(mask_utils.iou([mask_i], [mask_j], [0])[0][0])
            comparisons += 1
    return total_overlap / max(comparisons, 1)


class CocoEggDataset(Dataset):
    def __init__(
        self,
        image_dir: str | Path,
        ann_file: str | Path,
        image_min_size: int = 640,
        image_max_size: int = 1024,
        training: bool = True,
        overlap_aug_prob: float = 0.0,
        include_category_names: list[str] | None = None,
        collapse_to_one_class: bool = True,
        dataset_name: str | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.ann_file = Path(ann_file)
        self.training = training
        self.image_min_size = image_min_size
        self.image_max_size = image_max_size
        self.overlap_aug_prob = overlap_aug_prob
        self.include_category_names = set(include_category_names or [])
        self.collapse_to_one_class = collapse_to_one_class
        self.dataset_name = dataset_name or self.image_dir.parent.name

        self.coco = COCO(str(self.ann_file))
        self.image_ids = sorted(self.coco.getImgIds())
        self.cat_id_to_name = {cat["id"]: cat["name"] for cat in self.coco.loadCats(self.coco.getCatIds())}
        self.allowed_cat_ids = self._build_allowed_cat_ids()
        self.cat_id_to_label = self._build_label_map()
        self.samples = self._load_or_build_samples()

    def _build_allowed_cat_ids(self) -> list[int]:
        if not self.include_category_names:
            return sorted(self.coco.getCatIds())
        allowed = [
            cat_id
            for cat_id, name in self.cat_id_to_name.items()
            if name in self.include_category_names
        ]
        return sorted(allowed)

    def _build_label_map(self) -> dict[int, int]:
        if self.collapse_to_one_class:
            return {cat_id: 1 for cat_id in self.allowed_cat_ids}
        return {cat_id: idx + 1 for idx, cat_id in enumerate(self.allowed_cat_ids)}

    def _samples_cache_path(self) -> Path:
        cache_name = f"{self.ann_file.stem}.samples_cache.json"
        return self.ann_file.with_name(cache_name)

    def _load_or_build_samples(self) -> list[SampleInfo]:
        cache_path = self._samples_cache_path()
        ann_mtime_ns = self.ann_file.stat().st_mtime_ns if self.ann_file.exists() else None
        cache_key = {
            "ann_file": str(self.ann_file.resolve()),
            "ann_mtime_ns": ann_mtime_ns,
            "allowed_cat_ids": self.allowed_cat_ids,
            "collapse_to_one_class": self.collapse_to_one_class,
            "dataset_name": self.dataset_name,
        }

        if cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                if payload.get("cache_key") == cache_key:
                    return [
                        SampleInfo(
                            image_id=int(item["image_id"]),
                            file_name=str(item["file_name"]),
                            ann_ids=[int(ann_id) for ann_id in item["ann_ids"]],
                            overlap_score=float(item["overlap_score"]),
                        )
                        for item in payload.get("samples", [])
                    ]
            except (OSError, ValueError, TypeError, KeyError):
                pass

        samples = self._build_samples()
        try:
            payload = {
                "cache_key": cache_key,
                "samples": [
                    {
                        "image_id": sample.image_id,
                        "file_name": sample.file_name,
                        "ann_ids": sample.ann_ids,
                        "overlap_score": sample.overlap_score,
                    }
                    for sample in samples
                ],
            }
            cache_path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
        except OSError:
            pass
        return samples

    def _build_samples(self) -> list[SampleInfo]:
        samples: list[SampleInfo] = []
        for image_id in self.image_ids:
            image_info = self.coco.loadImgs([image_id])[0]
            ann_ids = self.coco.getAnnIds(imgIds=[image_id], catIds=self.allowed_cat_ids, iscrowd=None)
            anns = self.coco.loadAnns(ann_ids)
            samples.append(
                SampleInfo(
                    image_id=image_id,
                    file_name=image_info["file_name"],
                    ann_ids=ann_ids,
                    overlap_score=_compute_overlap_score(anns, image_info["height"], image_info["width"]),
                )
            )
        return samples

    def build_sample_weights(self) -> list[float]:
        weights = []
        for sample in self.samples:
            weight = 1.0 + 4.0 * sample.overlap_score + 0.15 * math.sqrt(max(len(sample.ann_ids), 1))
            weights.append(weight)
        return weights

    def build_sampler(self) -> WeightedRandomSampler:
        weights = self.build_sample_weights()
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    def __len__(self) -> int:
        return len(self.samples)

    def _resize(self, image: Image.Image, masks: list[np.ndarray], boxes: np.ndarray):
        w, h = image.size
        min_edge = min(w, h)
        max_edge = max(w, h)
        scale = min(self.image_min_size / min_edge, self.image_max_size / max_edge)
        if abs(scale - 1.0) < 1e-6:
            return image, masks, boxes

        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        image = image.resize((new_w, new_h), Image.BILINEAR)
        resized_masks = []
        for mask in masks:
            pil_mask = Image.fromarray(mask * 255)
            pil_mask = pil_mask.resize((new_w, new_h), Image.NEAREST)
            resized_masks.append((np.array(pil_mask) > 127).astype(np.uint8))
        boxes = boxes * scale
        return image, resized_masks, boxes

    def _random_flip(self, image: Image.Image, masks: list[np.ndarray], boxes: np.ndarray):
        if not self.training or random.random() > 0.5:
            return image, masks, boxes
        image = F.hflip(image)
        width, _ = image.size
        masks = [np.fliplr(mask).copy() for mask in masks]
        if len(boxes) > 0:
            x1 = width - boxes[:, 2]
            x2 = width - boxes[:, 0]
            boxes[:, 0] = x1
            boxes[:, 2] = x2
        return image, masks, boxes

    def _apply_overlap_copy_paste(self, image: Image.Image, masks: list[np.ndarray], boxes: np.ndarray, labels: np.ndarray):
        if not self.training or random.random() > self.overlap_aug_prob or len(masks) < 1:
            return image, masks, boxes, labels

        canvas = np.array(image).copy()
        h, w = canvas.shape[:2]
        extra_masks: list[np.ndarray] = []
        extra_boxes: list[list[float]] = []
        extra_labels: list[int] = []

        paste_times = random.randint(1, min(4, len(masks)))
        chosen = random.sample(range(len(masks)), paste_times)
        for idx in chosen:
            mask = masks[idx]
            ys, xs = np.where(mask > 0)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x1, x2 = xs.min(), xs.max() + 1
            y1, y2 = ys.min(), ys.max() + 1
            crop = canvas[y1:y2, x1:x2].copy()
            crop_mask = mask[y1:y2, x1:x2].copy()
            crop_h, crop_w = crop_mask.shape
            if crop_h < 6 or crop_w < 6:
                continue

            shift_x = random.randint(-crop_w // 2, crop_w // 2)
            shift_y = random.randint(-crop_h // 2, crop_h // 2)
            target_x1 = int(np.clip(x1 + shift_x, 0, max(w - crop_w, 0)))
            target_y1 = int(np.clip(y1 + shift_y, 0, max(h - crop_h, 0)))
            target_x2 = target_x1 + crop_w
            target_y2 = target_y1 + crop_h

            roi = canvas[target_y1:target_y2, target_x1:target_x2]
            roi[crop_mask > 0] = crop[crop_mask > 0]
            canvas[target_y1:target_y2, target_x1:target_x2] = roi

            pasted_mask = np.zeros((h, w), dtype=np.uint8)
            pasted_mask[target_y1:target_y2, target_x1:target_x2] = crop_mask
            extra_masks.append(pasted_mask)
            extra_boxes.append([target_x1, target_y1, target_x2, target_y2])
            extra_labels.append(int(labels[idx]))

        if extra_masks:
            image = Image.fromarray(canvas)
            masks = masks + extra_masks
            boxes = np.concatenate([boxes, np.asarray(extra_boxes, dtype=np.float32)], axis=0)
            labels = np.concatenate([labels, np.asarray(extra_labels, dtype=np.int64)], axis=0)
        return image, masks, boxes, labels

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_info = self.coco.loadImgs([sample.image_id])[0]
        image = Image.open(self.image_dir / sample.file_name).convert("RGB")
        anns = self.coco.loadAnns(sample.ann_ids)

        boxes = []
        labels = []
        masks = []
        iscrowd = []
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id not in self.allowed_cat_ids:
                continue
            if ann.get("area", 0) <= 0:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_label[cat_id])
            masks.append(_decode_segmentation(ann["segmentation"], image_info["height"], image_info["width"]))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        boxes_np = np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        labels_np = np.asarray(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)

        image, masks, boxes_np = self._resize(image, masks, boxes_np)
        image, masks, boxes_np = self._random_flip(image, masks, boxes_np)
        image, masks, boxes_np, labels_np = self._apply_overlap_copy_paste(image, masks, boxes_np, labels_np)

        if len(iscrowd) < len(labels_np):
            iscrowd.extend([0] * (len(labels_np) - len(iscrowd)))

        image_tensor = F.to_tensor(image)
        masks_tensor = (
            torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
            if masks
            else torch.zeros((0, image_tensor.shape[1], image_tensor.shape[2]), dtype=torch.uint8)
        )
        boxes_tensor = torch.as_tensor(boxes_np, dtype=torch.float32)
        areas_tensor = (
            (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
            if len(boxes_tensor) > 0
            else torch.zeros((0,), dtype=torch.float32)
        )

        target = {
            "boxes": boxes_tensor,
            "labels": torch.as_tensor(labels_np, dtype=torch.int64),
            "masks": masks_tensor,
            "image_id": torch.tensor([sample.image_id], dtype=torch.int64),
            "area": areas_tensor,
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64),
        }
        return image_tensor, target


class MultiSourceEggDataset(Dataset):
    def __init__(self, datasets: list[CocoEggDataset]) -> None:
        self.datasets = datasets
        self.index_map: list[tuple[int, int]] = []
        for dataset_idx, dataset in enumerate(datasets):
            for sample_idx in range(len(dataset)):
                self.index_map.append((dataset_idx, sample_idx))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int):
        dataset_idx, sample_idx = self.index_map[index]
        return self.datasets[dataset_idx][sample_idx]

    def build_sampler(self) -> WeightedRandomSampler:
        weights: list[float] = []
        for dataset in self.datasets:
            weights.extend(dataset.build_sample_weights())
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def build_dataset_from_specs(
    specs: list[dict[str, Any]],
    image_min_size: int,
    image_max_size: int,
    training: bool,
    overlap_aug_prob: float,
) -> Dataset:
    datasets = []
    for spec in specs:
        datasets.append(
            CocoEggDataset(
                image_dir=spec["image_dir"],
                ann_file=spec["ann_file"],
                image_min_size=image_min_size,
                image_max_size=image_max_size,
                training=training,
                overlap_aug_prob=overlap_aug_prob if training else 0.0,
                include_category_names=spec.get("include_category_names"),
                collapse_to_one_class=spec.get("collapse_to_one_class", True),
                dataset_name=spec.get("name"),
            )
        )
    if len(datasets) == 1:
        return datasets[0]
    return MultiSourceEggDataset(datasets)
