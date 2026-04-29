from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=str)
    parser.add_argument("--annotations", required=True, type=str)
    parser.add_argument("--output", default="outputs/dataset_check", type=str)
    parser.add_argument("--limit", default=12, type=int)
    parser.add_argument("--include-categories", nargs="*", default=None)
    return parser.parse_args()


def random_color(index: int) -> tuple[int, int, int]:
    palette = [(52, 152, 219), (46, 204, 113), (241, 196, 15), (231, 76, 60), (155, 89, 182), (26, 188, 156)]
    return palette[index % len(palette)]


def main():
    args = parse_args()
    image_dir = Path(args.images)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    coco = COCO(args.annotations)
    categories = {cat["id"]: cat["name"] for cat in coco.loadCats(coco.getCatIds())}
    selected = set(args.include_categories or categories.values())
    print(f"Categories: {sorted(categories.values())}")
    print(f"Selected: {sorted(selected)}")

    image_ids = coco.getImgIds()
    print(f"Images: {len(image_ids)}")

    for image_id in image_ids[: args.limit]:
        image_info = coco.loadImgs([image_id])[0]
        image_path = image_dir / image_info["file_name"]
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skip missing image: {image_path}")
            continue

        ann_ids = coco.getAnnIds(imgIds=[image_id])
        anns = [ann for ann in coco.loadAnns(ann_ids) if categories.get(ann["category_id"]) in selected]
        overlay = image.copy()

        for ann_index, ann in enumerate(anns):
            x, y, w, h = ann["bbox"]
            color = random_color(ann_index)
            cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
            cv2.putText(image, categories[ann["category_id"]], (int(x), max(int(y) - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            mask = coco.annToMask(ann).astype(bool)
            overlay[mask] = (0.6 * overlay[mask] + 0.4 * np.array(color)).astype(np.uint8)

        vis = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        cv2.imwrite(str(output_dir / image_info["file_name"]), vis)

    print(f"Saved dataset previews to {output_dir}")


if __name__ == "__main__":
    main()
