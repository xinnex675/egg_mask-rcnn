from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import amp
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .config import ensure_output_dir, load_config
    from .dataset import build_dataset_from_specs
    from .model import build_model
    from .utils import collate_fn, evaluate_simple, load_checkpoint, move_targets_to_device, save_checkpoint, save_json, set_seed
except ImportError:
    from config import ensure_output_dir, load_config
    from dataset import build_dataset_from_specs
    from model import build_model
    from utils import collate_fn, evaluate_simple, load_checkpoint, move_targets_to_device, save_checkpoint, save_json, set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    return parser.parse_args()


def _normalize_specs(data_cfg: dict, split: str) -> list[dict]:
    if f"{split}_sets" in data_cfg:
        return data_cfg[f"{split}_sets"]
    return [
        {
            "image_dir": data_cfg[f"{split}_images"],
            "ann_file": data_cfg[f"{split}_annotations"],
            "include_category_names": data_cfg.get("include_category_names"),
            "collapse_to_one_class": data_cfg.get("collapse_to_one_class", True),
            "name": split,
        }
    ]


def make_dataloaders(cfg):
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]

    train_dataset = build_dataset_from_specs(
        specs=_normalize_specs(data_cfg, "train"),
        image_min_size=train_cfg["image_min_size"],
        image_max_size=train_cfg["image_max_size"],
        training=True,
        overlap_aug_prob=train_cfg.get("overlap_aug_prob", 0.0),
    )
    val_dataset = build_dataset_from_specs(
        specs=_normalize_specs(data_cfg, "val"),
        image_min_size=train_cfg["image_min_size"],
        image_max_size=train_cfg["image_max_size"],
        training=False,
        overlap_aug_prob=0.0,
    )

    sampler = train_dataset.build_sampler() if train_cfg.get("weighted_sampling", False) else None
    shuffle = sampler is None
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=shuffle,
        sampler=sampler,
        num_workers=train_cfg["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, train_cfg["num_workers"] // 2),
        pin_memory=True,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    output_dir = ensure_output_dir(cfg)

    device_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    train_loader, val_loader = make_dataloaders(cfg)
    model = build_model(cfg).to(device)

    train_cfg = cfg["train"]
    optimizer = SGD([p for p in model.parameters() if p.requires_grad], lr=train_cfg["lr"], momentum=0.9, weight_decay=train_cfg["weight_decay"])
    scheduler = StepLR(optimizer, step_size=train_cfg["lr_step_size"], gamma=train_cfg["lr_gamma"])
    scaler = amp.GradScaler("cuda", enabled=(device.type == "cuda" and train_cfg.get("amp", True)))

    resume_from = train_cfg.get("resume_from")
    start_epoch = 0
    best_score = 0.0
    if resume_from and Path(resume_from).exists():
        ckpt = load_checkpoint(resume_from, model, optimizer=None, scheduler=None, scaler=None, map_location=device)
        start_epoch = int(ckpt.get("epoch", 0))
        best_score = float(ckpt.get("best_score", 0.0))
        print(f"Loaded weights from {resume_from}")

    history = []
    epochs = train_cfg["epochs"]
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 0.0))

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        pbar = tqdm(train_loader, desc=f"{train_cfg.get('stage_name', 'train')} {epoch + 1}/{epochs}")
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = move_targets_to_device(targets, device)

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast("cuda", enabled=(device.type == "cuda" and train_cfg.get("amp", True))):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())

            scaler.scale(loss).backward()
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step()
        metrics = evaluate_simple(model, val_loader, device)
        epoch_loss /= max(len(train_loader), 1)
        elapsed = time.time() - start_time
        score = metrics["f1_50"]

        record = {
            "epoch": epoch + 1,
            "loss": epoch_loss,
            "precision50": metrics["precision50"],
            "recall50": metrics["recall50"],
            "f1_50": metrics["f1_50"],
            "elapsed_sec": elapsed,
        }
        history.append(record)
        save_json(output_dir / "history.json", history)

        print(
            f"Epoch {epoch + 1}: loss={epoch_loss:.4f}, "
            f"precision50={metrics['precision50']:.4f}, "
            f"recall50={metrics['recall50']:.4f}, "
            f"f1_50={metrics['f1_50']:.4f}, time={elapsed:.1f}s"
        )

        save_checkpoint(output_dir / "last.pth", model, optimizer, scheduler, scaler, epoch + 1, best_score)
        if score >= best_score:
            best_score = score
            save_checkpoint(output_dir / "best.pth", model, optimizer, scheduler, scaler, epoch + 1, best_score)

    print(f"Training done. Best f1_50={best_score:.4f}")


if __name__ == "__main__":
    main()
