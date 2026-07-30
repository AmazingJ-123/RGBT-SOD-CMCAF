"""Train CMCAF for RGB-D salient object detection.

Sec. 4.4 of the paper keeps the CMCAF architecture and hyperparameters
unchanged and replaces the thermal auxiliary modality with depth.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import StepLR

from data import get_loader
from models.CMCAF import CMCAF


DEEP_SUPERVISION_WEIGHTS = (1.0, 0.5, 0.25, 0.125, 0.0625)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CMCAF on RGB-D SOD data")
    parser.add_argument("--rgb-root", default="./data/RGBD/train_images/")
    parser.add_argument("--gt-root", default="./data/RGBD/train_masks/")
    parser.add_argument("--depth-root", default="./data/RGBD/train_depth/")
    parser.add_argument(
        "--pretrained-backbone",
        default="./pretrained/swin_base_patch4_window12_384_22k.pth",
    )
    parser.add_argument("--save-dir", default="./checkpoints/CMCAF_RGBD/")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def soft_iou_loss(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    prediction = torch.sigmoid(logits)
    dims = tuple(range(1, prediction.ndim))
    intersection = (prediction * target).sum(dim=dims)
    union = prediction.sum(dim=dims) + target.sum(dim=dims) - intersection
    return 1.0 - ((intersection + eps) / (union + eps)).mean()


def hybrid_saliency_loss(logits: Tensor, target: Tensor) -> Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    return bce + soft_iou_loss(logits, target)


def total_cmcaf_loss(outputs: tuple[Tensor, ...], target: Tensor) -> tuple[Tensor, list[Tensor]]:
    if len(outputs) != 5:
        raise ValueError(f"CMCAF must return five predictions, got {len(outputs)}.")
    stage_losses = [hybrid_saliency_loss(output, target) for output in outputs]
    total = sum(
        weight * stage_loss
        for weight, stage_loss in zip(DEEP_SUPERVISION_WEIGHTS, stage_losses)
    )
    return total, stage_losses


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def save_checkpoint(model, optimizer, epoch: int, save_dir: str, filename=None) -> str:
    os.makedirs(save_dir, exist_ok=True)
    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    filename = filename or f"CMCAF_RGBD_epoch_{epoch:03d}.pth"
    path = os.path.join(save_dir, filename)
    torch.save(
        {
            "epoch": epoch,
            "model": model_to_save.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )
    return path


def train_one_epoch(loader, model, optimizer, device, epoch: int, epochs: int) -> None:
    model.train()
    total_steps = len(loader)

    for step, (rgb, gt, depth) in enumerate(loader, start=1):
        rgb = rgb.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(rgb, depth)
        loss, stage_losses = total_cmcaf_loss(outputs, gt)
        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == total_steps:
            print(
                f"{datetime.now()}  Epoch [{epoch:03d}/{epochs:03d}]  "
                f"Step [{step:04d}/{total_steps:04d}]  "
                f"Total={loss.item():.4f}  "
                f"L1={stage_losses[0].item():.4f}  "
                f"L2={stage_losses[1].item():.4f}  "
                f"L3={stage_losses[2].item():.4f}  "
                f"L4={stage_losses[3].item():.4f}  "
                f"L5={stage_losses[4].item():.4f}"
            )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    train_loader = get_loader(
        args.rgb_root,
        args.gt_root,
        args.depth_root,
        batchsize=args.batch_size,
        trainsize=args.train_size,
    )

    model = CMCAF()
    if args.pretrained_backbone:
        model.load_pretrained_backbone(args.pretrained_backbone)
    model = model.to(device)

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=50, gamma=0.1)

    os.makedirs(args.save_dir, exist_ok=True)
    print("Start CMCAF RGB-D training")

    epoch = 0
    try:
        for epoch in range(1, args.epochs + 1):
            print(f"Epoch {epoch:03d}: lr={optimizer.param_groups[0]['lr']:.2e}")
            train_one_epoch(
                train_loader, model, optimizer, device, epoch, args.epochs
            )
            save_checkpoint(model, optimizer, epoch, args.save_dir)
            scheduler.step()
    except KeyboardInterrupt:
        if epoch > 0:
            path = save_checkpoint(
                model,
                optimizer,
                epoch,
                args.save_dir,
                filename=f"CMCAF_RGBD_epoch_{epoch:03d}_interrupt.pth",
            )
            print(f"Training interrupted; checkpoint saved to {path}")
        raise


if __name__ == "__main__":
    main()
