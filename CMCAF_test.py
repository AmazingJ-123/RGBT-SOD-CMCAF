"""Inference with CMCAF on an RGB-T salient-object-detection dataset."""

from __future__ import annotations

import argparse
import os

import cv2
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from data import Test_dataset, Test_dataset2
from models.CMCAF import CMCAF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CMCAF RGB-T inference")
    parser.add_argument("--test-path", required=True, help="Dataset root")
    parser.add_argument("--checkpoint", required=True, help="CMCAF checkpoint")
    parser.add_argument("--save-path", required=True, help="Prediction directory")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--test-size", type=int, default=384)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--loader",
        choices=("standard", "alt"),
        default="standard",
        help="Use Test_dataset or Test_dataset2 from the original data pipeline.",
    )
    parser.add_argument("--rgb-dir", default="RGB")
    parser.add_argument("--gt-dir", default="GT")
    parser.add_argument("--thermal-dir", default="T")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_checkpoint(model: CMCAF, checkpoint_path: str, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Allow checkpoints that were saved from nn.DataParallel.
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)


def save_saliency_map(logits: Tensor, filename: str, save_dir: str) -> None:
    saliency = torch.sigmoid(logits.detach()).squeeze().cpu()
    minimum = saliency.min()
    maximum = saliency.max()
    saliency = (saliency - minimum) / (maximum - minimum + 1e-8)
    image = (saliency * 255.0).round().clamp(0, 255).to(torch.uint8).numpy()

    output_path = os.path.join(save_dir, filename)
    if not cv2.imwrite(output_path, image):
        raise IOError(f"Failed to write prediction: {output_path}")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    os.makedirs(args.save_path, exist_ok=True)

    rgb_root = os.path.join(args.test_path, args.rgb_dir)
    gt_root = os.path.join(args.test_path, args.gt_dir)
    thermal_root = os.path.join(args.test_path, args.thermal_dir)

    dataset_class = Test_dataset if args.loader == "standard" else Test_dataset2
    dataset = dataset_class(rgb_root, gt_root, thermal_root, args.test_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = CMCAF().to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    with torch.inference_mode():
        for batch_index, (rgb, _, thermal, names) in enumerate(loader):
            rgb = rgb.to(device, non_blocking=True)
            thermal = thermal.to(device, non_blocking=True)

            p_final, _, _, _, _ = model(rgb, thermal)
            for logits, filename in zip(p_final, names):
                save_saliency_map(logits, filename, args.save_path)

            print(f"Batch {batch_index + 1:04d}/{len(loader):04d}")

    print(f"Predictions saved to: {args.save_path}")


if __name__ == "__main__":
    main()
