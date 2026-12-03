
"""
YOLOv8 Oriented Bounding Box Training Pipeline

Purpose:
    Train and fine-tune a YOLOv8-OBB model on a
    general aerial-image detection dataset.

Note:
    The DOTA8 experiment is a preliminary pipeline test.
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def train_model(args):

    # Check device availability
    device = args.device

    if device == "0" and not torch.cuda.is_available():
        print("CUDA unavailable. Switching to CPU.")
        device = "cpu"

    print("=" * 50)
    print("AERIAL IMAGE OBJECT DETECTION")
    print("=" * 50)

    print("Dataset:", args.data)
    print("Model:", args.model)
    print("Epochs:", args.epochs)
    print("Image size:", args.imgsz)
    print("Device:", device)

    # Load pretrained OBB model
    model = YOLO(args.model)

    print("\nModel task:", model.task)

    if model.task != "obb":
        raise ValueError("An OBB model checkpoint is required.")

    # Train model
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=args.output,
        name=args.name,
        plots=True,
        patience=args.patience
    )

    print("\nTraining completed!")

    print("Results directory:", args.output / args.name)

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="YOLOv8-OBB training pipeline"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="dota8.yaml"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n-obb.pt"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--device",
        type=str,
        default="0"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/runs")
    )

    parser.add_argument(
        "--name",
        type=str,
        default="dota8_experiment"
    )

    args = parser.parse_args()

    train_model(args)
