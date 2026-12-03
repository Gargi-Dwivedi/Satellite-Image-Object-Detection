
"""
Model Evaluation Pipeline
YOLOv8 Oriented Bounding Box Detection

Evaluates a trained model on a held-out
general aerial-image validation dataset.
"""

import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


def evaluate_model(weights, data, output):

    weights = Path(weights)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    if not weights.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {weights}"
        )

    model = YOLO(str(weights))

    if model.task != "obb":
        raise ValueError("Expected an OBB model.")

    print("Starting model evaluation...")
    print("Model:", weights)
    print("Dataset:", data)

    metrics = model.val(
        data=data,
        plots=True,
        save_json=True
    )

    results = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map)
    }

    results_df = pd.DataFrame([results])

    results_df.to_csv(
        output / "evaluation_metrics.csv",
        index=False
    )

    print("\nEVALUATION RESULTS")
    print("=" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nMetrics saved to:", output)

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        required=True
    )

    parser.add_argument(
        "--data",
        required=True
    )

    parser.add_argument(
        "--output",
        default="results/metrics"
    )

    args = parser.parse_args()

    evaluate_model(
        args.weights,
        args.data,
        args.output
    )
