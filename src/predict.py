
"""
YOLOv8-OBB Prediction Pipeline

Performs general aerial-image object detection
and saves annotated prediction images.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def predict_image(weights, source, output, confidence):

    weights = Path(weights)
    source = Path(source)
    output = Path(output)

    if not weights.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights}"
        )

    if not source.exists():
        raise FileNotFoundError(
            f"Input image not found: {source}"
        )

    output.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))

    if model.task != "obb":
        raise ValueError("Expected an OBB model.")

    print("Running aerial-image prediction...")
    print("Input:", source)

    results = model.predict(
        source=str(source),
        conf=confidence,
        save=True,
        project=str(output),
        name="predictions",
        exist_ok=True
    )

    for result in results:

        count = (
            len(result.obb)
            if result.obb is not None
            else 0
        )

        print("\nPrediction completed!")
        print("Detected objects:", count)

        if result.obb is not None:
            for class_id, score in zip(
                result.obb.cls.cpu().tolist(),
                result.obb.conf.cpu().tolist()
            ):
                class_name = model.names[int(class_id)]

                print(
                    f"{class_name}: {score:.3f}"
                )

    print("\nPrediction outputs saved to:", output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        required=True
    )

    parser.add_argument(
        "--source",
        required=True
    )

    parser.add_argument(
        "--output",
        default="results/predictions"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25
    )

    args = parser.parse_args()

    predict_image(
        args.weights,
        args.source,
        args.output,
        args.conf
    )
