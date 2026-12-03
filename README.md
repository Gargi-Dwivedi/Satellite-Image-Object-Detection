
# Satellite Image Object Detection

An object detection project using YOLOv8 Oriented Bounding Boxes (OBB)
to identify and localize objects in high-resolution satellite imagery.

## Project Overview

This project explores deep-learning-based object detection in satellite
images using the DOTA8 dataset and the Ultralytics YOLOv8 OBB architecture.

The objective is to detect, classify and localize objects using oriented
bounding boxes, which are particularly useful for aerial imagery where
objects may appear at different angles.

## Technology Stack

- Python
- PyTorch
- YOLOv8 OBB
- Ultralytics
- OpenCV
- Pandas
- Matplotlib
- Google Colab

## Dataset

The project uses DOTA8, containing 15 object categories:

1. Plane
2. Ship
3. Storage tank
4. Baseball diamond
5. Tennis court
6. Basketball court
7. Ground track field
8. Harbor
9. Bridge
10. Large vehicle
11. Small vehicle
12. Helicopter
13. Roundabout
14. Soccer ball field
15. Swimming pool

Dataset images and annotations are not included in this repository.

## Model Training

- Architecture: YOLOv8n-OBB
- Task: Oriented object detection
- Training epochs completed: 6
- Best recorded epoch: 1
- Hardware: NVIDIA Tesla T4 GPU

### Recorded Validation Results

| Metric | Result |
|---|---:|
| Precision | 0.892 |
| Recall | 0.993 |
| mAP@0.50 | 0.983 |
| mAP@0.50:0.95 | 0.803 |

Note: These metrics were obtained from a very small validation
split (4 images and 8 instances). They should not be interpreted
as evidence of generalization to larger datasets.

## Prediction Experiment

The trained model was tested on an independently uploaded
satellite image depicting an airport.

| Metric | Result |
|---|---:|
| Total detections | 14 |
| Detected class | Plane |
| Average confidence | 0.8114 |
| Maximum confidence | 0.8794 |
| Minimum confidence | 0.2611 |

### Sample Detection Output

![Satellite Image Detection](results/predictions/airport_annotated.jpg)

The annotated prediction is available at:

`results/predictions/airport_annotated.jpg`

Detection records:

`results/predictions/airport_detection_summary.csv`

## Repository Structure

```text
Satellite-Image-Object-Detection/
│
├── configs/
├── data/
│   └── README.md
├── models/
│   └── best.pt
├── notebooks/
│   └── Satellite_Object_Detection.ipynb
├── results/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```
