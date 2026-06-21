# Object Detection Generalization Study
### Overview

This project evaluates the generalization performance of YOLOv8 object detection models across multiple image domains. Two models, YOLOv8n and YOLOv8m, were trained on an urban traffic dataset and evaluated on three different datasets:

- Dataset Test Split – images from the same distribution as training data

- Synthetic Dataset – AI-generated street scenes

- Real-World Photos – phone camera images captured manually

The goal is to measure how well object detection models trained on a standard dataset perform when applied to images outside the training distribution.

### Models Evaluated
Model	Parameters
YOLOv8n	~3.0M
YOLOv8m	~25.8M

Both models were trained and evaluated using the Ultralytics YOLOv8 framework.

### Object Classes

The dataset contains 11 traffic-related object classes:

- biker

- car

- pedestrian

- trafficLight

- trafficLight-Green

- trafficLight-GreenLeft

- trafficLight-Red

- trafficLight-RedLeft

- trafficLight-Yellow

- trafficLight-YellowLeft

- truck

### Results Summary

| Model   | Dataset   | Precision | Recall | mAP50 | mAP50-95 |
| ------- | --------- | --------- | ------ | ----- | -------- |
| YOLOv8n | Test      | 0.846     | 0.639  | 0.727 | 0.433    |
| YOLOv8n | Synthetic | 0.290     | 0.161  | 0.132 | 0.061    |
| YOLOv8m | Test      | 0.884     | 0.797  | 0.860 | 0.572    |
| YOLOv8m | Synthetic | 0.175     | 0.147  | 0.153 | 0.079    |


The models perform well on the dataset test split but show significant performance degradation on synthetic images, highlighting the impact of domain shift.

### Repo Structure
```bash
scripts/                 # training and evaluation scripts
runs/detect/             # YOLO training results and prediction outputs
evaluation_results.csv   # aggregated evaluation metrics
evaluation_results_per_class.csv
dataset.yaml             # dataset configuration
requirements.txt         # Python dependencies
*.pt                     # trained model weights
```

### Requirements
```bash
pip install -r requirements.txt
```

### Key Takeaway
High accuracy on a benchmark dataset does not guarantee robust performance in new environments. This project demonstrates how object detection models can struggle when applied to images outside the training distribution.

