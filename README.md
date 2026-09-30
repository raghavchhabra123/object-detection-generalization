# Object Detection Under Distribution Shift (YOLOv8)

How well does an object detector trained on one dataset hold up on images that look different? This project trains two YOLOv8 models on an urban traffic dataset and measures how their performance changes on out-of-distribution images.

**Team course project** by Ben Maisel, Raghav Chhabra, Anuraj Nair, Linda Lin, and Amy Wang. The full write-up is in [`Deep Learning Project Report.pdf`](Deep%20Learning%20Project%20Report.pdf) and the slides are in [`Deep Learning Project Presentation.pdf`](Deep%20Learning%20Project%20Presentation.pdf).

## Key result

| Model | Evaluation set | Images | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|---:|
| YOLOv8n (~3.0M params) | In-distribution test split | 2,980 | 0.846 | 0.639 | 0.727 | 0.433 |
| YOLOv8n | Synthetic (text-to-image) | 40 | 0.290 | 0.161 | 0.132 | 0.061 |
| YOLOv8m (~25.8M params) | In-distribution test split | 2,980 | 0.884 | 0.797 | **0.860** | 0.572 |
| YOLOv8m | Synthetic (text-to-image) | 40 | 0.175 | 0.147 | **0.153** | 0.079 |

YOLOv8m's mAP@50 drops from **0.860 to 0.153** once images leave the training distribution. The larger model wins in-distribution but does not generalize better on the synthetic set, so a strong benchmark score alone is not evidence of robustness.

Aggregate numbers are in [`evaluation_results.csv`](evaluation_results.csv); per-class numbers are in [`evaluation_results_per_class.csv`](evaluation_results_per_class.csv).

## Evaluation sets

1. **In-distribution test split:** held-out images from the same traffic dataset used for training.
2. **Synthetic set (40 images):** AI-generated street scenes, manually annotated with bounding boxes. Used for the quantitative comparison above.
3. **Real-world set (40 images):** phone-camera photos of urban traffic, manually annotated. Used for **qualitative** inspection of detections and failure cases (see the report); it is not part of the metrics table.

The 11 classes are: biker, car, pedestrian, truck, and seven traffic-light variants (generic, green, green-left, red, red-left, yellow, yellow-left).

## Repository contents

```
scripts/prepare_dataset.py         # unzip raw data and split into train/val/test (70/20/10)
scripts/train_yolo.py              # train a YOLOv8 model with Ultralytics
scripts/sanity_run.py              # quick smoke test before a full training run
dataset.yaml                       # dataset config (11 classes)
evaluation_results.csv             # aggregate metrics by model and evaluation set
evaluation_results_per_class.csv   # per-class metrics
Deep Learning Project Report.pdf   # full methodology, results, and example predictions
Deep Learning Project Presentation.pdf
requirements.txt
```

Model weights (`*.pt`), raw images, and YOLO training runs are not committed because of their size.

## Reproducing

```bash
pip install -r requirements.txt

# place the dataset zip at data.zip, then:
python scripts/prepare_dataset.py --zip data.zip --out_dir dataset

python scripts/train_yolo.py --model yolov8n.pt --data dataset.yaml --epochs 50 --name yolov8n
python scripts/train_yolo.py --model yolov8m.pt --data dataset.yaml --epochs 50 --name yolov8m
```

## Limitations

- The synthetic and real-world sets are small (40 images each), so their metrics have wide uncertainty.
- The synthetic export mixed detection and segmentation labels; bounding boxes were used for scoring.
- Results come from a single training configuration per model, without repeated seeds.
