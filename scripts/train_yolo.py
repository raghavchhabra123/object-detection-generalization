import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt", help="e.g. yolov8n.pt or yolov8m.pt")
    parser.add_argument("--data", default="dataset.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=int, default=0)  # use with CUDA_VISIBLE_DEVICES
    parser.add_argument("--name", default="run")
    parser.add_argument("--resume", action="store_true", help="resume from last checkpoint in this run")
    args = parser.parse_args()

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        exist_ok=False,
        verbose=False,
        save=True,   # ensures weights are saved
        plots=True,  # saves curves/plots for your writeup
        resume=args.resume,
    )


if __name__ == "__main__":
    main()