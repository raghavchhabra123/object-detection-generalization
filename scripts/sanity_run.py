from ultralytics import YOLO

def main():

    model = YOLO("yolov8n.pt")  # pretrained small model

    model.train(
        data="dataset.yaml",  # just train 1 epoch to see if pipeline is working correctly
        epochs=1,
        imgsz=640,
        batch=16,
        device=0
    )


if __name__ == "__main__":
    main()