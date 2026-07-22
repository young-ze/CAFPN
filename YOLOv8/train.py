from ultralytics import YOLO

model = YOLO("yolov8n-cafpn.yaml")  # nano; use yolov8s-cafpn.yaml for s version
model.train(
    data="VOC.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device="0",
    pretrained=True,
)
