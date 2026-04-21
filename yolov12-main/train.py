from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"./ultralytics\cfg\models\v12\yolov12.yaml")
    results = model.train(data=r"./Drone-detects-cars/data.yaml",
                          epochs=100,
                          batch=12,
                          workers=12,
                          imgsz=640,
                          optimizer='SGD',
                          close_mosaic=10,
                          resume=False,
                          project='new',
                          name='car',
                          single_cls=False,
                          cache=False)