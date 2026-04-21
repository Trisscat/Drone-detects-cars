from ultralytics import YOLO

if __name__ == '__main__':

    # Load a model
    model = YOLO(model=r"./weights/best.pt")
    model.predict(source=r"./test/images",
                  save=True,
                  project=r"./test/new",
                  )
