from ultralytics import YOLO

model =YOLO('Model/best.pt')
print("Model loaded successfully.")
print(f"\nModel: {model.model_name}")
print(f"Classes: {model.names}")
print(f"Number of classes: {len(model.names)}")

print("\n Model is ready for testing.")
