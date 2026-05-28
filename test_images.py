import torch
from ultralytics import YOLO
import cv2
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "Model", "best.pt")
SOURCE_PATH = r"D:\Bike_Helmett\Helmet_Detection_DataSet\test\images"
OUTPUT_DIR  = r"D:\Bike_Helmett\Helmet_Detection_DataSet\test_results"

# ── Sanity checks ──────────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

if not os.path.exists(SOURCE_PATH):
    raise FileNotFoundError(f"Source images folder not found at: {SOURCE_PATH}")

# ── Load model ─────────────────────────────────────────────────────────────────
print(f"Loading model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print(f"Model classes: {model.names}\n")

# ── Run prediction ─────────────────────────────────────────────────────────────
print(f"Running detection on: {SOURCE_PATH}")
results = model.predict(
    source=SOURCE_PATH,
    conf=0.5,
    save=True,              # save annotated images
    save_txt=True,          # save label .txt files alongside images
    project=OUTPUT_DIR,
    name="predict",
    exist_ok=True,          # don't crash if folder already exists
)

# ── Console summary ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  DETECTION RESULTS SUMMARY")
print("=" * 60)

total_with_helmet    = 0
total_without_helmet = 0
images_no_helmet     = []

for r in results:
    img_name = os.path.basename(r.path)
    has_no_helmet = False

    if r.boxes is not None and len(r.boxes):
        for box in r.boxes:
            cls   = int(box.cls[0])
            conf  = float(box.conf[0])
            label = model.names[cls]
            if "without" in label.lower() or "no" in label.lower():
                total_without_helmet += 1
                has_no_helmet = True
            else:
                total_with_helmet += 1
        if has_no_helmet:
            images_no_helmet.append(img_name)
    else:
        print(f"  [{img_name}] → No detections")

print(f"\n  ✔  With Helmet detections   : {total_with_helmet}")
print(f"  ✗  Without Helmet detections: {total_without_helmet}")
print(f"\n  Images with NO helmet ({len(images_no_helmet)}):")
for name in images_no_helmet:
    print(f"     - {name}")

saved_folder = os.path.join(OUTPUT_DIR, "predict")
print(f"\n  Annotated images saved to: {saved_folder}")
print("=" * 60)
print("Detection completed successfully!")