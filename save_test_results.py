"""
save_test_results.py
====================
Runs helmet detection on all test images and produces:
  1. A detailed TXT report  → test_results/detection_report.txt
  2. A CSV summary          → test_results/detection_summary.csv
  3. Annotated images       → test_results/predict/
  4. Flagged images (no helmet riders) copied to → test_results/no_helmet_flagged/

Run from inside "Bike Helmet Detection System\" folder:
    python save_test_results.py
"""

import os
import csv
import shutil
import datetime
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "Model", "best.pt")
SOURCE_PATH = r"D:\Bike_Helmett\Helmet_Detection_DataSet\test\images"
OUTPUT_DIR  = r"D:\Bike_Helmett\Helmet_Detection_DataSet\test_results"

REPORT_TXT  = os.path.join(OUTPUT_DIR, "detection_report.txt")
REPORT_CSV  = os.path.join(OUTPUT_DIR, "detection_summary.csv")
FLAGGED_DIR = os.path.join(OUTPUT_DIR, "no_helmet_flagged")

# ── Sanity checks ──────────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not os.path.exists(SOURCE_PATH):
    raise FileNotFoundError(f"Source images folder not found: {SOURCE_PATH}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FLAGGED_DIR, exist_ok=True)

# ── Load model ─────────────────────────────────────────────────────────────────
print(f"[INFO] Loading model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
class_names = model.names
print(f"[INFO] Classes: {class_names}\n")

# ── Run detection ──────────────────────────────────────────────────────────────
print(f"[INFO] Running detection on all images in:\n       {SOURCE_PATH}\n")
results = model.predict(
    source=SOURCE_PATH,
    conf=0.5,
    save=True,
    save_txt=True,
    project=OUTPUT_DIR,
    name="predict",
    exist_ok=True,
)

# ── Build report ───────────────────────────────────────────────────────────────
timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
separator = "=" * 70

total_images         = 0
total_with_helmet    = 0
total_without_helmet = 0
flagged_images       = []

# Prepare CSV rows
csv_rows = [["Image", "Total Detections", "With Helmet", "Without Helmet", "Labels Detail"]]

report_lines = [
    separator,
    "  BIKE HELMET DETECTION  –  TEST RESULTS REPORT",
    f"  Generated : {timestamp}",
    f"  Model     : {MODEL_PATH}",
    f"  Source    : {SOURCE_PATH}",
    separator,
    "",
]

for r in results:
    total_images += 1
    img_name     = os.path.basename(r.path)
    img_source   = r.path

    with_helmet    = 0
    without_helmet = 0
    label_details  = []

    if r.boxes is not None and len(r.boxes):
        for box in r.boxes:
            cls   = int(box.cls[0])
            conf  = float(box.conf[0])
            label = class_names[cls]
            label_details.append(f"{label}({conf:.2f})")

            if "without" in label.lower() or "no" in label.lower():
                without_helmet += 1
            else:
                with_helmet += 1

    total_with_helmet    += with_helmet
    total_without_helmet += without_helmet

    flag = "⚠ NO-HELMET" if without_helmet > 0 else "✔ OK"

    # Per-image report block
    report_lines.append(f"  Image : {img_name}")
    report_lines.append(f"  Status: {flag}")
    report_lines.append(f"  Detections → With Helmet: {with_helmet}  |  Without Helmet: {without_helmet}")
    if label_details:
        report_lines.append(f"  Labels: {', '.join(label_details)}")
    else:
        report_lines.append("  Labels: (no detections above threshold)")
    report_lines.append("")

    # CSV row
    csv_rows.append([
        img_name,
        with_helmet + without_helmet,
        with_helmet,
        without_helmet,
        "; ".join(label_details) if label_details else "none",
    ])

    # Copy flagged image
    if without_helmet > 0:
        flagged_images.append(img_name)
        dst = os.path.join(FLAGGED_DIR, img_name)
        if os.path.exists(img_source):
            shutil.copy2(img_source, dst)

# ── Grand summary block ────────────────────────────────────────────────────────
report_lines += [
    separator,
    "  SUMMARY",
    separator,
    f"  Total images processed      : {total_images}",
    f"  Total 'With Helmet'   detections : {total_with_helmet}",
    f"  Total 'Without Helmet' detections: {total_without_helmet}",
    f"  Images flagged (no helmet)  : {len(flagged_images)}",
    "",
    "  Flagged image list:",
]
for name in flagged_images:
    report_lines.append(f"    - {name}")

report_lines += [
    "",
    f"  Annotated images saved to   : {os.path.join(OUTPUT_DIR, 'predict')}",
    f"  Flagged images copied to    : {FLAGGED_DIR}",
    f"  Detailed report (TXT)       : {REPORT_TXT}",
    f"  Summary CSV                 : {REPORT_CSV}",
    separator,
]

# ── Write TXT report ───────────────────────────────────────────────────────────
with open(REPORT_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print(f"[INFO] TXT report saved: {REPORT_TXT}")

# ── Write CSV report ───────────────────────────────────────────────────────────
with open(REPORT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerows(csv_rows)
print(f"[INFO] CSV report saved: {REPORT_CSV}")

# ── Console summary ────────────────────────────────────────────────────────────
print("\n" + separator)
print("  DETECTION COMPLETE")
print(separator)
print(f"  Images processed      : {total_images}")
print(f"  With Helmet           : {total_with_helmet}")
print(f"  Without Helmet        : {total_without_helmet}")
print(f"  Flagged (no helmet)   : {len(flagged_images)}")
print(f"  Annotated saved to    : {os.path.join(OUTPUT_DIR, 'predict')}")
print(f"  Flagged saved to      : {FLAGGED_DIR}")
print(f"  Report (TXT)          : {REPORT_TXT}")
print(f"  Report (CSV)          : {REPORT_CSV}")
print(separator)
