"""
webapp/app.py
--------------
Flask web UI for the trained U-Net / DeepLabV3+ bacterial colony
segmentation model ("PetriScope"). Upload a petri-dish photo and get back:
  - a bounding-box + confidence detection view
  - a full segmentation mask, labeled per colony
  - a per-class pixel coverage breakdown

Run from the project root:
    python webapp/app.py
Then open http://127.0.0.1:5000 in your browser.
"""
import os
import sys
import uuid

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request, url_for

# src/ holds dataset.py, train.py, and postprocess.py - add it to the import
# path so this app can be run directly (python webapp/app.py) without
# installing the project as a package.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from dataset import get_eval_transforms          # noqa: E402
from train import build_model                    # noqa: E402
from postprocess import (                         # noqa: E402
    find_colony_blobs, make_class_colors, draw_detection_boxes,
    draw_labeled_mask, rgb_to_hex,
)

# ---- EDIT THIS to point at whichever trained checkpoint you want to serve ----
CHECKPOINT = os.path.join(PROJECT_ROOT, "models", "unet_resnet34", "best_model.pt")
DEFAULT_MIN_AREA_FRACTION = 0.01
# -------------------------------------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(APP_DIR, "static", "uploads")
RESULT_DIR = os.path.join(APP_DIR, "static", "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB max upload

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[app] loading checkpoint '{CHECKPOINT}' on {device} ...")
# weights_only=False: this checkpoint is produced by our own train.py (trusted
# source) and stores plain-Python metadata alongside tensors.
checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
model = build_model(checkpoint["arch"], checkpoint["encoder"], checkpoint["num_classes"], pretrained=False)
model.load_state_dict(checkpoint["model_state"])
model.to(device).eval()

NET_SIZE = checkpoint["net_size"]
ID_TO_NAME = checkpoint["id_to_name"]
NUM_CLASSES = checkpoint["num_classes"]
CLASS_COLORS_RGB = make_class_colors(ID_TO_NAME)
print(f"[app] ready - {checkpoint['arch']}/{checkpoint['encoder']}, {NUM_CLASSES} classes, "
      f"val mIoU {checkpoint['val_mean_iou']:.4f} (epoch {checkpoint['epoch']})")


def run_inference(image_path, min_area_fraction):
    """Run the model on one image and build every artifact the UI needs:
    the annotated detections image, the labeled segmentation mask, the
    detections list, and the per-class pixel coverage breakdown."""
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not read that image file.")
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = get_eval_transforms(NET_SIZE)(image=rgb)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs_small = F.softmax(logits, dim=1)
        # Upsample the PROBABILITIES (not just the class index) back to
        # native size - bilinear is correct here, this is a continuous
        # confidence map, not a class-index label map.
        probs = F.interpolate(probs_small, size=(h, w), mode="bilinear", align_corners=False)
        probs = probs.squeeze(0).cpu().numpy()  # (num_classes, H, W)
    pred = probs.argmax(axis=0).astype(np.uint8)

    blobs = find_colony_blobs(pred, probs, NUM_CLASSES, min_area_fraction)
    annotated = draw_detection_boxes(bgr, blobs, ID_TO_NAME, CLASS_COLORS_RGB)
    labeled_mask = draw_labeled_mask(bgr, pred, blobs, ID_TO_NAME, CLASS_COLORS_RGB)

    detections = [{
        "class": ID_TO_NAME[str(b["class_id"])],
        "confidence": round(b["confidence"], 4),
        "bbox": list(b["bbox"]),
        "color": rgb_to_hex(CLASS_COLORS_RGB[str(b["class_id"])]),
    } for b in blobs]

    total_px = pred.size
    coverage = sorted((
        {
            "class": ID_TO_NAME[str(c)],
            "pct": round(100.0 * int((pred == c).sum()) / total_px, 2),
            "color": rgb_to_hex(CLASS_COLORS_RGB[str(c)]),
        }
        for c in range(NUM_CLASSES)
    ), key=lambda d: -d["pct"])

    return annotated, labeled_mask, detections, coverage


@app.route("/")
def index():
    model_info = {
        "arch": checkpoint["arch"],
        "encoder": checkpoint["encoder"],
        "num_classes": NUM_CLASSES,
        "epoch": checkpoint["epoch"],
        "val_miou": round(float(checkpoint["val_mean_iou"]), 4),
        "classes": [ID_TO_NAME[str(c)] for c in range(NUM_CLASSES)],
    }
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "No image was uploaded."}), 400

    file = request.files["image"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type '{ext}'. Use JPG, PNG, or BMP."}), 400

    try:
        min_area_fraction = float(request.form.get("min_area", DEFAULT_MIN_AREA_FRACTION))
    except ValueError:
        min_area_fraction = DEFAULT_MIN_AREA_FRACTION

    uid = uuid.uuid4().hex[:10]
    upload_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
    file.save(upload_path)

    try:
        annotated, labeled_mask, detections, coverage = run_inference(upload_path, min_area_fraction)
    except Exception as exc:
        return jsonify({"error": f"Inference failed: {exc}"}), 500

    annotated_name = f"{uid}_annotated.jpg"
    mask_name = f"{uid}_mask.jpg"
    cv2.imwrite(os.path.join(RESULT_DIR, annotated_name), annotated)
    cv2.imwrite(os.path.join(RESULT_DIR, mask_name), labeled_mask)

    return jsonify({
        "annotated_url": url_for("static", filename=f"results/{annotated_name}"),
        "mask_url": url_for("static", filename=f"results/{mask_name}"),
        "detections": detections,
        "coverage": coverage,
    })


if __name__ == "__main__":
    # debug=True is handy while you're editing the HTML/CSS/JS (auto-reloads on
    # save), but it also reloads this whole file - including the model - in a
    # background watcher process, so startup briefly loads the checkpoint twice.
    # Leave it False for normal day-to-day use.
    app.run(debug=False)
