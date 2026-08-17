"""
simple_predict.py
------------------
Minimal load-and-run script, same idea as:

    from ultralytics import YOLO
    model = YOLO('best.pt')
    results = model('B2.jpg')
    results[0].show()
    results[0].save('output_B1.jpg')

Produces a clean box + class name + confidence overlay (like YOLO's default
plot), instead of a full-image color wash. Confidence is the model's real
average softmax probability over each detected blob - not a placeholder.

Just edit the paths/knobs below and run (from the project root):
    python scripts/simple_predict.py
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# dataset.py and train.py live in src/ - add it to the import path so this
# script works when run directly (python scripts/simple_predict.py).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from dataset import get_eval_transforms   # noqa: E402
from train import build_model             # noqa: E402

# ---- EDIT THESE ----
CHECKPOINT = "models/unet_resnet34/best_model.pt"
IMAGE_PATH = "B1.jpg"
MIN_AREA_FRACTION = 0.01   # ignore blobs smaller than 1% of the image area (noise)
# ---------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load YOUR trained model
ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
model = build_model(ckpt["arch"], ckpt["encoder"], ckpt["num_classes"], pretrained=False)
model.load_state_dict(ckpt["model_state"])
model.to(device).eval()
net_size = ckpt["net_size"]
id_to_name = ckpt["id_to_name"]  # e.g. {"0": "background", "1": "Enterobacter aerogenes", ...}
print(f"Loaded {ckpt['arch']}/{ckpt['encoder']}, classes: {id_to_name}")

# a fixed color per class so re-running gives the same colors every time
rng = np.random.default_rng(0)
box_colors = {c: tuple(int(x) for x in rng.integers(80, 255, size=3)) for c in id_to_name}

# Run on IMAGE_PATH
bgr = cv2.imread(IMAGE_PATH)
if bgr is None:
    raise FileNotFoundError(f"Could not read {IMAGE_PATH} - check the path/filename.")
h, w = bgr.shape[:2]
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
tensor = get_eval_transforms(net_size)(image=rgb)["image"].unsqueeze(0).to(device)

with torch.no_grad():
    logits = model(tensor)
    probs_small = F.softmax(logits, dim=1)
    # upsample probabilities (not just the final class index) back to the
    # photo's native size - bilinear here is correct, this is a continuous
    # probability map, not a class-index mask.
    probs = F.interpolate(probs_small, size=(h, w), mode="bilinear", align_corners=False)
    probs = probs.squeeze(0).cpu().numpy()          # (num_classes, H, W)
pred = probs.argmax(axis=0).astype(np.uint8)         # (H, W)

# ---- draw boxes + labels + confidence, YOLO-style ----
out = bgr.copy()
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = max(0.6, w / 1100)
thickness = max(2, w // 500)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
min_area = MIN_AREA_FRACTION * h * w

for c in range(1, ckpt["num_classes"]):  # skip background (0) - no box needed for "not a colony"
    binary = (pred == c).astype(np.uint8)
    if binary.sum() == 0:
        continue
    # clean up speckle noise before drawing boxes, or you get dozens of tiny
    # 2-3px boxes from scattered misclassified pixels
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    n_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    for i in range(1, n_labels):  # label 0 is the background component, skip it
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        confidence = float(probs[c][labels_im == i].mean())  # real avg softmax prob for this blob

        color = box_colors[str(c)]
        label = f"{id_to_name[str(c)]} {confidence:.2f}"
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thickness)
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_y = max(y, th + baseline + 4)
        cv2.rectangle(out, (x, label_y - th - baseline - 4), (x + tw + 6, label_y), color, -1)
        cv2.putText(out, label, (x + 3, label_y - baseline - 2), font, font_scale,
                    (20, 20, 20), thickness, cv2.LINE_AA)

out_path = os.path.join(os.path.dirname(IMAGE_PATH), "output_" + os.path.basename(IMAGE_PATH))
ok = cv2.imwrite(out_path, out)
if not ok:
    raise IOError(f"Failed to write {out_path} - check the folder exists and is writable.")
print(f"Saved result to {out_path}")

os.startfile(out_path)   # opens the saved image in your default Windows photo viewer
