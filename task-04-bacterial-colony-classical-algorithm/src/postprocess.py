"""
postprocess.py
---------------
Shared post-processing utilities for turning raw model output into the
visual results used across the web app and the evaluation report:
connected-component colony-blob detection, confidence scoring, and the
box/label and labeled-mask drawing routines.

Centralizing this here means every entry point that needs it produces
IDENTICAL detections for the same image + checkpoint + threshold, instead
of maintaining several independent copies of the same logic.
"""
import cv2
import numpy as np


def find_colony_blobs(pred, probs, num_classes, min_area_fraction, kernel_size=7):
    """Find each connected colony blob per class, with a confidence score
    pulled from the model's own softmax output.

    Args:
        pred: (H, W) uint8 array of predicted class indices.
        probs: (num_classes, H, W) float array of per-class probabilities.
        num_classes: total number of classes (class 0 = background, skipped).
        min_area_fraction: blobs smaller than this fraction of the image
            area are discarded as noise.
        kernel_size: size of the morphological opening kernel used to clean
            up speckle noise before detecting blobs.

    Returns:
        List of dicts sorted by confidence (descending). Each dict has:
        class_id (int), confidence (float 0-1), bbox (x, y, w, h) in
        pixels, and centroid (cx, cy) in pixels.
    """
    h, w = pred.shape
    min_area = min_area_fraction * h * w
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    blobs = []
    for class_id in range(1, num_classes):  # class 0 is background, never boxed
        binary = (pred == class_id).astype(np.uint8)
        if binary.sum() == 0:
            continue
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        n_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for i in range(1, n_labels):  # label 0 is the background component
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            blobs.append({
                "class_id": class_id,
                "confidence": float(probs[class_id][labels_im == i].mean()),
                "bbox": (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                         int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])),
                "centroid": (float(centroids[i][0]), float(centroids[i][1])),
            })

    blobs.sort(key=lambda b: -b["confidence"])
    return blobs


def make_class_colors(id_to_name, seed=0):
    """One fixed, reproducible RGB color per class id (string keys, e.g.
    from a checkpoint's id_to_name dict). Background is always neutral gray."""
    rng = np.random.default_rng(seed)
    colors = {class_id: tuple(int(x) for x in rng.integers(80, 235, size=3)) for class_id in id_to_name}
    if "0" in colors:
        colors["0"] = (140, 140, 140)
    return colors


def rgb_to_bgr(rgb):
    return (rgb[2], rgb[1], rgb[0])


def rgb_to_hex(rgb):
    return "#%02x%02x%02x" % rgb


def draw_detection_boxes(image_bgr, blobs, id_to_name, class_colors_rgb):
    """Draw a box + class name + confidence per blob (the 'Detections' view)."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, w / 1100)
    thickness = max(2, w // 500)

    for blob in blobs:
        x, y, bw, bh = blob["bbox"]
        color_bgr = rgb_to_bgr(class_colors_rgb[str(blob["class_id"])])
        label = f"{id_to_name[str(blob['class_id'])]} {blob['confidence']:.2f}"

        cv2.rectangle(out, (x, y), (x + bw, y + bh), color_bgr, thickness)
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_y = max(y, th + baseline + 4)
        cv2.rectangle(out, (x, label_y - th - baseline - 4), (x + tw + 6, label_y), color_bgr, -1)
        cv2.putText(out, label, (x + 3, label_y - baseline - 2), font, font_scale,
                    (20, 20, 20), thickness, cv2.LINE_AA)
    return out


def draw_labeled_mask(image_bgr, pred, blobs, id_to_name, class_colors_rgb, alpha=0.55):
    """Build the full segmentation-mask blend, with a plain name label
    centered on each blob (no box, no confidence - just identifies the
    region). Labels are clamped to stay fully on-canvas and a lower-
    confidence label is skipped if it would overlap one already placed,
    so nearby labels never smear together illegibly."""
    h, w = pred.shape
    num_classes = max(int(k) for k in class_colors_rgb) + 1

    mask_color = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(num_classes):
        mask_color[pred == class_id] = rgb_to_bgr(class_colors_rgb[str(class_id)])
    blended = cv2.addWeighted(image_bgr, 1 - alpha, mask_color, alpha, 0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    mask_font_scale = max(0.5, w / 1400)
    pad_x, pad_y = 6, 4
    placed_rects = []

    def overlaps_any(rect, others):
        x1, y1, x2, y2 = rect
        return any(not (x2 <= ox1 or ox2 <= x1 or y2 <= oy1 or oy2 <= y1) for ox1, oy1, ox2, oy2 in others)

    for blob in blobs:
        class_name = id_to_name[str(blob["class_id"])]
        cx, cy = blob["centroid"]
        (mtw, mth), mbaseline = cv2.getTextSize(class_name, font, mask_font_scale, 1)
        box_w, box_h = mtw + 2 * pad_x, mth + mbaseline + 2 * pad_y
        box_x1 = max(0, min(int(round(cx - box_w / 2)), w - box_w))
        box_y1 = max(0, min(int(round(cy - box_h / 2)), h - box_h))
        box_x2, box_y2 = int(box_x1 + box_w), int(box_y1 + box_h)

        if overlaps_any((box_x1, box_y1, box_x2, box_y2), placed_rects):
            continue
        placed_rects.append((box_x1, box_y1, box_x2, box_y2))

        cv2.rectangle(blended, (box_x1, box_y1), (box_x2, box_y2), (30, 30, 30), -1)
        cv2.putText(blended, class_name, (box_x1 + pad_x, box_y2 - pad_y - mbaseline // 2),
                    font, mask_font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return blended
