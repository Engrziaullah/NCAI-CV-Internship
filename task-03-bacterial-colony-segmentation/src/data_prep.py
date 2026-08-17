"""
data_prep.py
------------
Audits a Roboflow "PNG Mask Semantic Segmentation" export, fixes size
inconsistencies between images and masks, computes class-pixel statistics
and class weights, and writes a clean manifest that the rest of the
pipeline (dataset.py, train.py, evaluate.py) reads from.

Expected input layout (this is exactly what Roboflow's export gives you):

    data_root/
        train/
            xxx.jpg
            xxx_mask.png
            _classes.csv
        valid/
            ...
        test/
            ...

Usage (run from the project root):
    python src/data_prep.py \
        --data_root data/raw \
        --output_dir data/processed \
        --target_size 432 \
        --merge_absent_classes

Note: manifest.csv stores the image/mask paths it was run with, which are
OS-specific (backslashes on Windows). If you move the project to a new
machine or a new folder, rerun this script rather than copying
data/processed/ across - it takes seconds and guarantees paths that
actually resolve.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import pandas as pd

SPLITS = ["train", "valid", "test"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True,
                    help="Path to the unzipped Roboflow export (contains train/valid/test).")
    p.add_argument("--output_dir", required=True,
                    help="Where to write the cleaned dataset + manifest + stats.")
    p.add_argument("--target_size", type=int, default=432,
                    help="Square size all images/masks are resized to for consistency. "
                         "Roboflow exported this dataset at 432x432; keep this unless you "
                         "know your source images differ.")
    p.add_argument("--merge_absent_classes", action="store_true",
                    help="If set, any class with zero labeled pixels in the TRAIN split is "
                         "merged into 'background' and the class list is renumbered "
                         "contiguously. Recommended once you've confirmed those classes "
                         "really have no examples in this export.")
    return p.parse_args()


def find_pairs(split_dir):
    """Return list of (image_path, mask_path) for one split directory."""
    files = os.listdir(split_dir)
    mask_files = sorted(f for f in files if f.endswith("_mask.png"))
    pairs = []
    for m in mask_files:
        stem = m[: -len("_mask.png")]
        # Roboflow image extension is normally .jpg but guard against .png/.jpeg too
        img_candidates = [stem + ext for ext in (".jpg", ".jpeg", ".png")]
        img_name = next((c for c in img_candidates if c in files), None)
        if img_name is None:
            print(f"  [WARN] no image found for mask {m}, skipping")
            continue
        pairs.append((os.path.join(split_dir, img_name), os.path.join(split_dir, m)))
    return pairs


def load_classes_csv(path):
    classes = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header: "Pixel Value, Class"
        for row in reader:
            if not row:
                continue
            idx = int(row[0].strip())
            name = row[1].strip()
            classes[idx] = name
    return classes


def main():
    args = parse_args()
    data_root = args.data_root
    out_root = args.output_dir
    T = args.target_size

    # ---- 1. Load and cross-check class definitions -----------------------
    class_maps = {}
    for split in SPLITS:
        csv_path = os.path.join(data_root, split, "_classes.csv")
        if os.path.exists(csv_path):
            class_maps[split] = load_classes_csv(csv_path)
    if not class_maps:
        sys.exit("No _classes.csv found in any split - is --data_root correct?")

    reference = next(iter(class_maps.values()))
    for split, cmap in class_maps.items():
        if cmap != reference:
            print(f"  [WARN] class map in '{split}' differs from other splits: {cmap}")
    classes = reference  # {pixel_value: class_name}
    num_classes = max(classes.keys()) + 1
    print("Classes found (from _classes.csv):")
    for i in range(num_classes):
        print(f"  {i}: {classes.get(i, '<undefined>')}")

    # ---- 2. Discover pairs, fix size mismatches, copy into output_dir ----
    manifest_rows = []
    pixel_counts = Counter()          # across TRAIN split only -> drives class weights
    images_with_class = defaultdict(lambda: defaultdict(set))  # split -> class -> set(image_id)
    resized_flags = []

    for split in SPLITS:
        split_dir = os.path.join(data_root, split)
        if not os.path.isdir(split_dir):
            continue
        pairs = find_pairs(split_dir)
        print(f"\n[{split}] {len(pairs)} image/mask pairs found")

        out_img_dir = os.path.join(out_root, split, "images")
        out_mask_dir = os.path.join(out_root, split, "masks")
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_mask_dir, exist_ok=True)

        for img_path, mask_path in pairs:
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if img is None or mask is None:
                print(f"  [WARN] could not read {img_path} / {mask_path}, skipping")
                continue
            if mask.ndim == 3:  # occasionally exported as 3-channel with duplicated values
                mask = mask[:, :, 0]

            needs_resize = (img.shape[0] != T or img.shape[1] != T or
                             mask.shape[0] != T or mask.shape[1] != T)
            if needs_resize:
                resized_flags.append(os.path.basename(img_path))
                img = cv2.resize(img, (T, T), interpolation=cv2.INTER_LINEAR)
                # NEAREST is mandatory for masks - any other interpolation invents
                # fractional / blended class indices along colony boundaries.
                mask = cv2.resize(mask, (T, T), interpolation=cv2.INTER_NEAREST)

            fname = os.path.basename(img_path)
            stem = os.path.splitext(fname)[0]
            out_img_path = os.path.join(out_img_dir, stem + ".jpg")
            out_mask_path = os.path.join(out_mask_dir, stem + "_mask.png")
            cv2.imwrite(out_img_path, img)
            cv2.imwrite(out_mask_path, mask)

            manifest_rows.append({"split": split, "image": out_img_path, "mask": out_mask_path})

            uniq, counts = np.unique(mask, return_counts=True)
            for u, c in zip(uniq, counts):
                u = int(u)
                if split == "train":
                    pixel_counts[u] += int(c)
                images_with_class[split][u].add(stem)

    if resized_flags:
        print(f"\n[INFO] resized {len(resized_flags)} image/mask pair(s) to {T}x{T} "
              f"to match the rest of the dataset, e.g.: {resized_flags[:5]}")

    # ---- 3. Class balance report (train split) ----------------------------
    total_train_pixels = sum(pixel_counts.values())
    print("\n=== Class pixel distribution (TRAIN split) ===")
    print(f"{'class':30s} {'pixel %':>10s} {'# train images':>15s}")
    absent_classes = []
    for i in range(num_classes):
        pct = 100.0 * pixel_counts.get(i, 0) / total_train_pixels if total_train_pixels else 0.0
        n_imgs = len(images_with_class["train"].get(i, set()))
        name = classes.get(i, f"class_{i}")
        print(f"{name:30s} {pct:10.3f} {n_imgs:15d}")
        if pixel_counts.get(i, 0) == 0:
            absent_classes.append(i)

    if absent_classes:
        names = [classes.get(i, str(i)) for i in absent_classes]
        print(f"\n[WARNING] These classes have ZERO labeled pixels anywhere in the "
              f"TRAIN split: {names}")
        print("  Training an 8-way head against classes with no positive examples wastes "
              "capacity and their IoU/Dice will be undefined at evaluation time. Either:")
        print("  (a) re-check your Roboflow export/annotations - these species may exist "
              "in unexported images, or")
        print("  (b) rerun this script with --merge_absent_classes to fold them into "
              "'background' and shrink the output head to the classes that actually occur.")

    # ---- 4. Class weights (inverse frequency, mean-normalized) ------------
    freqs = np.array([pixel_counts.get(i, 0) for i in range(num_classes)], dtype=np.float64)
    weights = np.zeros(num_classes, dtype=np.float64)
    nonzero = freqs > 0
    inv = np.zeros(num_classes, dtype=np.float64)
    inv[nonzero] = 1.0 / freqs[nonzero]
    if inv[nonzero].size:
        inv[nonzero] = inv[nonzero] / inv[nonzero].mean()  # mean-normalize to ~1.0
    weights[nonzero] = inv[nonzero]
    weights[~nonzero] = 0.0  # never occurs in train -> contributes no gradient anyway

    # ---- 5. Optionally merge absent classes into background --------------
    final_classes = dict(classes)
    remap = {i: i for i in range(num_classes)}
    if args.merge_absent_classes and absent_classes:
        print("\n[INFO] --merge_absent_classes set: folding absent classes into background "
              "and renumbering.")
        keep = [i for i in range(num_classes) if i not in absent_classes or i == 0]
        keep = sorted(set(keep) | {0})
        remap = {old: 0 for old in absent_classes}
        new_idx = 0
        for old in range(num_classes):
            if old in absent_classes:
                continue
            remap[old] = new_idx
            new_idx += 1
        final_classes = {remap[old]: classes[old] for old in range(num_classes) if old not in absent_classes}
        num_classes_new = new_idx

        # rewrite masks on disk with the remapped indices
        lut = np.zeros(256, dtype=np.uint8)
        for old, new in remap.items():
            lut[old] = new
        for row in manifest_rows:
            m = cv2.imread(row["mask"], cv2.IMREAD_UNCHANGED)
            m = lut[m]
            cv2.imwrite(row["mask"], m)

        weights_new = np.zeros(num_classes_new, dtype=np.float64)
        for old, new in remap.items():
            if old in absent_classes:
                continue
            weights_new[new] = weights[old]
        weights = weights_new
        num_classes = num_classes_new
        classes = final_classes
        print(f"[INFO] new class list ({num_classes} classes): {classes}")

    # ---- 6. Write manifest + class metadata --------------------------------
    os.makedirs(out_root, exist_ok=True)
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(out_root, "manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)

    classes_json = {
        "num_classes": num_classes,
        "id_to_name": {str(i): classes.get(i, f"class_{i}") for i in range(num_classes)},
        "class_weights": weights.tolist(),
        "target_size": T,
    }
    with open(os.path.join(out_root, "classes.json"), "w") as f:
        json.dump(classes_json, f, indent=2)

    print(f"\n[DONE] wrote manifest ({len(manifest_df)} rows) to {manifest_path}")
    print(f"[DONE] wrote class metadata to {os.path.join(out_root, 'classes.json')}")
    print(f"\nSplit sizes: "
          f"{manifest_df['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
