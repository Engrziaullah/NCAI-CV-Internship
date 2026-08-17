"""
predict.py
----------
Loads a trained checkpoint (from train.py) and runs it on any image(s) you
point it at - not just the dataset's own train/valid/test split. Use this
for a picture from your project folder, your Desktop, a phone photo you
copied over, etc. No ground-truth mask needed.

Single image (run from the project root):
    python src/predict.py \
        --checkpoint models/unet_resnet34/best_model.pt \
        --image "C:\\Users\\ZiaUllah\\Desktop\\sample_plate.jpg" \
        --out_dir predictions

Whole folder of images:
    python src/predict.py \
        --checkpoint models/unet_resnet34/best_model.pt \
        --input_dir "C:\\Users\\ZiaUllah\\Desktop\\test_plates" \
        --out_dir predictions

For each image it writes:
    predictions/<name>_overlay.png   -> [original | colored prediction | blended]
    predictions/<name>_mask.png      -> raw single-channel class-index mask
                                         (pixel value = class id, same convention
                                         as the Roboflow _classes.csv)
and prints the % of the image predicted as each class.
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch

from dataset import get_eval_transforms, IMAGENET_MEAN, IMAGENET_STD
from train import build_model

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="Path to a single image.")
    src.add_argument("--input_dir", help="Path to a folder of images (all extensions in "
                                          "IMG_EXTENSIONS are picked up, non-recursive).")
    p.add_argument("--checkpoint", required=True, help="Path to best_model.pt from train.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--alpha", type=float, default=0.5,
                    help="Blend strength of the mask over the original image (0-1) "
                         "in the third overlay panel.")
    p.add_argument("--save_raw_mask", action="store_true", default=True)
    p.add_argument("--no_save_raw_mask", dest="save_raw_mask", action="store_false")
    return p.parse_args()


def load_model(checkpoint_path, device):
    # weights_only=False: this checkpoint is produced by our own train.py (trusted
    # source) and stores plain-Python metadata alongside tensors.
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], ckpt["encoder"], ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


def colorize(mask, palette):
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in palette.items():
        out[mask == cls_id] = color
    return out


@torch.no_grad()
def predict_one(model, ckpt, image_path, device, net_size):
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"  [WARN] could not read {image_path}, skipping")
        return None, None
    orig_h, orig_w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    transforms = get_eval_transforms(net_size)
    tensor = transforms(image=rgb)["image"].unsqueeze(0).to(device)

    logits = model(tensor)
    pred_small = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # scale the class-index prediction back to the ORIGINAL image size.
    # INTER_NEAREST only - this is a label map, not a photo.
    pred_full = cv2.resize(pred_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return bgr, pred_full


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, ckpt = load_model(args.checkpoint, device)
    id_to_name = ckpt["id_to_name"]
    num_classes = ckpt["num_classes"]
    net_size = ckpt["net_size"]
    print(f"Loaded {ckpt['arch']}/{ckpt['encoder']} checkpoint "
          f"(trained to epoch {ckpt['epoch']}, val mIoU {ckpt['val_mean_iou']:.4f})")
    print(f"Classes: {id_to_name}")

    rng = np.random.default_rng(0)
    palette = {c: tuple(int(x) for x in rng.integers(40, 255, size=3)) for c in range(num_classes)}
    palette[0] = (0, 0, 0)

    if args.image:
        image_paths = [args.image]
    else:
        image_paths = sorted(
            f for f in glob.glob(os.path.join(args.input_dir, "*"))
            if f.lower().endswith(IMG_EXTENSIONS)
        )
        if not image_paths:
            raise SystemExit(f"No images with extensions {IMG_EXTENSIONS} found in {args.input_dir}")
        print(f"Found {len(image_paths)} image(s) in {args.input_dir}")

    for img_path in image_paths:
        bgr, pred_mask = predict_one(model, ckpt, img_path, device, net_size)
        if bgr is None:
            continue

        stem = os.path.splitext(os.path.basename(img_path))[0]
        pred_color = colorize(pred_mask, palette)
        blended = cv2.addWeighted(bgr, 1 - args.alpha, pred_color, args.alpha, 0)
        panel = np.concatenate([bgr, pred_color, blended], axis=1)
        overlay_path = os.path.join(args.out_dir, f"{stem}_overlay.png")
        cv2.imwrite(overlay_path, panel)

        if args.save_raw_mask:
            mask_path = os.path.join(args.out_dir, f"{stem}_mask.png")
            cv2.imwrite(mask_path, pred_mask)

        total = pred_mask.size
        uniq, counts = np.unique(pred_mask, return_counts=True)
        print(f"\n{os.path.basename(img_path)}:")
        for u, c in sorted(zip(uniq, counts), key=lambda x: -x[1]):
            pct = 100.0 * c / total
            print(f"    {id_to_name.get(str(u), str(u)):30s} {pct:6.2f}%")
        print(f"  -> wrote {overlay_path}" + (f" and {mask_path}" if args.save_raw_mask else ""))

    print(f"\nDone. Results in {args.out_dir}")


if __name__ == "__main__":
    main()
