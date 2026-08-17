"""
evaluate.py
-----------
Quick CLI check of a trained checkpoint's per-class IoU / Dice on a data
split, plus a confusion matrix and a handful of prediction overlays for
visual sanity-checking. No plotting dependencies, runs fast.

For the full report (training curves, classification report, per-class
precision/recall/F1, and side-by-side sample prediction panels with
difference maps and confidence heatmaps), use report.py instead - this
script is the lightweight "did it actually work" check.

Example (run from the project root):
    python src/evaluate.py \
        --data_root data/processed \
        --checkpoint models/unet_resnet34/best_model.pt \
        --out_dir models/unet_resnet34/test_report
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import BacterialSegDataset, get_eval_transforms, IMAGENET_MEAN, IMAGENET_STD
from train import build_model, evaluate as run_evaluation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", default="test", choices=["train", "valid", "test"])
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--save_overlays", type=int, default=8,
                    help="Number of prediction-overlay images to save (0 to disable).")
    return p.parse_args()


def denormalize(img_tensor):
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def colorize(mask, palette):
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in palette.items():
        out[mask == cls_id] = color
    return out


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # weights_only=False: this checkpoint is produced by our own train.py (trusted
    # source) and also stores plain Python metadata (epoch, IoU history, etc.),
    # not just tensors, so PyTorch's restrictive default loader must be disabled.
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    num_classes = ckpt["num_classes"]
    id_to_name = ckpt["id_to_name"]
    net_size = ckpt["net_size"]

    model = build_model(ckpt["arch"], ckpt["encoder"], num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    manifest_path = os.path.join(args.data_root, "manifest.csv")
    classes_path = os.path.join(args.data_root, "classes.json")
    ds = BacterialSegDataset(manifest_path, classes_path, args.split,
                              transforms=get_eval_transforms(net_size))
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=args.num_workers)

    metrics, per_class, conf = run_evaluation(model, loader, num_classes, device)
    per_class_iou, dice = per_class["iou"], per_class["dice"]

    print(f"\n=== Results on '{args.split}' split ({len(ds)} images) ===")
    print(f"{'class':30s} {'IoU':>8s} {'Dice':>8s} {'# GT px present':>16s}")
    for c in range(num_classes):
        gt_present = conf[c, :].sum() > 0
        iou_str = f"{per_class_iou[c]:.4f}" if not np.isnan(per_class_iou[c]) else "  n/a "
        dice_str = f"{dice[c]:.4f}" if not np.isnan(dice[c]) else "  n/a "
        print(f"{id_to_name[str(c)]:30s} {iou_str:>8s} {dice_str:>8s} {str(gt_present):>16s}")
    print(f"\nMean IoU (over classes with GT+pred support): {metrics['iou']:.4f}")
    print(f"Mean Dice (same criterion): {metrics['dice']:.4f}")
    print(f"Pixel accuracy: {metrics['pixel_accuracy']:.4f}")

    report = {
        "split": args.split,
        "n_images": len(ds),
        "mean_iou": metrics["iou"],
        "mean_dice": metrics["dice"],
        "pixel_accuracy": metrics["pixel_accuracy"],
        "per_class_iou": {id_to_name[str(c)]: (None if np.isnan(per_class_iou[c]) else float(per_class_iou[c]))
                           for c in range(num_classes)},
        "per_class_dice": {id_to_name[str(c)]: (None if np.isnan(dice[c]) else float(dice[c]))
                            for c in range(num_classes)},
        "confusion_matrix": conf.tolist(),
    }
    with open(os.path.join(args.out_dir, f"{args.split}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote full report to {os.path.join(args.out_dir, args.split + '_report.json')}")

    # ---- Visual overlays --------------------------------------------------
    if args.save_overlays > 0:
        rng = np.random.default_rng(0)
        palette = {c: tuple(int(x) for x in rng.integers(40, 255, size=3)) for c in range(num_classes)}
        palette[0] = (0, 0, 0)  # background stays black
        overlay_dir = os.path.join(args.out_dir, "overlays")
        os.makedirs(overlay_dir, exist_ok=True)
        saved = 0
        with torch.no_grad():
            for images, masks, names in loader:
                logits = model(images.to(device))
                preds = logits.argmax(dim=1).cpu().numpy()
                for i in range(images.size(0)):
                    if saved >= args.save_overlays:
                        break
                    img_bgr = denormalize(images[i])
                    gt_color = colorize(masks[i].numpy(), palette)
                    pred_color = colorize(preds[i], palette)
                    combined = np.concatenate([img_bgr, gt_color, pred_color], axis=1)
                    out_path = os.path.join(overlay_dir, f"{os.path.splitext(names[i])[0]}_img_gt_pred.png")
                    cv2.imwrite(out_path, combined)
                    saved += 1
                if saved >= args.save_overlays:
                    break
        print(f"Saved {saved} [image | ground-truth | prediction] overlays to {overlay_dir}")


if __name__ == "__main__":
    main()
