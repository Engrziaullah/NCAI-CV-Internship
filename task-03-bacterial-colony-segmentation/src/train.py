"""
train.py
--------
Trains either U-Net or DeepLabV3+ (via segmentation_models_pytorch) on the
cleaned bacterial-colony dataset produced by data_prep.py.

Logs a full metric set every epoch (loss, pixel accuracy, IoU, Dice,
precision, recall, F1, learning rate) to <out_dir>/log.csv, which
report.py then turns into training curves.

Example (run from the project root):
    python src/train.py \
        --data_root data/processed \
        --arch unet --encoder resnet34 \
        --epochs 80 --batch_size 8 --lr 3e-4 \
        --out_dir models/unet_resnet34

    python src/train.py \
        --data_root data/processed \
        --arch deeplabv3plus --encoder resnet34 \
        --epochs 80 --batch_size 8 --lr 3e-4 \
        --out_dir models/deeplab_resnet34
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import BacterialSegDataset, get_train_transforms, get_eval_transforms


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    p.add_argument("--encoder", default="resnet34",
                    help="Any encoder supported by segmentation_models_pytorch, "
                         "e.g. resnet34, resnet50, efficientnet-b0, mobilenet_v2. "
                         "Lighter encoders (resnet34, efficientnet-b0) are recommended "
                         "given this dataset only has ~115 training images.")
    p.add_argument("--no_pretrained", action="store_true",
                    help="Disable ImageNet-pretrained encoder weights (not recommended "
                         "on a dataset this small).")
    p.add_argument("--net_size", type=int, default=448)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dice_weight", type=float, default=0.5)
    p.add_argument("--ce_weight", type=float, default=0.5)
    p.add_argument("--use_class_weights", action="store_true", default=True)
    p.add_argument("--no_class_weights", dest="use_class_weights", action="store_false")
    p.add_argument("--allow_hue_jitter", action="store_true",
                    help="Allow hue/saturation augmentation. Off by default because "
                         "several classes here are distinguished by colony color - see "
                         "dataset.py docstring.")
    p.add_argument("--patience", type=int, default=15,
                    help="Early-stopping patience, in epochs, on validation mean IoU.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_model(arch, encoder, num_classes, pretrained=True):
    encoder_weights = "imagenet" if pretrained else None
    if arch == "unet":
        model = smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights,
                          in_channels=3, classes=num_classes, activation=None)
    elif arch == "deeplabv3plus":
        model = smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=encoder_weights,
                                   in_channels=3, classes=num_classes, activation=None)
    else:
        raise ValueError(arch)
    return model


class ComboLoss(nn.Module):
    """Weighted CrossEntropy + multiclass Dice. See README for rationale."""

    def __init__(self, class_weights=None, ce_weight=0.5, dice_weight=0.5, ignore_index=-100):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True,
                                         ignore_index=ignore_index if ignore_index != -100 else None)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.ce_weight * self.ce(logits, target) + self.dice_weight * self.dice(logits, target)


@torch.no_grad()
def evaluate(model, loader, num_classes, device, criterion=None):
    """Run the model over a full data loader and return everything needed
    for both the live training log and the final evaluation report:

    Returns:
        metrics: dict of scalar summary metrics (mean IoU, mean Dice, mean
            precision/recall/F1, pixel accuracy, and val loss if a
            criterion was passed in).
        per_class: dict of {metric_name: np.ndarray[num_classes]} with
            NaN for any class that is undefined at this checkpoint (i.e.
            never appears as ground truth AND is never predicted).
        confusion: the raw (num_classes, num_classes) confusion matrix,
            rows = ground truth, columns = predicted.
    """
    model.eval()
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    running_loss, n_batches = 0.0, 0

    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        if criterion is not None:
            running_loss += criterion(logits, masks).item()
            n_batches += 1
        preds = logits.argmax(dim=1)
        p = preds.view(-1).cpu().numpy()
        t = masks.view(-1).cpu().numpy()
        idx = t * num_classes + p
        confusion += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

    per_class = metrics_from_confusion(confusion)
    metrics = {name: float(np.nanmean(values)) for name, values in per_class.items()}
    metrics["pixel_accuracy"] = float(np.trace(confusion) / confusion.sum()) if confusion.sum() else float("nan")
    if criterion is not None:
        metrics["loss"] = running_loss / max(n_batches, 1)

    return metrics, per_class, confusion


def metrics_from_confusion(confusion):
    """Derive per-class IoU, Dice, precision, recall, and F1 directly from
    a confusion matrix (rows = ground truth, columns = predicted).

    A class is left as NaN (rather than 0) for a metric when it has no
    ground-truth pixels AND was never predicted - "undefined", not "wrong".
    """
    num_classes = confusion.shape[0]
    iou = np.full(num_classes, np.nan)
    dice = np.full(num_classes, np.nan)
    precision = np.full(num_classes, np.nan)
    recall = np.full(num_classes, np.nan)
    f1 = np.full(num_classes, np.nan)

    for c in range(num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp

        if tp + fp + fn > 0:
            iou[c] = tp / (tp + fp + fn)
            dice[c] = 2 * tp / (2 * tp + fp + fn)
        if tp + fp > 0:
            precision[c] = tp / (tp + fp)
        if tp + fn > 0:
            recall[c] = tp / (tp + fn)
        if not np.isnan(precision[c]) and not np.isnan(recall[c]):
            # both are legitimately defined (even if zero) - F1 is 0 in the
            # degenerate case rather than NaN, matching standard convention
            # (NaN is reserved for "undefined", not "measured and it's zero").
            f1[c] = (2 * precision[c] * recall[c] / (precision[c] + recall[c])
                     if (precision[c] + recall[c]) > 0 else 0.0)

    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall, "f1": f1}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    manifest_path = os.path.join(args.data_root, "manifest.csv")
    classes_path = os.path.join(args.data_root, "classes.json")
    with open(classes_path) as f:
        class_meta = json.load(f)
    num_classes = class_meta["num_classes"]
    id_to_name = class_meta["id_to_name"]

    train_ds = BacterialSegDataset(manifest_path, classes_path, "train",
                                    transforms=get_train_transforms(args.net_size, args.allow_hue_jitter))
    # A second view of the SAME training images but without augmentation -
    # used only to measure genuine training-set metrics (accuracy, IoU, Dice,
    # precision, recall, F1) each epoch, the same way validation is measured.
    # Training loss itself still comes from the augmented pass above, which
    # is the standard way to track it.
    train_eval_ds = BacterialSegDataset(manifest_path, classes_path, "train",
                                         transforms=get_eval_transforms(args.net_size))
    valid_ds = BacterialSegDataset(manifest_path, classes_path, "valid",
                                    transforms=get_eval_transforms(args.net_size))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=True, pin_memory=True)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=args.batch_size, shuffle=False,
                                    num_workers=args.num_workers, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.arch, args.encoder, num_classes, pretrained=not args.no_pretrained)
    model.to(device)

    class_weights = train_ds.class_weights.to(device) if args.use_class_weights else None
    criterion = ComboLoss(class_weights=class_weights, ce_weight=args.ce_weight,
                           dice_weight=args.dice_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    log_path = os.path.join(args.out_dir, "log.csv")
    log_columns = [
        "epoch", "lr", "seconds",
        "train_loss", "train_pixel_accuracy", "train_mean_iou", "train_mean_dice",
        "train_mean_precision", "train_mean_recall", "train_mean_f1",
        "val_loss", "val_pixel_accuracy", "val_mean_iou", "val_mean_dice",
        "val_mean_precision", "val_mean_recall", "val_mean_f1",
    ]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(log_columns)

    best_iou = -1.0
    epochs_no_improve = 0
    best_ckpt = os.path.join(args.out_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for images, masks, _ in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss_from_pass = running_loss / len(train_ds)

        # Real training-set metrics (accuracy/IoU/Dice/precision/recall/F1),
        # measured the same way as validation - no augmentation, no gradients.
        train_metrics, train_per_class, _ = evaluate(model, train_eval_loader, num_classes, device, criterion)
        val_metrics, val_per_class, _ = evaluate(model, valid_loader, num_classes, device, criterion)
        val_mean_iou = val_metrics["iou"]
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        print(f"[epoch {epoch:03d}] train_loss={train_loss_from_pass:.4f} val_loss={val_metrics['loss']:.4f} "
              f"train_mIoU={train_metrics['iou']:.4f} val_mIoU={val_mean_iou:.4f} "
              f"val_Dice={val_metrics['dice']:.4f} val_F1={val_metrics['f1']:.4f} "
              f"lr={cur_lr:.2e} ({elapsed:.1f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, cur_lr, round(elapsed, 1),
                train_loss_from_pass, train_metrics["pixel_accuracy"], train_metrics["iou"],
                train_metrics["dice"], train_metrics["precision"], train_metrics["recall"], train_metrics["f1"],
                val_metrics["loss"], val_metrics["pixel_accuracy"], val_mean_iou,
                val_metrics["dice"], val_metrics["precision"], val_metrics["recall"], val_metrics["f1"],
            ])

        if val_mean_iou > best_iou:
            best_iou = val_mean_iou
            epochs_no_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "arch": args.arch,
                "encoder": args.encoder,
                "num_classes": num_classes,
                "id_to_name": id_to_name,
                "net_size": args.net_size,
                "epoch": epoch,
                "val_mean_iou": val_mean_iou,
                "val_metrics": val_metrics,
                "per_class_iou": val_per_class["iou"].tolist(),
                "per_class_dice": val_per_class["dice"].tolist(),
                "per_class_precision": val_per_class["precision"].tolist(),
                "per_class_recall": val_per_class["recall"].tolist(),
                "per_class_f1": val_per_class["f1"].tolist(),
            }, best_ckpt)
            print(f"  -> new best (mIoU={best_iou:.4f}), saved to {best_ckpt}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping: no improvement in val mIoU for {args.patience} epochs.")
                break

    print(f"\nTraining finished. Best val mIoU = {best_iou:.4f} (checkpoint: {best_ckpt})")


if __name__ == "__main__":
    main()
