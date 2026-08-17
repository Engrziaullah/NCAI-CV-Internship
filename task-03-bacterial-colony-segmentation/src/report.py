"""
report.py
---------
Generates a complete evaluation report for a trained checkpoint: training
curves (from log.csv), a full test-set evaluation (confusion matrix,
classification report, per-class metrics), and side-by-side sample
prediction panels (original / ground truth / prediction / overlay /
difference map / confidence heatmap).

Everything is written to <out_dir>, organized as:

    <out_dir>/
        training_curves/
            loss.png, pixel_accuracy.png, iou.png, dice.png,
            precision.png, recall.png, f1.png, learning_rate.png,
            overview_grid.png
        evaluation/
            confusion_matrix.png
            classification_report.txt
            per_class_metrics.csv
            metrics_summary.json
        sample_predictions/
            <image_name>_comparison.png  (one per sampled test image)
        REPORT.md

Usage (run from the project root):
    python src/report.py \
        --run_dir models/unet_resnet34 \
        --data_root data/processed \
        --out_dir outputs/unet_resnet34 \
        --split test \
        --num_samples 6

Requires <run_dir>/best_model.pt (from train.py) and, ideally,
<run_dir>/log.csv for the training curves - if log.csv is missing or only
has the old 5-column format, the curves it can't reconstruct are skipped
with a note in REPORT.md rather than silently faked.
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")  # no display available / needed - just save PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset import BacterialSegDataset, get_eval_transforms
from train import build_model, evaluate as run_evaluation, metrics_from_confusion
from postprocess import make_class_colors, rgb_to_bgr

CURVE_METRICS = ["pixel_accuracy", "mean_iou", "mean_dice", "mean_precision", "mean_recall", "mean_f1"]
CURVE_TITLES = {
    "pixel_accuracy": "Pixel accuracy", "mean_iou": "Mean IoU", "mean_dice": "Mean Dice",
    "mean_precision": "Mean precision", "mean_recall": "Mean recall", "mean_f1": "Mean F1-score",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="Folder with best_model.pt (and ideally log.csv).")
    p.add_argument("--data_root", required=True, help="Processed dataset folder (from data_prep.py).")
    p.add_argument("--out_dir", required=True, help="Where to write the report.")
    p.add_argument("--split", default="test", choices=["train", "valid", "test"],
                    help="Which split to run the full evaluation + sample predictions on.")
    p.add_argument("--num_samples", type=int, default=6,
                    help="Number of sample-prediction comparison panels to generate.")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    return p.parse_args()


# --------------------------------------------------------------------------
# Training curves
# --------------------------------------------------------------------------

def plot_training_curves(log_csv_path, out_dir):
    """Plot every metric available in log.csv as train-vs-validation curves,
    plus the learning-rate schedule. Returns a list of (title, filename)
    for whatever it actually managed to plot, and a list of metrics that
    were requested but aren't available in this log (older/shorter runs)."""
    os.makedirs(out_dir, exist_ok=True)
    plotted, skipped = [], []

    if not os.path.exists(log_csv_path):
        return plotted, CURVE_METRICS + ["loss", "learning_rate"]

    df = pd.read_csv(log_csv_path)

    def savefig(fig, name):
        path = os.path.join(out_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    # --- loss: train vs val ---
    if "train_loss" in df and "val_loss" in df:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(df["epoch"], df["train_loss"], label="Train", color="#2a78d6")
        ax.plot(df["epoch"], df["val_loss"], label="Validation", color="#eb6834")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Training vs. validation loss")
        ax.legend(); ax.grid(alpha=0.3)
        savefig(fig, "loss.png")
        plotted.append(("Loss", "loss.png"))
    elif "train_loss" in df:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(df["epoch"], df["train_loss"], color="#2a78d6")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Training loss")
        ax.grid(alpha=0.3)
        savefig(fig, "loss.png")
        plotted.append(("Loss", "loss.png"))
        skipped.append("validation loss (older log.csv format)")
    else:
        skipped.append("loss")

    # --- every other metric: train vs val, if both present ---
    for metric in CURVE_METRICS:
        train_col, val_col = f"train_{metric}", f"val_{metric}"
        title = CURVE_TITLES[metric]
        fname = f"{metric.replace('mean_', '')}.png"
        if train_col in df or val_col in df:
            fig, ax = plt.subplots(figsize=(6, 4))
            if train_col in df:
                ax.plot(df["epoch"], df[train_col], label="Train", color="#2a78d6")
            if val_col in df:
                ax.plot(df["epoch"], df[val_col], label="Validation", color="#eb6834")
            ax.set_xlabel("Epoch"); ax.set_ylabel(title); ax.set_title(f"{title} per epoch")
            ax.legend(); ax.grid(alpha=0.3)
            savefig(fig, fname)
            plotted.append((title, fname))
            if train_col not in df:
                skipped.append(f"training {metric} (older log.csv format)")
        else:
            skipped.append(metric)

    # --- learning rate schedule ---
    if "lr" in df:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(df["epoch"], df["lr"], color="#199e70")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Learning rate"); ax.set_title("Learning-rate schedule")
        ax.grid(alpha=0.3)
        savefig(fig, "learning_rate.png")
        plotted.append(("Learning rate", "learning_rate.png"))
    else:
        skipped.append("learning_rate")

    # --- combined overview grid, for a one-glance summary ---
    if plotted:
        n = len(plotted)
        cols = 3
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
        axes = np.atleast_1d(axes).flatten()
        for ax, (title, fname) in zip(axes, plotted):
            img = plt.imread(os.path.join(out_dir, fname))
            ax.imshow(img); ax.axis("off"); ax.set_title(title, fontsize=10)
        for ax in axes[len(plotted):]:
            ax.axis("off")
        fig.tight_layout()
        savefig(fig, "overview_grid.png")

    return plotted, skipped


# --------------------------------------------------------------------------
# Confusion matrix + classification report
# --------------------------------------------------------------------------

def plot_confusion_matrix(confusion, class_names, out_path, normalize=True):
    cm = confusion.astype(np.float64)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            cm = np.where(row_sums > 0, cm / row_sums, 0)

    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 2, 1.1 * len(class_names) + 2))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else cm.max())
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            value = cm[i, j]
            text = f"{value:.2f}" if normalize else f"{int(confusion[i, j])}"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if value > (0.5 if normalize else cm.max() / 2) else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_classification_report(per_class, confusion, class_names, out_path):
    """A classification_report-style text table, derived from the confusion
    matrix (support = actual ground-truth pixel count per class)."""
    support = confusion.sum(axis=1)
    lines = []
    header = f"{'class':30s} {'precision':>10s} {'recall':>10s} {'f1-score':>10s} {'support':>12s}"
    lines.append(header)
    lines.append("-" * len(header))
    for i, name in enumerate(class_names):
        def fmt(x):
            return f"{x:10.4f}" if not np.isnan(x) else f"{'n/a':>10s}"
        lines.append(f"{name:30s} {fmt(per_class['precision'][i])} {fmt(per_class['recall'][i])} "
                      f"{fmt(per_class['f1'][i])} {int(support[i]):12d}")
    lines.append("-" * len(header))

    total_support = int(support.sum())
    macro_p, macro_r, macro_f1 = (np.nanmean(per_class[k]) for k in ("precision", "recall", "f1"))
    lines.append(f"{'macro avg':30s} {macro_p:10.4f} {macro_r:10.4f} {macro_f1:10.4f} {total_support:12d}")

    weights = support / total_support if total_support else np.zeros_like(support, dtype=float)
    def wavg(key):
        vals = per_class[key]
        mask = ~np.isnan(vals)
        return float(np.sum(vals[mask] * weights[mask]) / weights[mask].sum()) if mask.any() else float("nan")
    lines.append(f"{'weighted avg':30s} {wavg('precision'):10.4f} {wavg('recall'):10.4f} "
                  f"{wavg('f1'):10.4f} {total_support:12d}")

    overall_acc = np.trace(confusion) / confusion.sum() if confusion.sum() else float("nan")
    lines.append("")
    lines.append(f"Overall pixel accuracy: {overall_acc:.4f}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def write_per_class_metrics_csv(per_class, confusion, class_names, out_path):
    support = confusion.sum(axis=1)
    df = pd.DataFrame({
        "class": class_names,
        "support_px": support.astype(int),
        "iou": per_class["iou"],
        "dice": per_class["dice"],
        "precision": per_class["precision"],
        "recall": per_class["recall"],
        "f1": per_class["f1"],
    })
    df.to_csv(out_path, index=False)
    return df


# --------------------------------------------------------------------------
# Sample prediction panels: original | GT | prediction | overlay | diff | confidence
# --------------------------------------------------------------------------

def make_sample_panel(image_rgb, gt_mask, pred_mask, probs, class_colors_rgb, class_names, out_path):
    """One figure per image: 6 panels covering every visual the report asks
    for - ground truth vs prediction, an overlay, a correctness difference
    map, and a model-confidence heatmap."""
    h, w = gt_mask.shape

    def colorize(mask):
        out = np.zeros((h, w, 3), dtype=np.uint8)
        for c, rgb in class_colors_rgb.items():
            out[mask == int(c)] = rgb
        return out

    gt_color = colorize(gt_mask)
    pred_color = colorize(pred_mask)

    overlay = (0.45 * image_rgb + 0.55 * pred_color).astype(np.uint8)

    correct = (gt_mask == pred_mask)
    diff_map = np.zeros((h, w, 3), dtype=np.uint8)
    diff_map[correct] = (30, 160, 90)     # correct - green
    diff_map[~correct] = (215, 60, 50)    # incorrect - red

    confidence = probs.max(axis=0)  # (H, W), the model's own confidence in its chosen class

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    panels = [
        (image_rgb, "Original image", None),
        (gt_color, "Ground truth", None),
        (pred_color, "Prediction", None),
        (overlay, "Overlay (prediction on image)", None),
        (diff_map, "Difference map (green=correct, red=error)", None),
        (confidence, "Confidence heatmap", "viridis"),
    ]
    for ax, (data, title, cmap) in zip(axes.flat, panels):
        im = ax.imshow(data, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        if cmap:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # a compact legend of class colors, shared across the GT/prediction panels
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(rgb) / 255.0) for rgb in class_colors_rgb.values()]
    fig.legend(handles, class_names, loc="lower center", ncol=min(len(class_names), 6),
               bbox_to_anchor=(0.5, -0.02), fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 1. training curves from log.csv (whatever metrics are available) ----
    log_path = os.path.join(args.run_dir, "log.csv")
    curves_dir = os.path.join(args.out_dir, "training_curves")
    plotted, skipped_curves = plot_training_curves(log_path, curves_dir)
    print(f"[report] training curves: {len(plotted)} plotted -> {curves_dir}")
    if skipped_curves:
        print(f"[report] not available in this run's log.csv (older format or missing): {skipped_curves}")

    # ---- 2. load the checkpoint ----
    ckpt_path = os.path.join(args.run_dir, "best_model.pt")
    # weights_only=False: this checkpoint is produced by our own train.py
    # (trusted source) and stores plain-Python metadata alongside tensors.
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(checkpoint["arch"], checkpoint["encoder"], checkpoint["num_classes"], pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    num_classes = checkpoint["num_classes"]
    id_to_name = checkpoint["id_to_name"]
    class_names = [id_to_name[str(c)] for c in range(num_classes)]
    net_size = checkpoint["net_size"]
    print(f"[report] loaded {checkpoint['arch']}/{checkpoint['encoder']} "
          f"(epoch {checkpoint['epoch']}, val mIoU {checkpoint['val_mean_iou']:.4f})")

    # ---- 3. full evaluation on the requested split ----
    manifest_path = os.path.join(args.data_root, "manifest.csv")
    classes_path = os.path.join(args.data_root, "classes.json")
    eval_ds = BacterialSegDataset(manifest_path, classes_path, args.split,
                                   transforms=get_eval_transforms(net_size))
    eval_loader = torch.utils.data.DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                                               num_workers=args.num_workers)

    metrics, per_class, confusion = run_evaluation(model, eval_loader, num_classes, device)
    print(f"[report] {args.split} split ({len(eval_ds)} images): "
          f"mIoU={metrics['iou']:.4f} mDice={metrics['dice']:.4f} pixel_acc={metrics['pixel_accuracy']:.4f}")

    eval_dir = os.path.join(args.out_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)
    plot_confusion_matrix(confusion, class_names, os.path.join(eval_dir, "confusion_matrix.png"))
    report_text = write_classification_report(per_class, confusion, class_names,
                                                os.path.join(eval_dir, "classification_report.txt"))
    write_per_class_metrics_csv(per_class, confusion, class_names,
                                 os.path.join(eval_dir, "per_class_metrics.csv"))

    summary = {
        "run_dir": args.run_dir, "split": args.split, "n_images": len(eval_ds),
        "arch": checkpoint["arch"], "encoder": checkpoint["encoder"],
        "trained_epochs": checkpoint["epoch"],
        "overall": {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in metrics.items()},
        "confusion_matrix": confusion.tolist(),
        "class_names": class_names,
    }
    with open(os.path.join(eval_dir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---- 4. sample prediction panels ----
    samples_dir = os.path.join(args.out_dir, "sample_predictions")
    os.makedirs(samples_dir, exist_ok=True)
    class_colors = make_class_colors(id_to_name)  # RGB, matches the web app's palette
    n_samples = min(args.num_samples, len(eval_ds))
    sample_names = []

    for idx in range(n_samples):
        row = eval_ds.df.iloc[idx]
        bgr = cv2.imread(row["image"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_mask = cv2.imread(row["mask"], cv2.IMREAD_UNCHANGED)
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[:, :, 0]
        h, w = gt_mask.shape

        tensor = get_eval_transforms(net_size)(image=rgb)["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs_small = F.softmax(logits, dim=1)
            probs = F.interpolate(probs_small, size=(h, w), mode="bilinear", align_corners=False)
            probs = probs.squeeze(0).cpu().numpy()
        pred_mask = probs.argmax(axis=0).astype(np.uint8)

        name = os.path.splitext(os.path.basename(row["image"]))[0]
        out_path = os.path.join(samples_dir, f"{name}_comparison.png")
        make_sample_panel(rgb, gt_mask, pred_mask, probs, class_colors, class_names, out_path)
        sample_names.append(f"{name}_comparison.png")
        print(f"[report] sample panel {idx + 1}/{n_samples}: {name}")

    # ---- 5. a human-readable summary tying it all together ----
    write_report_markdown(args, checkpoint, metrics, plotted, skipped_curves, sample_names,
                           os.path.join(args.out_dir, "REPORT.md"))
    print(f"\n[report] done. Everything written to {args.out_dir}")


def write_report_markdown(args, checkpoint, metrics, plotted_curves, skipped_curves, sample_names, out_path):
    lines = [
        "# Evaluation report",
        "",
        f"- Model: `{checkpoint['arch']}` / `{checkpoint['encoder']}`",
        f"- Trained for {checkpoint['epoch']} epochs (best checkpoint)",
        f"- Evaluated on: `{args.split}` split ({args.data_root})",
        "",
        "## Headline metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key in ["pixel_accuracy", "iou", "dice", "precision", "recall", "f1"]:
        if key in metrics:
            lines.append(f"| {key.replace('_', ' ').title()} | {metrics[key]:.4f} |")
    if "loss" in metrics:
        lines.append(f"| Loss | {metrics['loss']:.4f} |")

    lines += ["", "## Training curves", ""]
    if plotted_curves:
        lines.append("See `training_curves/` - " + ", ".join(f"`{fname}`" for _, fname in plotted_curves) + ".")
    if skipped_curves:
        lines.append("")
        lines.append("Not available from this run's `log.csv` (older logging format or a missing file): "
                      + ", ".join(skipped_curves) + ".")

    lines += [
        "",
        "## Evaluation detail",
        "",
        "See `evaluation/confusion_matrix.png`, `evaluation/classification_report.txt`, "
        "and `evaluation/per_class_metrics.csv`.",
        "",
        "## Sample predictions",
        "",
    ]
    for name in sample_names:
        lines.append(f"- `sample_predictions/{name}`")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
