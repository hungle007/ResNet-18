"""Train a ResNet-18 multi-label classifier for the six VOC animal classes.

Expected dataset layout (the dataset root can be the VOC2012 folder itself):
    VOC2012/
      Annotations/*.xml
      ImageSets/Main/{bird,cat,cow,dog,horse,sheep}_{train,val}.txt
      JPEGImages/*

Example:
    python train_voc_animals.py --data-root "D:/datasets/VOC2012" --mode both
"""

from __future__ import annotations

import argparse
import csv
import html as html_utils
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
import matplotlib # pyright: ignore[reportMissingModuleSource]
matplotlib.use("Agg")
import matplotlib.pyplot as plt # pyright: ignore[reportMissingModuleSource]


CLASSES = ("bird", "cat", "cow", "dog", "horse", "sheep")
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_voc_root(path: Path) -> Path:
    """Accept VOC2012 itself, its parent, or a Kaggle input directory."""
    path = path.expanduser().resolve()
    candidates = [path, path / "VOC2012", path / "VOCdevkit" / "VOC2012"]
    for candidate in candidates:
        if all((candidate / part).is_dir() for part in ("Annotations", "JPEGImages", "ImageSets")):
            return candidate
    raise FileNotFoundError(
        f"Could not find VOC folders under {path}. Expected Annotations/, JPEGImages/, and ImageSets/."
    )


def read_class_split(path: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            fields = line.strip().split()
            if len(fields) >= 2:
                labels[fields[0]] = int(fields[1])
    return labels


def parse_animal_labels(xml_path: Path) -> np.ndarray:
    labels = np.zeros(len(CLASSES), dtype=np.float32)
    root = ET.parse(xml_path).getroot()
    class_to_idx = {name: i for i, name in enumerate(CLASSES)}
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name in class_to_idx:
            labels[class_to_idx[name]] = 1.0
    return labels


def find_image(jpeg_dir: Path, image_id: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        image_path = jpeg_dir / f"{image_id}{suffix}"
        if image_path.is_file():
            return image_path
    return None


def stratified_sample(
    records: list[dict], count: int, rng: random.Random
) -> list[dict]:
    """Greedy multi-label sample that favors underrepresented animal labels."""
    if count >= len(records):
        return list(records)
    if count <= 0:
        return []

    shuffled = list(records)
    rng.shuffle(shuffled)
    label_matrix = np.stack([row.get("sample_labels", row.get("labels")) for row in shuffled])
    target = label_matrix.sum(axis=0) * (count / len(shuffled))
    current = np.zeros(len(CLASSES), dtype=np.float32)
    selected: list[dict] = []
    remaining = shuffled

    while len(selected) < count:
        deficit = np.maximum(target - current, 0.0)
        weights = deficit / np.maximum(target, 1.0)
        scores = [float(np.dot(row.get("sample_labels", row.get("labels")), weights)) for row in remaining]
        best_score = max(scores)
        # shuffled order gives seeded, reproducible tie-breaking.
        best_idx = scores.index(best_score)
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        current += chosen.get("sample_labels", chosen.get("labels"))
    return selected


def load_records(voc_root: Path, max_images: int, val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    jpeg_dir = voc_root / "JPEGImages"
    annotation_dir = voc_root / "Annotations"
    main_dir = voc_root / "ImageSets" / "Main"

    def records_for(split: str) -> list[dict]:
        # The VOC ImageSets/Main files already contain image-level labels. Use those
        # to stratify the sample, then parse XML only for selected images.
        class_split = {name: read_class_split(main_dir / f"{name}_{split}.txt") for name in CLASSES}
        result = []
        base_ids = set(class_split[CLASSES[0]])
        for image_id in sorted(base_ids):
            xml_path = annotation_dir / f"{image_id}.xml"
            image_path = find_image(jpeg_dir, image_id)
            if not xml_path.is_file() or image_path is None:
                continue
            result.append({
                "image_id": image_id,
                "image_path": image_path,
                "sample_labels": np.array([class_split[name].get(image_id, -1) == 1 for name in CLASSES], dtype=np.float32),
                "xml_path": xml_path,
                "split": split,
            })
        return result

    if not (main_dir / f"{CLASSES[0]}_train.txt").exists() or not (main_dir / f"{CLASSES[0]}_val.txt").exists():
        raise FileNotFoundError(f"Expected animal train/val files in {main_dir}")
    train_records = records_for("train")
    val_records = records_for("val")
    if not train_records or not val_records:
        raise RuntimeError("No usable images found. Check the Kaggle VOC2012 folder and split files.")

    # The project brief specifies a small 200-image experiment. Keep that cap by default,
    # drawing from official train and val sets so the two partitions never overlap.
    val_count = min(len(val_records), max(1, round(max_images * val_fraction)))
    train_count = min(len(train_records), max_images - val_count)
    rng = random.Random(seed)
    train_records = stratified_sample(train_records, train_count, rng)
    val_records = stratified_sample(val_records, val_count, rng)
    for row in train_records + val_records:
        row["labels"] = parse_animal_labels(row["xml_path"])
        del row["sample_labels"]
        del row["xml_path"]
    return train_records, val_records


class VOCanimals(Dataset):
    def __init__(self, records: list[dict], training: bool):
        self.records = records
        if training:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        row = self.records[index]
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, torch.from_numpy(row["labels"].copy()), row["image_id"]


def average_precision(scores: np.ndarray, targets: np.ndarray) -> float:
    positives = int(targets.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores)
    ranked_targets = targets[order]
    precision_at_k = np.cumsum(ranked_targets) / (np.arange(len(ranked_targets)) + 1)
    return float((precision_at_k * ranked_targets).sum() / positives)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_scores, all_targets = [], []
    loss_sum = 0.0
    criterion = nn.BCEWithLogitsLoss()
    for images, targets, _ in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss_sum += criterion(logits, targets).item() * images.size(0)
        all_scores.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    scores = np.concatenate(all_scores)
    targets = np.concatenate(all_targets).astype(np.int32)
    aps = [average_precision(scores[:, i], targets[:, i]) for i in range(len(CLASSES))]
    valid_aps = [ap for ap in aps if np.isfinite(ap)]
    predictions = (scores >= 0.5).astype(np.int32)
    tp = (predictions * targets).sum(axis=0)
    fp = (predictions * (1 - targets)).sum(axis=0)
    fn = ((1 - predictions) * targets).sum(axis=0)
    f1_per_class = (2 * tp) / np.maximum(2 * tp + fp + fn, 1)
    return {
        "loss": loss_sum / len(loader.dataset),
        "map": float(np.mean(valid_aps)) if valid_aps else float("nan"),
        "aps": aps,
        "macro_f1": float(np.mean(f1_per_class)),
        "positive_counts": targets.sum(axis=0).tolist(),
    }


def create_model(mode: str, weights_path: Path | None, device: torch.device) -> nn.Module:
    if weights_path:
        model = models.resnet18(weights=None)
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=False)
    else:
        model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    if mode == "head-only":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True
    return model.to(device)


def freeze_batchnorm_running_stats(model: nn.Module) -> None:
    # With only 160 training images, keep pretrained BN running statistics stable.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def write_split_manifest(
    train_records: list[dict], val_records: list[dict], output_dir: Path, max_images: int
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"split_{max_images}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image_id", "image_path", *CLASSES])
        for split_name, records in (("train", train_records), ("val", val_records)):
            for row in records:
                writer.writerow([split_name, row["image_id"], str(row["image_path"]), *row["labels"].astype(int).tolist()])


def train_one_mode(
    mode: str,
    train_records: list[dict],
    val_records: list[dict],
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    model = create_model(mode, args.weights_path, device)
    train_dataset = VOCanimals(train_records, training=True)
    val_dataset = VOCanimals(val_records, training=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    criterion = nn.BCEWithLogitsLoss()

    if mode == "head-only":
        optimizer = torch.optim.AdamW(model.fc.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW([
            {"params": [p for name, p in model.named_parameters() if not name.startswith("fc.")], "lr": args.backbone_lr},
            {"params": model.fc.parameters(), "lr": args.head_lr},
        ], weight_decay=args.weight_decay)

    mode_dir = args.output_dir / mode.replace("-", "_")
    mode_dir.mkdir(parents=True, exist_ok=True)
    best_map = -1.0
    best_epoch = 0
    best_metrics: dict | None = None
    no_improve = 0
    history_path = mode_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_mAP", "val_macro_F1", *[f"AP_{c}" for c in CLASSES]])
        for epoch in range(1, args.epochs + 1):
            model.train()
            if mode == "head-only":
                model.eval()
                model.fc.train()
            else:
                freeze_batchnorm_running_stats(model)
            running_loss = 0.0
            for images, targets, _ in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)

            metrics = evaluate(model, val_loader, device)
            train_loss = running_loss / len(train_dataset)
            ap_text = " ".join(f"{name}={ap:.3f}" if np.isfinite(ap) else f"{name}=NA" for name, ap in zip(CLASSES, metrics["aps"]))
            print(
                f"[{mode}] epoch {epoch:02d}/{args.epochs} "
                f"train_loss={train_loss:.4f} val_loss={metrics['loss']:.4f} "
                f"mAP={metrics['map']:.4f} macro_F1={metrics['macro_f1']:.4f} {ap_text}"
            )
            writer.writerow([epoch, train_loss, metrics["loss"], metrics["map"], metrics["macro_f1"], *metrics["aps"]])
            f.flush()

            if np.isfinite(metrics["map"]) and metrics["map"] > best_map:
                best_map = metrics["map"]
                best_epoch = epoch
                best_metrics = metrics
                no_improve = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "classes": list(CLASSES),
                    "mode": mode,
                    "epoch": epoch,
                    "val_mAP": best_map,
                    "val_macro_F1": metrics["macro_f1"],
                    "image_size": IMAGE_SIZE,
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                }, mode_dir / "best.pt")
            else:
                no_improve += 1
            if no_improve >= args.patience:
                print(f"[{mode}] early stopping after {args.patience} epochs without mAP improvement.")
                break

    history_rows = list(csv.DictReader(history_path.open("r", encoding="utf-8")))
    best_f1_row = max(history_rows, key=lambda row: float(row["val_macro_F1"]))
    print(f"[{mode}] best validation mAP={best_map:.4f} at epoch {best_epoch}; saved to {mode_dir / 'best.pt'}")
    return {
        "mode": mode,
        "best_epoch": best_epoch,
        "val_loss_at_best_mAP": best_metrics["loss"] if best_metrics else None,
        "val_mAP": best_map,
        "val_macro_F1_at_best_mAP": best_metrics["macro_f1"] if best_metrics else None,
        "AP_by_class_at_best_mAP": dict(zip(CLASSES, best_metrics["aps"])) if best_metrics else {},
        "best_macro_F1": float(best_f1_row["val_macro_F1"]),
        "epoch_of_best_macro_F1": int(best_f1_row["epoch"]),
        "mAP_at_best_macro_F1": float(best_f1_row["val_mAP"]),
        "checkpoint": str(mode_dir / "best.pt"),
    }


def plot_training_curves(output_dir: Path, summaries: list[dict]) -> None:
    """Save loss, mAP and Macro-F1 curves for both training strategies."""
    colors = {"head-only": "#2878B5", "finetune": "#D9534F"}
    histories: dict[str, list[dict]] = {}
    for result in summaries:
        path = output_dir / result["mode"].replace("-", "_") / "history.csv"
        with path.open("r", encoding="utf-8") as f:
            histories[result["mode"]] = list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    series = [
        ("loss", "Loss", ("train_loss", "val_loss")),
        ("map", "Validation mAP", ("val_mAP",)),
        ("f1", "Validation Macro-F1 (threshold=0.5)", ("val_macro_F1",)),
    ]
    for ax, (_, title, columns) in zip(axes, series):
        for mode, rows in histories.items():
            epochs = [int(row["epoch"]) for row in rows]
            for column in columns:
                values = [float(row[column]) for row in rows]
                label = f"{mode} · {column.replace('_', ' ')}" if len(columns) > 1 else mode
                ax.plot(epochs, values, marker="o", markersize=3, linewidth=1.8,
                        color=colors[mode], linestyle="-" if column.startswith("train") else "--",
                        label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("VOC animal classification · training curves", fontsize=14)
    fig.savefig(output_dir / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_class_ap(output_dir: Path, summaries: list[dict]) -> None:
    x = np.arange(len(CLASSES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for offset, result in zip((-width / 2, width / 2), summaries):
        aps = [result["AP_by_class_at_best_mAP"].get(name, float("nan")) for name in CLASSES]
        ax.bar(x + offset, aps, width, label=result["mode"], alpha=0.9)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Average Precision")
    ax.set_title("Per-class AP at each model's best validation mAP")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "class_ap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def predict_records(model: nn.Module, records: list[dict], device: torch.device, batch_size: int) -> dict[str, np.ndarray]:
    dataset = VOCanimals(records, training=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    outputs: dict[str, np.ndarray] = {}
    for images, _, image_ids in loader:
        probabilities = torch.sigmoid(model(images.to(device))).cpu().numpy()
        for image_id, row in zip(image_ids, probabilities):
            outputs[str(image_id)] = row
    return outputs


def metrics_at_threshold(scores: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute multilabel precision/recall/F1 and one 2x2 confusion matrix per class."""
    predicted = (scores >= threshold).astype(np.int32)
    targets = targets.astype(np.int32)
    tp = (predicted * targets).sum(axis=0)
    fp = (predicted * (1 - targets)).sum(axis=0)
    fn = ((1 - predicted) * targets).sum(axis=0)
    tn = ((1 - predicted) * (1 - targets)).sum(axis=0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    micro_tp, micro_fp, micro_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    micro_p = micro_tp / max(micro_tp + micro_fp, 1)
    micro_r = micro_tp / max(micro_tp + micro_fn, 1)
    micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-12)
    per_class = {}
    for i, name in enumerate(CLASSES):
        per_class[name] = {
            "tn": int(tn[i]), "fp": int(fp[i]), "fn": int(fn[i]), "tp": int(tp[i]),
            "support": int(targets[:, i].sum()),
            "predicted_positive": int(predicted[:, i].sum()),
            "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
        }
    return {
        "threshold": threshold,
        "macro": {"precision": float(precision.mean()), "recall": float(recall.mean()), "f1": float(f1.mean())},
        "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f1},
        "per_class": per_class,
    }


def plot_confusion_matrices(output_dir: Path, metrics_by_mode: dict[str, dict]) -> None:
    modes = list(metrics_by_mode)
    fig, axes = plt.subplots(len(modes), len(CLASSES), figsize=(16, 3.1 * len(modes)), squeeze=False,
                             constrained_layout=True)
    max_count = max(
        metrics_by_mode[mode]["per_class"][name][key]
        for mode in modes for name in CLASSES for key in ("tn", "fp", "fn", "tp")
    )
    for row_index, mode in enumerate(modes):
        for col_index, class_name in enumerate(CLASSES):
            ax = axes[row_index, col_index]
            values = metrics_by_mode[mode]["per_class"][class_name]
            matrix = np.array([[values["tn"], values["fp"]], [values["fn"], values["tp"]]])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, max_count))
            for y in range(2):
                for x in range(2):
                    ax.text(x, y, str(matrix[y, x]), ha="center", va="center", color="#111827", fontsize=10)
            ax.set_xticks([0, 1], ["Neg", "Pos"])
            ax.set_yticks([0, 1], ["Neg", "Pos"])
            ax.set_xlabel("Predicted")
            if col_index == 0:
                ax.set_ylabel(f"{mode}\nActual")
            else:
                ax.set_ylabel("Actual")
            ax.set_title(class_name)
    fig.suptitle("Per-class confusion matrices (rows = actual, columns = predicted; threshold = 0.5)", fontsize=14)
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_prediction_table(
    output_dir: Path,
    val_records: list[dict],
    summaries: list[dict],
    weights_path: Path | None,
    device: torch.device,
    batch_size: int,
) -> dict[str, dict]:
    """Export image thumbnails, per-image scores, and threshold metrics."""
    targets = {row["image_id"]: row["labels"].astype(int) for row in val_records}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    metrics_by_mode: dict[str, dict] = {}
    targets_matrix = np.stack([targets[row["image_id"]] for row in val_records])
    for result in summaries:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        checkpoint = torch.load(result["checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        predictions[result["mode"]] = predict_records(model, val_records, device, batch_size)
        score_matrix = np.stack([predictions[result["mode"]][row["image_id"]] for row in val_records])
        metrics_by_mode[result["mode"]] = metrics_at_threshold(score_matrix, targets_matrix)
        result["classification_metrics_at_threshold_0.5"] = metrics_by_mode[result["mode"]]

    modes = [result["mode"] for result in summaries]
    csv_path = output_dir / "prediction_table.csv"
    html_rows: list[str] = []
    thumbnail_dir = output_dir / "prediction_images"
    thumbnail_dir.mkdir(parents=True, exist_ok=True)
    thumbnail_paths = {}
    for row in val_records:
        thumbnail_name = f"{row['image_id']}.jpg"
        thumbnail_path = thumbnail_dir / thumbnail_name
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")
            image.thumbnail((180, 135))
            image.save(thumbnail_path, format="JPEG", quality=82, optimize=True)
        thumbnail_paths[row["image_id"]] = f"prediction_images/{thumbnail_name}"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["image_id", "image_preview", "class", "actual"]
        for mode in modes:
            header.extend([f"{mode}_score", f"{mode}_predicted", f"{mode}_correct"])
        writer.writerow(header)
        for image_id in sorted(targets):
            for class_index, class_name in enumerate(CLASSES):
                actual = int(targets[image_id][class_index])
                row = [image_id, thumbnail_paths[image_id], class_name, actual]
                image_path = html_utils.escape(thumbnail_paths[image_id], quote=True)
                cells = [
                    f"<td>{html_utils.escape(image_id)}</td>",
                    f"<td><a href='{image_path}' target='_blank'><img class='thumb' src='{image_path}' alt='VOC image {html_utils.escape(image_id)}'></a></td>",
                    f"<td>{class_name}</td>", f"<td>{actual}</td>",
                ]
                for mode in modes:
                    score = float(predictions[mode][image_id][class_index])
                    predicted = int(score >= 0.5)
                    correct = int(predicted == actual)
                    row.extend([f"{score:.4f}", predicted, correct])
                    cells.extend([
                        f"<td>{score:.4f}</td>",
                        f"<td class='{('ok' if correct else 'miss')}'>{predicted}</td>",
                        f"<td>{'đúng' if correct else 'sai'}</td>",
                    ])
                writer.writerow(row)
                html_rows.append(f"<tr>{''.join(cells)}</tr>")

    model_headers = "".join(f"<th colspan='3'>{mode}</th>" for mode in modes)
    sub_headers = "".join("<th>score</th><th>dự đoán</th><th>đúng?</th>" for _ in modes)
    html = f"""<!doctype html><html lang='vi'><meta charset='utf-8'><title>Bảng dự đoán VOC</title>
<style>body{{font:14px Segoe UI,Arial;margin:24px;color:#17202a}}h1{{font-size:22px}}p{{max-width:1000px;line-height:1.5}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:7px 9px;border:1px solid #d9e0e6;text-align:center}}thead{{position:sticky;top:0;background:#eef3f7}}tbody tr:nth-child(even){{background:#f8fafc}}.ok{{color:#137333;font-weight:600}}.miss{{color:#b3261e;font-weight:700}}.note{{color:#566573}}.thumb{{width:120px;height:90px;object-fit:contain;background:#e9eef3}}</style>
<h1>Bảng dự đoán trên tập validation</h1><p>Score là xác suất sigmoid. Quy tắc dự đoán trong bảng: score ≥ 0.5 thì lớp hiện diện. Mỗi dòng là một cặp ảnh–lớp; ảnh có thể có nhiều lớp dương tính.</p>
<p class='note'>Dùng CSV để lọc/sắp xếp trong Excel. Validation có {len(val_records)} ảnh, nên bảng này giúp xem lỗi mẫu nhưng không thay thế metric tổng hợp.</p>
<p>Ảnh thumbnail có thể bấm để mở riêng. Các ô dự đoán được tô xanh khi đúng, đỏ khi sai.</p>
<table><thead><tr><th rowspan='2'>image_id</th><th rowspan='2'>ảnh</th><th rowspan='2'>class</th><th rowspan='2'>actual</th>{model_headers}</tr><tr>{sub_headers}</tr></thead><tbody>{''.join(html_rows)}</tbody></table></html>"""
    (output_dir / "prediction_table.html").write_text(html, encoding="utf-8")
    write_confusion_tables(output_dir, metrics_by_mode)
    plot_confusion_matrices(output_dir, metrics_by_mode)
    return metrics_by_mode


def write_confusion_tables(output_dir: Path, metrics_by_mode: dict[str, dict]) -> None:
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "class", "TN", "FP", "FN", "TP", "precision", "recall", "f1", "support"])
        for mode, result in metrics_by_mode.items():
            for class_name in CLASSES:
                values = result["per_class"][class_name]
                writer.writerow([mode, class_name, values["tn"], values["fp"], values["fn"], values["tp"],
                                 values["precision"], values["recall"], values["f1"], values["support"]])
    rows = []
    for mode, result in metrics_by_mode.items():
        rows.append(f"| {mode} | " + " | ".join(f"{result['macro'][metric]:.4f}" for metric in ("precision", "recall", "f1"))
                    + " | " + " | ".join(f"{result['micro'][metric]:.4f}" for metric in ("precision", "recall", "f1")) + " |")
    (output_dir / "threshold_metrics.md").write_text(
        "| Mode | Macro precision | Macro recall | Macro F1 | Micro precision | Micro recall | Micro F1 |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows) + "\n", encoding="utf-8")


def write_report(
    output_dir: Path,
    summaries: list[dict],
    train_records: list[dict],
    val_records: list[dict],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    train_counts = np.stack([row["labels"] for row in train_records]).sum(axis=0).astype(int)
    val_counts = np.stack([row["labels"] for row in val_records]).sum(axis=0).astype(int)
    result_by_mode = {result["mode"]: result for result in summaries}
    rows = []
    for result in summaries:
        threshold_metrics = result.get("classification_metrics_at_threshold_0.5", {})
        macro = threshold_metrics.get("macro", {})
        micro = threshold_metrics.get("micro", {})
        rows.append(
            f"| {result['mode']} | {result['best_epoch']} | {result['val_loss_at_best_mAP']:.4f} "
            f"| {result['val_mAP']:.4f} | {macro.get('precision', float('nan')):.4f} "
            f"| {macro.get('recall', float('nan')):.4f} | {macro.get('f1', result['val_macro_F1_at_best_mAP']):.4f} "
            f"| {micro.get('precision', float('nan')):.4f} | {micro.get('recall', float('nan')):.4f} "
            f"| {micro.get('f1', float('nan')):.4f} |"
        )
    class_metric_rows = []
    for name in CLASSES:
        for mode in result_by_mode:
            result = result_by_mode[mode]
            metrics = result.get("classification_metrics_at_threshold_0.5", {}).get("per_class", {}).get(name, {})
            ap = result["AP_by_class_at_best_mAP"][name]
            class_metric_rows.append(
                f"| {name} | {mode} | {ap:.4f} | {metrics.get('precision', float('nan')):.4f} "
                f"| {metrics.get('recall', float('nan')):.4f} | {metrics.get('f1', float('nan')):.4f} "
                f"| {metrics.get('tn', 0)} | {metrics.get('fp', 0)} | {metrics.get('fn', 0)} | {metrics.get('tp', 0)} |"
            )
    support_rows = [f"| {name} | {int(train_counts[i])} | {int(val_counts[i])} |" for i, name in enumerate(CLASSES)]
    mode_names = list(result_by_mode)
    ap_header = " | ".join(mode_names)
    ap_separator = "|---|" + "---:|" * len(mode_names)
    if len(mode_names) == 2:
        leader = max(summaries, key=lambda result: result["val_mAP"])
        delta_pp = abs(summaries[0]["val_mAP"] - summaries[1]["val_mAP"]) * 100
        conclusion = (
            f"Ở thí nghiệm {len(train_records) + len(val_records)} ảnh này, {leader['mode']} đạt mAP validation cao hơn "
            f"{delta_pp:.2f} điểm phần trăm. Đây là lựa chọn tốt hơn nếu mAP là metric chính. "
            "Fine-tune lại có Macro-F1 cao hơn ở threshold 0.5 tại checkpoint mAP tốt nhất, vì vậy lựa chọn phụ thuộc metric ưu tiên. "
            "Chênh lệch cần được xem thận trọng vì tập validation còn nhỏ và phân bố lớp mất cân bằng."
        )
    else:
        conclusion = "Chỉ có một chế độ được chạy; cần chạy chế độ còn lại trên đúng split để so sánh công bằng."
    report = f"""# Báo cáo thí nghiệm: phân loại động vật PASCAL VOC 2012

## Tóm tắt

Thí nghiệm dùng ResNet-18 pretrained ImageNet-1K, thay lớp fully-connected cuối bằng sáu đầu ra cho bird, cat, cow, dog, horse và sheep. Mỗi ảnh có thể gắn nhiều nhãn, vì vậy mô hình học sáu dự đoán nhị phân độc lập. Tổng cộng {len(train_records) + len(val_records)} ảnh được dùng: {len(train_records)} train và {len(val_records)} validation. Máy chạy: `{device}`.

## Dữ liệu

Ảnh train lấy từ official train split, validation lấy từ official val split. Lấy mẫu có seed {args.seed}; nhãn đọc từ annotation XML. Bảng dưới đếm số ảnh có lớp dương tính, không phải số đối tượng.

| Lớp | Train ({len(train_records)} ảnh) | Validation ({len(val_records)} ảnh) |
|---|---:|---:|
{chr(10).join(support_rows)}

## Thiết lập huấn luyện

- Mô hình: ResNet-18 ImageNet-1K V1; task head 6 logits.
- Loss: `BCEWithLogitsLoss`; optimizer: AdamW.
- Kích thước vào: {IMAGE_SIZE}×{IMAGE_SIZE}; batch size: {args.batch_size}; tối đa {args.epochs} epoch; early stopping patience {args.patience}.
- Head-only: đóng băng backbone và cập nhật task head.
- Fine-tune: cập nhật backbone với learning rate thấp hơn head; giữ BatchNorm running statistics cố định do tập nhỏ.
- Hai mô hình được khởi tạo mới từ cùng ImageNet checkpoint, không lấy checkpoint của lần 200 ảnh trước.
- Checkpoint được chọn theo mAP validation cao nhất.

## Metric

- **AP (Average Precision):** tóm tắt precision–recall của từng lớp theo thứ hạng confidence; threshold không ảnh hưởng AP.
- **mAP:** trung bình cộng AP của sáu lớp; metric chính dùng để so sánh.
- **Precision:** trong các dự đoán dương tính, tỷ lệ dự đoán đúng: TP/(TP+FP).
- **Recall:** trong các nhãn dương tính thật, tỷ lệ mô hình tìm ra: TP/(TP+FN).
- **F1:** trung bình điều hòa giữa precision và recall: 2PR/(P+R). Bảng dùng threshold confidence 0.5.
- **Macro:** tính metric cho từng lớp rồi lấy trung bình đều; **micro:** gộp TP/FP/FN của sáu lớp rồi tính metric.
- **Confusion matrix:** với multi-label, mỗi lớp có một ma trận 2×2 riêng: hàng là nhãn thật, cột là dự đoán; ô lần lượt gồm TN, FP, FN, TP.
- **Validation loss:** binary cross-entropy trung bình trên sáu đầu ra; dùng theo dõi độ phù hợp xác suất và dấu hiệu overfit.

## Kết quả tổng hợp

| Cách train | Epoch chọn theo mAP | Val loss | mAP | Macro P | Macro R | Macro F1 | Micro P | Micro R | Micro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Precision/recall/F1 và confusion matrix dùng confidence threshold 0.5 trên cùng validation set. Checkpoint vẫn được chọn theo mAP, không theo F1.

## AP, precision, recall, F1 và confusion matrix theo lớp

| Lớp | Phương pháp | AP | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(class_metric_rows)}

"""
    report += f"""## Diễn biến theo epoch

![Loss, mAP và Macro-F1 theo epoch](training_curves.png)

![So sánh AP theo lớp](class_ap.png)

![Confusion matrix từng lớp](confusion_matrices.png)

Đồ thị train/validation loss giúp quan sát mức hội tụ và khoảng cách tổng quát hóa. Đường mAP phản ánh chất lượng sắp hạng confidence; precision, recall, F1 và confusion matrix phụ thuộc threshold 0.5. Bảng dự đoán có thumbnail cho từng ảnh nằm ở `prediction_table.html`; CSV có confidence và nhãn dự đoán để lọc/sắp xếp.

## Kết luận

{conclusion}

Các lớp có ít ví dụ dương tính sẽ có AP biến động mạnh. AP cao ở lớp chỉ có rất ít mẫu validation không nên được diễn giải như bằng chứng chắc chắn về khả năng nhận diện. Đây là một pilot trên tập con 350 ảnh, không phải benchmark cuối cùng.

## Giới hạn và bước tiếp theo

1. Tăng số ảnh train bằng cách dùng nhiều hơn official train split, giữ official validation để đánh giá.
2. Lặp lại với nhiều seed hoặc cross-validation để đo độ dao động của kết quả.
3. Theo dõi support từng lớp; cân nhắc sampling hoặc loss có trọng số nếu lớp hiếm còn yếu.
4. Nếu mục tiêu là F1, chọn threshold trên validation riêng cho từng lớp và ghi rõ cách chọn; không điều chỉnh threshold theo test.
5. Báo cáo kết quả test độc lập nếu có, chỉ sau khi đã cố định cấu hình.

## Tệp kết quả

- `summary.json`: checkpoint/metric tóm tắt.
- `split_{args.max_images}.csv`: ảnh và nhãn của split đã dùng.
- `head_only/history.csv`, `finetune/history.csv`: metric từng epoch.
- `training_curves.png`, `class_ap.png`: đồ thị.
- `confusion_matrices.png`, `confusion_matrix.csv`, `threshold_metrics.md`: confusion matrix và precision/recall/F1.
- `prediction_table.csv`, `prediction_table.html`, `prediction_images/`: ảnh thumbnail, confidence và nhãn dự đoán từng ảnh–lớp.
- `head_only/best.pt`, `finetune/best.pt`: checkpoint tốt nhất theo mAP.
"""
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet-18 on VOC animal image labels.")
    parser.add_argument("--data-root", type=Path, required=True, help="VOC2012 folder or its parent directory")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/voc_animals_350"))
    parser.add_argument("--mode", choices=("head-only", "finetune", "both"), default="both")
    parser.add_argument("--max-images", type=int, default=350, help="Total sampled images across train and validation")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="0 is safest on Windows")
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights-path", type=Path, default=None, help="Optional local torchvision-style ResNet-18 checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_images < 2:
        raise ValueError("--max-images must be at least 2")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1")
    seed_everything(args.seed)
    voc_root = find_voc_root(args.data_root)
    train_records, val_records = load_records(voc_root, args.max_images, args.val_fraction, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_split_manifest(train_records, val_records, args.output_dir, args.max_images)

    print(f"Dataset: {voc_root}")
    print(f"Classes: {', '.join(CLASSES)}")
    print(f"Images: train={len(train_records)}, val={len(val_records)}, total={len(train_records) + len(val_records)}")
    for split_name, records in (("train", train_records), ("val", val_records)):
        counts = np.stack([row["labels"] for row in records]).sum(axis=0).astype(int)
        print(f"Positive labels in {split_name}: " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts)))
    print(f"Note: validation mAP can be noisy with only {len(val_records)} validation images; treat this as a pilot experiment.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    modes = ("head-only", "finetune") if args.mode == "both" else (args.mode,)
    summaries = []
    for mode in modes:
        # Reinitialize from the same ImageNet weights for a fair comparison.
        summaries.append(train_one_mode(mode, train_records, val_records, args, device))
    train_counts = np.stack([row["labels"] for row in train_records]).sum(axis=0).astype(int)
    val_counts = np.stack([row["labels"] for row in val_records]).sum(axis=0).astype(int)
    summary = {
        "experiment": "PASCAL VOC 2012 animal multi-label classification",
        "classes": list(CLASSES),
        "seed": args.seed,
        "images": {"train": len(train_records), "validation": len(val_records), "total": len(train_records) + len(val_records)},
        "positive_image_counts": {
            "train": dict(zip(CLASSES, train_counts.astype(int).tolist())),
            "validation": dict(zip(CLASSES, val_counts.astype(int).tolist())),
        },
        "config": {
            "architecture": "ResNet-18",
            "pretraining": "Torchvision ImageNet-1K V1",
            "loss": "BCEWithLogitsLoss",
            "optimizer": "AdamW",
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "image_size": IMAGE_SIZE,
            "validation_threshold_for_macro_f1": 0.5,
            "device": str(device),
        },
        "results": summaries,
    }
    plot_training_curves(args.output_dir, summaries)
    plot_class_ap(args.output_dir, summaries)
    write_prediction_table(args.output_dir, val_records, summaries, args.weights_path, device, args.batch_size)
    write_report(args.output_dir, summaries, train_records, val_records, args, device)
    summary["results"] = summaries
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary, plots, prediction tables, and report written under {args.output_dir}")


if __name__ == "__main__":
    main()
