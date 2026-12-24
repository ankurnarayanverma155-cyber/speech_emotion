"""Train a CPU-friendly 1D CNN on a speaker-disjoint RAVDESS split."""
import argparse
import copy
import csv
import json
from collections import Counter
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader

from audio_features import extract_features, load_wav
from model import EmotionCNN, collate_examples
from prepare_dataset import EMOTIONS

ROOT = Path(__file__).resolve().parent
SEED = 42
CLASS_IDS = list(range(len(EMOTIONS)))


def load_dataset(dataset):
    with ZipFile(dataset) as archive:
        with TextIOWrapper(archive.open("metadata.csv"), encoding="utf-8") as stream:
            manifest = list(csv.DictReader(stream))
        splits = {part: [] for part in ("train", "validation", "test")}
        for row in manifest:
            waveform = load_wav(BytesIO(archive.read(row["file"])))
            features = extract_features(waveform)
            splits[row["split"]].append((features, EMOTIONS.index(row["emotion"]), row))
    actors = {part: {row["actor"] for _, _, row in records} for part, records in splits.items()}
    if sum(map(len, actors.values())) != len(set.union(*actors.values())):
        raise ValueError("Actor IDs overlap across splits.")
    if {part: len(rows) for part, rows in splits.items()} != {"train": 960, "validation": 240, "test": 240}:
        raise ValueError("Expected the full project dataset and its fixed actor splits.")
    return splits


def loader(records, mean, scale, shuffle=False):
    examples = [((features - mean) / scale, label) for features, label, _ in records]
    return DataLoader(examples, batch_size=48, shuffle=shuffle, collate_fn=collate_examples)


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    labels, predictions, scores = [], [], []
    for features, mask, target in batches:
        probability = model(features, mask).softmax(dim=1)
        labels.extend(target.tolist())
        predictions.extend(probability.argmax(dim=1).tolist())
        scores.extend(probability.max(dim=1).values.tolist())
    return labels, predictions, scores


def augment(features, mask):
    time = torch.arange(features.shape[-1])[None, None, :]
    starts = (torch.rand((len(features), 1, 1)) * mask.sum(dim=-1, keepdim=True)).long()
    gaps = (time >= starts) & (time < starts + 12)
    return (features + 0.025 * torch.randn_like(features)).masked_fill(gaps | ~mask, 0)


def save_results(output, history, best_epoch, actual, predicted, scores, test_rows):
    metrics = classification_report(
        actual, predicted, labels=CLASS_IDS, target_names=EMOTIONS, output_dict=True, zero_division=0,
    )
    report = {
        "best_epoch": best_epoch, "train_size": 960, "validation_size": 240, "test_size": 240,
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=CLASS_IDS, average="macro", zero_division=0),
        "majority_baseline_accuracy": max(Counter(actual).values()) / len(actual),
        "classification_report": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "actor", "actual", "predicted", "softmax_score"])
        for (_, _, row), target, prediction, score in zip(test_rows, actual, predicted, scores, strict=True):
            writer.writerow([row["file"], row["actor"], EMOTIONS[target], EMOTIONS[prediction], f"{score:.6f}"])
    with (output / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "training_loss", "validation_macro_f1"])
        writer.writerows(history)
    fig, ax = plt.subplots(figsize=(8, 6.6), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=CLASS_IDS, display_labels=EMOTIONS, cmap="Blues", colorbar=False, ax=ax,
        xticks_rotation=36,
    )
    ax.set_title("Speech emotion CNN · held-out actors")
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(json.dumps({name: report[name] for name in ("best_epoch", "accuracy", "macro_f1")}), flush=True)


def train(dataset, output, epochs, threads):
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    splits = load_dataset(dataset)
    train_frames = np.concatenate([features for features, _, _ in splits["train"]])
    mean = train_frames.mean(axis=0)
    scale = train_frames.std(axis=0).clip(min=1e-4)
    train_batches = loader(splits["train"], mean, scale, shuffle=True)
    val_batches = loader(splits["validation"], mean, scale)
    model = EmotionCNN()
    class_counts = torch.bincount(torch.tensor([label for _, label, _ in splits["train"]]))
    criterion = nn.CrossEntropyLoss(weight=(class_counts.max() / class_counts).sqrt())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for features, mask, target in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(augment(features, mask), mask), target)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(target)
        scheduler.step()
        actual, predicted, _ = evaluate(model, val_batches)
        val_f1 = f1_score(actual, predicted, labels=CLASS_IDS, average="macro", zero_division=0)
        train_loss = loss_sum / len(splits["train"])
        history.append((epoch, train_loss, val_f1))
        print(f"Epoch {epoch:02d} | training loss {train_loss:.4f} | validation macro F1 {val_f1:.4f}", flush=True)
        if val_f1 > best_score:
            best_score, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())

    output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "mean": torch.from_numpy(mean),
        "scale": torch.from_numpy(scale),
        "emotions": list(EMOTIONS),
    }, output / "speech_emotion_cnn.pt")
    model.load_state_dict(best_state)
    actual, predicted, scores = evaluate(model, loader(splits["test"], mean, scale))
    save_results(output, history, best_epoch, actual, predicted, scores, splits["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epochs and threads must be positive.")
    train(args.dataset, args.output, args.epochs, args.threads)
