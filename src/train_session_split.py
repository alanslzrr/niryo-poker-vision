"""
Session-based control experiment for the dice classifier.

The published model was selected on a random 80/20 split of all captures, so frames of the same
scene fall on both sides. This script retrains the same architecture with the hyperparameters of
``train.py`` on a partition in which no capture block is shared:

    train       main capture block of 2026-04-09 (the largest one)
    validation  every other capture block of 2026-04-09; selects the checkpoint
    test        all captures of 2026-03-27; evaluated once per seed, after selection

Results are written to ``results/session_split.json``. Neither the published ONNX model nor
``best_model.pth`` is modified, and no weights are saved.

Usage, from the repository root::

    python src/train_session_split.py
"""

import argparse
import copy
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from config import DICE_FACES
from dataset import (
    apply_label_corrections,
    capture_blocks,
    capture_timestamps,
    list_images,
    load_label_corrections,
    write_json,
)
from train import (
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    WEIGHT_DECAY,
    DiceCNN,
    DiceDataset,
    build_train_transform,
    evaluate,
    make_weighted_sampler,
    set_seed,
    train_one_epoch,
)

RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "session_split.json"
)


def session_partition(timestamps: np.ndarray):
    """Return ``(train, val, test)`` index arrays that share no capture block."""
    days = np.array(
        [datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat() for t in timestamps]
    )
    first_day, last_day = min(days), max(days)
    blocks = capture_blocks(timestamps)
    on_last_day = days == last_day
    block_ids, sizes = np.unique(blocks[on_last_day], return_counts=True)
    largest = block_ids[np.argmax(sizes)]
    train = np.flatnonzero(blocks == largest)
    val = np.flatnonzero(on_last_day & (blocks != largest))
    test = np.flatnonzero(days == first_day)
    return train, val, test


def class_counts(labels: np.ndarray) -> dict:
    counts = np.bincount(labels, minlength=len(DICE_FACES))
    return {face: int(n) for face, n in zip(DICE_FACES, counts)}


def run_seed(seed: int, epochs: int, paths, labels, split, device) -> dict:
    """Train once, select the epoch by validation accuracy and evaluate the test session."""
    train_idx, val_idx, test_idx = split
    set_seed(seed)

    def loader(idx, **kwargs):
        subset = [paths[i] for i in idx]
        return DataLoader(
            DiceDataset(subset, labels[idx], transform=kwargs.pop("transform", None)),
            batch_size=BATCH_SIZE,
            **kwargs,
        )

    train_loader = loader(
        train_idx,
        transform=build_train_transform(),
        sampler=make_weighted_sampler(labels[train_idx]),
    )
    val_loader = loader(val_idx, shuffle=False)
    test_loader = loader(test_idx, shuffle=False)

    model = DiceCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_acc, best_epoch, best_state = 0.0, 0, None
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, device)
        _, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    _, _, val_pred, val_true = evaluate(model, val_loader, criterion, device)
    _, _, test_pred, test_true = evaluate(model, test_loader, criterion, device)
    class_ids = list(range(len(DICE_FACES)))
    return {
        "seed": seed,
        "selected_epoch": best_epoch,
        "validation_correct": int((val_pred == val_true).sum()),
        "validation_accuracy": round(float((val_pred == val_true).mean()), 4),
        "test_correct": int((test_pred == test_true).sum()),
        "test_accuracy": round(float((test_pred == test_true).mean()), 4),
        "test_confusion_matrix": confusion_matrix(test_true, test_pred, labels=class_ids).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--output", default=RESULTS_PATH)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    paths, folder_labels = list_images()
    labels = apply_label_corrections(paths, folder_labels, load_label_corrections())
    split = session_partition(capture_timestamps(paths))
    train_idx, val_idx, test_idx = split
    print(f"train={len(train_idx)} validation={len(val_idx)} test={len(test_idx)}")

    runs = []
    started = time.time()
    for seed in args.seeds:
        run = run_seed(seed, args.epochs, paths, labels, split, device)
        runs.append(run)
        print(
            f"seed {seed}: epoch {run['selected_epoch']}, "
            f"validation {run['validation_accuracy']:.1%}, test {run['test_accuracy']:.1%}"
        )

    test_acc = np.array([run["test_accuracy"] for run in runs])
    test_counts = class_counts(labels[test_idx])
    report = {
        "protocol": "no capture block shared between train, validation and test",
        "labels": "assets/dataset/label_corrections.csv applied (affects the test session only)",
        "epochs": args.epochs,
        "split": {
            "train": {"images": len(train_idx), "classes": class_counts(labels[train_idx])},
            "validation": {"images": len(val_idx), "classes": class_counts(labels[val_idx])},
            "test": {"images": len(test_idx), "classes": test_counts},
        },
        "test_majority_class_accuracy": round(max(test_counts.values()) / len(test_idx), 4),
        "test_accuracy_mean": round(float(test_acc.mean()), 4),
        "test_accuracy_min": float(test_acc.min()),
        "test_accuracy_max": float(test_acc.max()),
        "runs": runs,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": f"{platform.system()} {platform.machine()}",
            "duration_s": round(time.time() - started),
        },
    }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
