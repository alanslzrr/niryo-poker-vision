"""
Reproducible evaluation of the published ONNX model on the versioned dataset.

The repository has no test set for the published model. This script therefore reports:

    1. Accuracy, confusion matrix and per-class figures on the validation split of ``train.py``
       (stratified 80/20, seed 42), which also selected the checkpoint. The split is rebuilt from
       the sorted file list; the order in which files were listed at training time is not recorded.
    2. The same predictions scored against the labels after ``label_corrections.csv``.
    3. How many validation images have a near-duplicate in the training split.
    4. Latency of ``DiceClassifier.classify`` on the CPU of the current machine.

Outputs in ``results/``: ``published_model.json``, ``latency.json``,
``confusion_matrix_validation.png`` and ``label_errors.png``.

Usage, from the repository root::

    python src/evaluate.py
"""

import argparse
import hashlib
import os
import platform
import subprocess
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from classifier import DiceClassifier
from config import CNN_CONFIDENCE_THRESHOLD, CNN_INPUT_SIZE, DICE_FACES
from dataset import (
    apply_label_corrections,
    capture_timestamps,
    list_images,
    load_label_corrections,
    random_split,
    write_json,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASS_IDS = list(range(len(DICE_FACES)))


def predict(classifier: DiceClassifier, images) -> tuple:
    """Return predicted class indices and softmax confidences, one inference per image."""
    logits = np.concatenate([
        classifier.session.run(
            [classifier.output_name], {classifier.input_name: classifier.preprocess_crop(image)}
        )[0]
        for image in images
    ])
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs.argmax(axis=1), probs.max(axis=1)


def wilson_interval(correct: int, total: int, z: float = 1.96) -> list:
    """95% Wilson score interval for a proportion."""
    p = correct / total
    centre = p + z * z / (2 * total)
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return [round(float((centre - margin) / scale), 4), round(float((centre + margin) / scale), 4)]


def score(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """Accuracy, majority-class baseline, per-class figures and confusion matrix."""
    correct = int((labels == predictions).sum())
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=CLASS_IDS, zero_division=0
    )
    present = support > 0
    return {
        "images": len(labels),
        "correct": correct,
        "accuracy": round(correct / len(labels), 4),
        "accuracy_wilson_95": wilson_interval(correct, len(labels)),
        "majority_class_accuracy": round(int(support.max()) / len(labels), 4),
        "macro_f1": round(float(f1[present].mean()), 4),
        "per_class": {
            face: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, face in enumerate(DICE_FACES)
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=CLASS_IDS).tolist(),
    }


def pixel_vectors(images) -> np.ndarray:
    """Network input size, BGR, 0-255, one flattened row per image."""
    return np.stack([
        cv2.resize(image, CNN_INPUT_SIZE).astype(np.float32).ravel() for image in images
    ])


def mean_absolute_distances(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Mean absolute pixel difference (0-255) between every row and every column."""
    return np.stack([np.abs(columns - row).mean(axis=1) for row in rows])


def duplicate_report(paths, images, labels, predictions, train_idx, val_idx) -> dict:
    """Measure how close each validation image is to the training split.

    The near-duplicate threshold is the smallest distance between an image of the first capture
    day and an image of the last one. Those pairs cannot show the same scene, so a validation
    image closer than that to a training image is counted as a near-duplicate.
    """
    digests = []
    for path in paths:
        with open(path, "rb") as handle:
            digests.append(hashlib.sha256(handle.read()).hexdigest())
    train_digests = {digests[i] for i in train_idx}

    timestamps = capture_timestamps(paths)
    days = np.array(
        [datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat() for t in timestamps]
    )
    first = days == min(days)
    last = days == max(days)

    pixels = pixel_vectors(images)
    threshold = float(mean_absolute_distances(pixels[first], pixels[last]).min())
    val_to_train = mean_absolute_distances(pixels[val_idx], pixels[train_idx])
    nearest = val_to_train.min(axis=1)
    nearest_label = labels[train_idx][val_to_train.argmin(axis=1)]

    same_class = labels[val_idx][:, None] == labels[train_idx][None, :]
    gaps = np.abs(timestamps[val_idx][:, None] - timestamps[train_idx][None, :])
    gaps = np.where(same_class, gaps, np.inf).min(axis=1)

    total = len(val_idx)

    def share(mask) -> dict:
        return {"images": int(mask.sum()), "share": round(float(mask.mean()), 4)}

    near_duplicate = nearest < threshold
    model_correct = predictions[val_idx] == labels[val_idx]
    neighbour_correct = int((nearest_label == labels[val_idx]).sum())
    return {
        "validation_images": total,
        "byte_identical_files_in_dataset": len(paths) - len(set(digests)),
        "byte_identical_to_a_training_file": share(
            np.array([digests[i] in train_digests for i in val_idx])
        ),
        "near_duplicate_threshold_mean_abs_difference": round(threshold, 3),
        "near_duplicate_of_a_training_image": share(near_duplicate),
        "model_on_validation_images_without_near_duplicate": {
            "images": int((~near_duplicate).sum()),
            "correct": int(model_correct[~near_duplicate].sum()),
            "accuracy": round(float(model_correct[~near_duplicate].mean()), 4),
        },
        "same_class_training_image_within_1_s": share(gaps <= 1.0),
        "same_class_training_image_within_5_s": share(gaps <= 5.0),
        "pixel_nearest_neighbour_baseline": {
            "correct": neighbour_correct,
            "accuracy": round(neighbour_correct / total, 4),
        },
    }


def cpu_name() -> str:
    """Best-effort CPU model name."""
    try:
        if platform.system() == "Darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def latency_report(classifier: DiceClassifier, images, repeats: int, warmup: int = 50) -> dict:
    """Time ``classify`` (resize, normalisation, inference, softmax) for one crop per call."""
    samples = []
    for i in range(warmup + repeats):
        crop = images[i % len(images)]
        started = time.perf_counter()
        classifier.classify(crop)
        elapsed = (time.perf_counter() - started) * 1000
        if i >= warmup:
            samples.append(elapsed)
    return {
        "operation": "DiceClassifier.classify, one crop per call, disk reads excluded",
        "calls": repeats,
        "median_ms": round(float(np.median(samples)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "provider": classifier.session.get_providers()[0],
        "cpu": cpu_name(),
        "system": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
    }


def plot_confusion_matrix(matrix: np.ndarray, title: str, path: str) -> None:
    """Save a confusion matrix with counts as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted = "#191919", "#666666"
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    for row in range(len(matrix)):
        for col in range(len(matrix)):
            value = int(matrix[row, col])
            ax.text(
                col, row, str(value), ha="center", va="center", fontsize=12,
                color="#ffffff" if value > 0.5 * matrix.max() else (ink if value else "#b0b0b0"),
            )
    ax.set_xticks(range(len(DICE_FACES)), DICE_FACES, color=ink, fontsize=11)
    ax.set_yticks(range(len(DICE_FACES)), DICE_FACES, color=ink, fontsize=11)
    ax.set_xticks(np.arange(-0.5, len(DICE_FACES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(DICE_FACES)), minor=True)
    ax.grid(which="minor", color="#e2e2e2", linewidth=1)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_color("#e2e2e2")
    ax.set_xlabel("Predicted face", color=muted, fontsize=11)
    ax.set_ylabel("Labelled face", color=muted, fontsize=11)
    ax.set_title(title, color=ink, fontsize=11, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def plot_label_errors(paths, labels, corrected, path: str, per_folder: int = 4) -> None:
    """Show mislabelled captures next to correctly labelled ones from the same folders."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = np.array([
        datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat()
        for t in capture_timestamps(paths)
    ])
    rows = [
        (min(days), labels != corrected, "mislabelled"),
        (max(days), labels == corrected, "correct"),
    ]
    fig, axes = plt.subplots(2, 2 * per_folder, figsize=(2 * per_folder * 1.15, 3.1), dpi=150)
    for row, (day, status, caption) in enumerate(rows):
        for block, face in enumerate(("9", "10")):
            pool = np.flatnonzero((days == day) & status & (labels == DICE_FACES.index(face)))
            picks = pool[np.linspace(0, len(pool) - 1, per_folder).astype(int)]
            for column, index in enumerate(picks):
                ax = axes[row, block * per_folder + column]
                crop = cv2.cvtColor(cv2.imread(paths[index]), cv2.COLOR_BGR2RGB)
                ax.imshow(cv2.resize(crop, (96, 96), interpolation=cv2.INTER_CUBIC))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
                if column == 0:
                    ax.set_title(
                        f"Folder {face}, {day} ({caption})", loc="left", fontsize=8, color="#191919"
                    )
    fig.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.8)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    parser.add_argument("--latency-calls", type=int, default=2000)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    classifier = DiceClassifier()
    if classifier.session is None:
        raise SystemExit(f"Model not found: {classifier.model_path}")

    paths, labels = list_images()
    corrections = load_label_corrections()
    corrected = apply_label_corrections(paths, labels, corrections)
    images = [cv2.imread(path) for path in paths]
    train_idx, val_idx = random_split(labels)
    predictions, confidences = predict(classifier, images)

    names = [f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}" for p in paths]
    accepted = confidences[val_idx] >= CNN_CONFIDENCE_THRESHOLD
    accepted_correct = int((predictions[val_idx] == labels[val_idx])[accepted].sum())
    validation = score(labels[val_idx], predictions[val_idx])

    report = {
        "model": "assets/models/dice_classifier.onnx",
        "split": (
            "random stratified 80/20 split of train.py (seed 42) rebuilt from the sorted file "
            "list; the validation part also selected the checkpoint. This is not a test set."
        ),
        "dataset": {
            "images": len(paths),
            "train": len(train_idx),
            "validation": len(val_idx),
            "classes": {f: int((labels == i).sum()) for i, f in enumerate(DICE_FACES)},
            "corrected_labels": len(corrections),
            "corrected_labels_in_train": int((labels != corrected)[train_idx].sum()),
            "corrected_labels_in_validation": int((labels != corrected)[val_idx].sum()),
        },
        "validation_original_labels": validation,
        "validation_corrected_labels": score(corrected[val_idx], predictions[val_idx]),
        "validation_disagreements": [
            {
                "file": names[i],
                "label": DICE_FACES[labels[i]],
                "corrected_label": DICE_FACES[corrected[i]],
                "prediction": DICE_FACES[predictions[i]],
                "confidence": round(float(confidences[i]), 3),
            }
            for i in val_idx
            if predictions[i] != labels[i] or predictions[i] != corrected[i]
        ],
        "validation_with_confidence_threshold": {
            "threshold": CNN_CONFIDENCE_THRESHOLD,
            "accepted": int(accepted.sum()),
            "accepted_correct_original_labels": accepted_correct,
            "rejected_as_unknown": int((~accepted).sum()),
        },
        "duplicates": duplicate_report(
            paths, images, labels, predictions, train_idx, val_idx
        ),
    }

    write_json(os.path.join(args.output_dir, "published_model.json"), report)
    write_json(
        os.path.join(args.output_dir, "latency.json"),
        latency_report(classifier, [images[i] for i in val_idx], args.latency_calls),
    )
    plot_confusion_matrix(
        np.array(validation["confusion_matrix"]),
        f"Published model, validation split: {validation['correct']} of {validation['images']} "
        "correct\n(original labels; the split also selected the checkpoint)",
        os.path.join(args.output_dir, "confusion_matrix_validation.png"),
    )
    plot_label_errors(
        paths, labels, corrected, os.path.join(args.output_dir, "label_errors.png")
    )

    print(f"Validation accuracy, original labels:  {validation['accuracy']:.1%}")
    print(
        "Validation accuracy, corrected labels: "
        f"{report['validation_corrected_labels']['accuracy']:.1%}"
    )
    print(
        "Validation images with a near-duplicate in training: "
        f"{report['duplicates']['near_duplicate_of_a_training_image']['share']:.1%}"
    )


if __name__ == "__main__":
    main()
