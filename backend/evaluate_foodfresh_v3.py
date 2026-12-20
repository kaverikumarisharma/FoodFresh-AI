"""
Evaluate FoodFresh AI V3 on the labelled FoodFresh_Test_Dataset.
Run from the backend folder with the project's Python environment:
    python evaluate_model.py --dataset "../FoodFresh_Test_Dataset"
If the dataset is still a ZIP:
    python evaluate_model.py --dataset "../FoodFresh_Test_Dataset.zip"

This reports binary Fresh/Spoiled performance. It does NOT measure original
training/validation accuracy, and this small hand-selected dataset is not
necessarily an independent representative test set.
"""
import argparse
import os
import zipfile
import tempfile
from pathlib import Path
from collections import Counter

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("ml_models/freshness_model_v3.h5")
CLASS_NAMES_PATH = Path("ml_models/class_names_v3.txt")
IMAGE_SIZE = (160, 160)

FRESH_CLASSES = {
    "freshapples", "freshbanana", "freshoranges",
    "fresh_bread", "fresh_dairy", "fresh_fruits", "fresh_vegetables"
}
SPOILED_CLASSES = {
    "rottenapples", "rottenbanana", "rottenoranges",
    "spoiled_bread", "spoiled_dairy", "spoiled_fruits", "spoiled_vegetables"
}

def binary_label(class_name):
    name = class_name.strip().lower()
    if name in FRESH_CLASSES:
        return "Fresh"
    if name in SPOILED_CLASSES:
        return "Spoiled"
    raise ValueError(f"Unknown model class: {class_name}")

def preprocess(path):
    with Image.open(path) as image:
        image = image.convert("RGB").resize(IMAGE_SIZE)
        arr = np.asarray(image, dtype=np.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(arr)

def metrics_for(y_true, y_pred, label):
    tp = sum(a == label and b == label for a, b in zip(y_true, y_pred))
    fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
    fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Dataset folder or ZIP file")
    args = parser.parse_args()

    model_path = MODEL_PATH
    names_path = CLASS_NAMES_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path.resolve()}")
    if not names_path.exists():
        raise FileNotFoundError(f"Class names not found: {names_path.resolve()}")

    class_names = [line.strip() for line in names_path.read_text().splitlines() if line.strip()]
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model output count and class_names_v3.txt do not match.")

    dataset_arg = Path(args.dataset)
    temp_dir = None
    if dataset_arg.is_file() and dataset_arg.suffix.lower() == ".zip":
        temp_dir = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(dataset_arg) as zf:
            zf.extractall(temp_dir.name)
        root = Path(temp_dir.name)
    else:
        root = dataset_arg
    if not root.exists():
        raise FileNotFoundError(f"Dataset path not found: {root.resolve()}")

    image_paths = []
    for path in root.rglob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            parts = [p.lower() for p in path.parts]
            if "fresh" in parts:
                actual = "Fresh"
            elif "spoiled" in parts:
                actual = "Spoiled"
            else:
                continue
            image_paths.append((path, actual))

    if not image_paths:
        raise ValueError("No images found in Fresh/Spoiled subfolders.")

    x = np.stack([preprocess(path) for path, _ in image_paths])
    probs = model.predict(x, verbose=0)
    predicted_class_indices = np.argmax(probs, axis=1)
    y_true = [actual for _, actual in image_paths]
    y_pred = [binary_label(class_names[int(i)]) for i in predicted_class_indices]

    accuracy = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    print("\nFOODFRESH AI V3 — TEST DATASET EVALUATION")
    print(f"Images evaluated: {len(y_true)}")
    print(f"Actual distribution: {dict(Counter(y_true))}")
    print(f"Binary test accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\nClass             Precision   Recall      F1-score")
    for label in ("Fresh", "Spoiled"):
        p, r, f = metrics_for(y_true, y_pred, label)
        print(f"{label:<17} {p:.4f}      {r:.4f}      {f:.4f}")
    print("\nConfusion matrix (actual rows; predicted columns)")
    print("                 Pred Fresh  Pred Spoiled")
    for actual in ("Fresh", "Spoiled"):
        fresh = sum(a == actual and b == "Fresh" for a, b in zip(y_true, y_pred))
        spoiled = sum(a == actual and b == "Spoiled" for a, b in zip(y_true, y_pred))
        print(f"Actual {actual:<8} {fresh:>8}      {spoiled:>8}")

    print("\nPer-folder accuracy")
    folders = sorted(set(path.parent.parent.name for path, _ in image_paths))
    for folder in folders:
        indexes = [i for i, (path, _) in enumerate(image_paths) if path.parent.parent.name == folder]
        score = sum(y_true[i] == y_pred[i] for i in indexes) / len(indexes)
        print(f"{folder}: {score*100:.2f}% ({len(indexes)} images)")

    print("\nNOTE: This is binary Fresh/Spoiled evaluation on the supplied sample only.")
    print("It is not original training/validation accuracy and may not represent real-world performance.")
    if temp_dir:
        temp_dir.cleanup()

if __name__ == "__main__":
    main()
