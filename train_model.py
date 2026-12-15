from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
from citracare.classifier import (
    MOBILENET_FEATURE_VERSION,
    MOBILENET_IMAGE_SIZE,
    MODEL_FILENAME,
    extract_features as extract_image_features,
    predict_from_similar_examples,
)
from citracare.object_recognition import (
    extract_image_embedding,
    load_object_recognizer,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, PredefinedSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "validation", "test")
LABEL_ALIASES = {
    "healthy": "healthy",
    "sehat": "healthy",
    "citrus_healthy": "healthy",
    "canker": "canker",
    "citrus_canker": "canker",
    "black_spot": "black_spot",
    "blackspot": "black_spot",
    "citrus_black_spot": "black_spot",
    "greening": "greening",
    "citrus_greening": "greening",
    "scab": "scab",
    "citrus_scab": "scab",
}
CLASS_ORDER = ["healthy", "canker", "black_spot", "greening", "scab"]


def normalize_label(folder_name: str) -> str:
    normalized = folder_name.strip().lower().replace(" ", "_").replace("-", "_")
    return LABEL_ALIASES.get(normalized, normalized)


def discover_classes(split_dir: Path) -> dict[str, Path]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Folder split tidak ditemukan: {split_dir}")

    class_dirs: dict[str, Path] = {}
    for folder in sorted(split_dir.iterdir()):
        if not folder.is_dir():
            continue
        label = normalize_label(folder.name)
        if not label or label in class_dirs:
            raise ValueError(
                f"Folder kelas kosong atau nama kelas duplikat setelah normalisasi: {folder}"
            )
        class_dirs[label] = folder
    return class_dirs


def list_image_files(class_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def extract_features(image_path: Path) -> np.ndarray:
    try:
        with Image.open(image_path) as source:
            return extract_image_features(source)
    except Exception as exc:
        raise ValueError(f"Gambar tidak bisa dibaca: {image_path}") from exc


def extract_mobilenet_features(image_path: Path, recognizer) -> np.ndarray:
    try:
        with Image.open(image_path) as source:
            return extract_image_embedding(source, recognizer)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Gambar tidak bisa dibaca: {image_path}") from exc


def load_split(
    split_name: str,
    class_dirs: dict[str, Path],
    feature_extractor: Callable[[Path], np.ndarray] = extract_features,
) -> tuple[np.ndarray, np.ndarray, list[Path], dict[str, int]]:
    features: list[np.ndarray] = []
    labels: list[str] = []
    paths: list[Path] = []
    counts: dict[str, int] = {}

    for label, class_dir in class_dirs.items():
        image_paths = list_image_files(class_dir)
        if not image_paths:
            raise ValueError(
                f"Tidak ada gambar yang didukung di dataset/{split_name}/{class_dir.name}"
            )
        counts[label] = len(image_paths)
        for image_path in image_paths:
            features.append(feature_extractor(image_path))
            labels.append(label)
            paths.append(image_path)

    if not features:
        raise ValueError(f"Tidak ada gambar yang bisa digunakan di dataset/{split_name}")
    return np.vstack(features), np.asarray(labels), paths, counts


def load_additional_training_data(
    data_root: Path,
    class_names: list[str],
    feature_extractor: Callable[[Path], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[Path], dict[str, int]]:
    class_dirs = discover_classes(data_root)
    unknown_classes = sorted(set(class_dirs) - set(class_names))
    if unknown_classes:
        raise ValueError(
            "Foto tambahan berisi kelas yang tidak ada pada dataset utama: "
            f"{', '.join(unknown_classes)}."
        )
    populated_class_dirs = {
        label: class_dir
        for label, class_dir in class_dirs.items()
        if list_image_files(class_dir)
    }
    if not populated_class_dirs:
        raise ValueError(
            f"Tidak ada foto tambahan yang didukung di {data_root}."
        )
    return load_split(
        "additional training", populated_class_dirs, feature_extractor
    )


def _minimum_class_recall(
    y_true: np.ndarray,
    y_predicted: np.ndarray,
    class_names: list[str],
) -> float:
    recalls = recall_score(
        y_true,
        y_predicted,
        labels=class_names,
        average=None,
        zero_division=0,
    )
    return float(np.min(recalls))


def validate_no_cross_split_duplicates(
    split_paths: dict[str, list[Path]],
) -> None:
    seen_hashes: dict[str, tuple[str, Path]] = {}
    perceptual_hashes: list[tuple[str, Path, int, np.ndarray]] = []
    for split_name, paths in split_paths.items():
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            previous = seen_hashes.get(digest)
            if previous is not None and previous[0] != split_name:
                raise ValueError(
                    "File gambar identik ada pada lebih dari satu split: "
                    f"{previous[1]} ({previous[0]}) dan {path} ({split_name}). "
                    "Pindahkan salinannya agar gambar hanya ada pada satu split."
                )
            seen_hashes[digest] = (split_name, path)

            with Image.open(path) as source:
                gray_image = ImageOps.exif_transpose(source).convert("L")
                pixels = np.asarray(gray_image.resize((32, 32)), dtype=np.float32)
                comparison_pixels = np.asarray(
                    gray_image.resize((64, 64)), dtype=np.float32
                ) / 255.0
            dct = cv2.dct(pixels)
            low_frequency = dct[:8, :8]
            median = float(np.median(low_frequency[1:, :]))
            perceptual_hash = sum(
                1 << index
                for index, value in enumerate(low_frequency.flat)
                if value > median
            )
            for prior_split, prior_path, prior_hash, prior_pixels in perceptual_hashes:
                is_near_duplicate = (
                    (perceptual_hash ^ prior_hash).bit_count() <= 3
                    and float(np.mean(np.abs(comparison_pixels - prior_pixels))) <= 0.03
                )
                if prior_split != split_name and is_near_duplicate:
                    raise ValueError(
                        "gambar identik atau sangat mirip ada pada lebih dari satu split: "
                        f"{prior_path} ({prior_split}) dan {path} ({split_name}). "
                        "Simpan gambar tersebut hanya pada satu split."
                    )
            perceptual_hashes.append(
                (split_name, path, perceptual_hash, comparison_pixels)
            )


def group_similar_images(
    image_paths: list[Path],
    image_labels: list[str],
    allow_cross_class_near_duplicates: bool = False,
) -> list[list[int]]:
    parents = list(range(len(image_paths)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    seen_hashes: dict[str, list[int]] = {}
    fingerprints: list[tuple[int, int, np.ndarray]] = []
    for index, path in enumerate(image_paths):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for previous_index in seen_hashes.get(digest, []):
            if image_labels[previous_index] != image_labels[index]:
                if not allow_cross_class_near_duplicates:
                    raise ValueError(
                        "Gambar duplikat memiliki label kelas berbeda: "
                        f"{image_paths[previous_index]} ({image_labels[previous_index]}) "
                        f"dan {path} ({image_labels[index]}). Periksa label sebelum training."
                    )
            else:
                union(previous_index, index)
        seen_hashes.setdefault(digest, []).append(index)

        with Image.open(path) as source:
            gray_image = ImageOps.exif_transpose(source).convert("L")
            pixels = np.asarray(gray_image.resize((32, 32)), dtype=np.float32)
            comparison_pixels = np.asarray(
                gray_image.resize((64, 64)), dtype=np.float32
            ) / 255.0
        low_frequency = cv2.dct(pixels)[:8, :8]
        median = float(np.median(low_frequency[1:, :]))
        perceptual_hash = sum(
            1 << bit
            for bit, value in enumerate(low_frequency.flat)
            if value > median
        )
        for previous_index, previous_hash, previous_pixels in fingerprints:
            is_near_duplicate = (
                (perceptual_hash ^ previous_hash).bit_count() <= 3
                and float(np.mean(np.abs(comparison_pixels - previous_pixels)))
                <= 0.03
            )
            if is_near_duplicate:
                if image_labels[previous_index] != image_labels[index]:
                    if not allow_cross_class_near_duplicates:
                        raise ValueError(
                            "Gambar sangat mirip memiliki label kelas berbeda: "
                            f"{image_paths[previous_index]} ({image_labels[previous_index]}) "
                            f"dan {path} ({image_labels[index]}). Periksa label sebelum training."
                        )
                else:
                    union(previous_index, index)
        fingerprints.append((index, perceptual_hash, comparison_pixels))

    groups: dict[int, list[int]] = {}
    for index in range(len(image_paths)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def load_dataset(
    data_root: Path,
    allow_cross_class_near_duplicates: bool = False,
    feature_extractor: Callable[[Path], np.ndarray] = extract_features,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    list[str],
    dict[str, dict[str, int]],
    dict[str, list[Path]],
]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {data_root}")

    split_dirs = {split: data_root / split for split in SPLITS}
    class_dirs = {split: discover_classes(path) for split, path in split_dirs.items()}
    train_classes = set(class_dirs["train"])
    if not train_classes:
        raise ValueError(f"Tidak ada folder kelas di {split_dirs['train']}")

    for split in ("validation", "test"):
        split_classes = set(class_dirs[split])
        if split_classes != train_classes:
            missing = sorted(train_classes - split_classes)
            extra = sorted(split_classes - train_classes)
            raise ValueError(
                f"Kelas di dataset/{split} harus sama dengan dataset/train. "
                f"Kurang: {missing or '-'}; tambahan: {extra or '-'}."
            )

    class_names = sorted(
        train_classes,
        key=lambda label: (
            CLASS_ORDER.index(label) if label in CLASS_ORDER else len(CLASS_ORDER),
            label,
        ),
    )
    split_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    split_counts: dict[str, dict[str, int]] = {}
    split_paths: dict[str, list[Path]] = {}

    for split in SPLITS:
        X, y, paths, counts = load_split(
            split, class_dirs[split], feature_extractor
        )
        split_data[split] = (X, y)
        split_counts[split] = counts
        split_paths[split] = paths

    if not allow_cross_class_near_duplicates:
        validate_no_cross_split_duplicates(split_paths)
    return split_data, class_names, split_counts, split_paths


def load_class_folder_dataset(
    data_root: Path,
    allow_cross_class_near_duplicates: bool = False,
    feature_extractor: Callable[[Path], np.ndarray] = extract_features,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    list[str],
    dict[str, dict[str, int]],
    dict[str, list[Path]],
]:
    class_dirs = discover_classes(data_root)
    if not class_dirs:
        raise ValueError(f"Tidak ada folder kelas di {data_root}")

    class_names = sorted(
        class_dirs,
        key=lambda label: (
            CLASS_ORDER.index(label) if label in CLASS_ORDER else len(CLASS_ORDER),
            label,
        ),
    )
    image_paths_by_class = {
        label: list_image_files(class_dirs[label]) for label in class_names
    }
    all_image_paths = [
        path for label in class_names for path in image_paths_by_class[label]
    ]
    all_image_labels = [
        label for label in class_names for _ in image_paths_by_class[label]
    ]
    image_groups = group_similar_images(
        all_image_paths,
        all_image_labels,
        allow_cross_class_near_duplicates=allow_cross_class_near_duplicates,
    )
    groups_by_class: dict[str, list[list[Path]]] = {
        label: [] for label in class_names
    }
    for group in image_groups:
        label = all_image_labels[group[0]]
        groups_by_class[label].append([all_image_paths[index] for index in group])

    split_features: dict[str, list[np.ndarray]] = {
        split: [] for split in SPLITS
    }
    split_labels: dict[str, list[str]] = {split: [] for split in SPLITS}
    split_paths: dict[str, list[Path]] = {split: [] for split in SPLITS}
    split_counts: dict[str, dict[str, int]] = {split: {} for split in SPLITS}

    for label in class_names:
        image_groups_for_class = groups_by_class[label]
        if len(image_groups_for_class) < 4:
            raise ValueError(
                f"Kelas {class_dirs[label].name} memerlukan minimal 4 grup gambar "
                "unik untuk pembagian train/validation/test."
            )
        image_paths = [
            path for group in image_groups_for_class for path in group
        ]
        features = np.vstack(
            [feature_extractor(path) for path in image_paths]
        )
        group_indices = np.arange(len(image_groups_for_class))
        train_groups, holdout_groups = train_test_split(
            group_indices, test_size=0.30, random_state=42, shuffle=True
        )
        validation_groups, test_groups = train_test_split(
            holdout_groups, test_size=0.50, random_state=42, shuffle=True
        )
        group_offsets: list[np.ndarray] = []
        offset = 0
        for group in image_groups_for_class:
            group_offsets.append(np.arange(offset, offset + len(group)))
            offset += len(group)

        for split, selected_groups in (
            ("train", train_groups),
            ("validation", validation_groups),
            ("test", test_groups),
        ):
            selected_indices = np.concatenate(
                [group_offsets[group_index] for group_index in selected_groups]
            )
            split_features[split].extend(features[selected_indices])
            split_labels[split].extend([label] * len(selected_indices))
            split_paths[split].extend(image_paths[index] for index in selected_indices)
            split_counts[split][label] = len(selected_indices)

    split_data = {
        split: (np.vstack(split_features[split]), np.asarray(split_labels[split]))
        for split in SPLITS
    }
    if not allow_cross_class_near_duplicates:
        validate_no_cross_split_duplicates(split_paths)
    return split_data, class_names, split_counts, split_paths


def train_and_evaluate(
    data_root: Path,
    model_dir: Path,
    split_class_folders: bool = False,
    allow_cross_class_near_duplicates: bool = False,
    extra_train_dir: Path | None = None,
) -> dict:
    started_at = time.time()
    model_assets = Path(__file__).resolve().parent / "models"
    recognizer, _ = load_object_recognizer(
        model_assets / "mobilenetv2-12.onnx",
        model_assets / "imagenet_synset.txt",
    )
    feature_extractor = lambda path: extract_mobilenet_features(
        path, recognizer
    )
    if split_class_folders:
        split_data, class_names, class_counts, split_paths = (
            load_class_folder_dataset(
                data_root,
                allow_cross_class_near_duplicates=allow_cross_class_near_duplicates,
                feature_extractor=feature_extractor,
            )
        )
    else:
        split_data, class_names, class_counts, split_paths = load_dataset(
            data_root,
            allow_cross_class_near_duplicates=allow_cross_class_near_duplicates,
            feature_extractor=feature_extractor,
        )
    X_train, y_train = split_data["train"]
    X_validation, y_validation = split_data["validation"]
    X_test, y_test = split_data["test"]
    if extra_train_dir is not None:
        extra_features, extra_labels, extra_paths, extra_counts = (
            load_additional_training_data(
                extra_train_dir, class_names, feature_extractor
            )
        )
        X_train = np.vstack((X_train, extra_features))
        y_train = np.concatenate((y_train, extra_labels))
        split_paths["train"].extend(extra_paths)
        class_counts["additional_train"] = extra_counts
        class_counts["train"] = {
            label: class_counts["train"].get(label, 0) + extra_counts.get(label, 0)
            for label in class_names
        }
        if not allow_cross_class_near_duplicates:
            validate_no_cross_split_duplicates(split_paths)

    X_selection = np.vstack((X_train, X_validation))
    y_selection = np.concatenate((y_train, y_validation))
    fold_ids = np.concatenate(
        (np.full(len(y_train), -1), np.zeros(len(y_validation), dtype=int))
    )
    validation_split = PredefinedSplit(test_fold=fold_ids)
    min_class_count = int(np.unique(y_selection, return_counts=True)[1].min())
    probability = min_class_count >= 5
    if probability:
        classifier = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(
                estimator=SVC(class_weight="balanced", random_state=42),
                cv=5,
                method="sigmoid",
            ),
        )
        parameter_grid = {
            "calibratedclassifiercv__estimator__C": [0.1, 1, 10]
        }
    else:
        classifier = make_pipeline(
            StandardScaler(),
            SVC(class_weight="balanced", random_state=42),
        )
        parameter_grid = {"svc__C": [0.1, 1, 10]}
    def minimum_class_recall_scorer(estimator, features, labels):
        return _minimum_class_recall(
            labels, estimator.predict(features), class_names
        )

    def select_best_candidate(cv_results):
        minimum_recalls = np.asarray(
            cv_results["mean_test_minimum_class_recall"]
        )
        macro_f1_scores = np.asarray(cv_results["mean_test_macro_f1"])
        best_recall = float(np.max(minimum_recalls))
        candidates = np.flatnonzero(np.isclose(minimum_recalls, best_recall))
        return int(candidates[np.argmax(macro_f1_scores[candidates])])

    search = GridSearchCV(
        classifier,
        parameter_grid,
        scoring={
            "minimum_class_recall": minimum_class_recall_scorer,
            "macro_f1": "f1_macro",
        },
        cv=validation_split,
        n_jobs=1,
        refit=select_best_candidate,
    )
    search.fit(X_selection, y_selection)

    from sklearn.base import clone

    validation_model = clone(search.best_estimator_).fit(X_train, y_train)
    similarity_ks = [
        value
        for value in (1, 3, 5, 7, 9)
        if value <= len(y_train)
    ]
    if not similarity_ks:
        raise ValueError("Dataset train tidak memiliki contoh untuk pencarian kemiripan.")

    similarity_validation_predictions: dict[int, np.ndarray] = {}
    similarity_validation_recalls: dict[int, float] = {}
    similarity_validation_f1: dict[int, float] = {}
    for top_k in similarity_ks:
        predictions = predict_from_similar_examples(
            X_validation,
            X_train,
            y_train,
            class_names,
            top_k,
        )
        predicted_labels = np.asarray(
            [prediction["label"] for prediction in predictions]
        )
        similarity_validation_predictions[top_k] = predicted_labels
        similarity_validation_recalls[top_k] = _minimum_class_recall(
            y_validation,
            predicted_labels,
            class_names,
        )
        similarity_validation_f1[top_k] = float(
            f1_score(
                y_validation,
                predicted_labels,
                labels=class_names,
                average="macro",
                zero_division=0,
            )
        )
    best_similarity_recall = max(similarity_validation_recalls.values())
    best_similarity_ks = [
        top_k
        for top_k in similarity_ks
        if np.isclose(
            similarity_validation_recalls[top_k],
            best_similarity_recall,
        )
    ]
    similarity_top_k = max(
        best_similarity_ks,
        key=lambda top_k: similarity_validation_f1[top_k],
    )
    similarity_validation_predictions_for_best_k = (
        similarity_validation_predictions[similarity_top_k]
    )
    test_similarity_results = predict_from_similar_examples(
        X_test,
        X_train,
        y_train,
        class_names,
        similarity_top_k,
    )
    test_predictions = np.asarray(
        search.best_estimator_.predict(X_test)
    )
    validation_predictions = np.asarray(
        validation_model.predict(X_validation)
    )
    similarity_test_predictions = np.asarray(
        [prediction["label"] for prediction in test_similarity_results]
    )

    validation_report = classification_report(
        y_validation,
        validation_predictions,
        labels=class_names,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report = classification_report(
        y_test,
        test_predictions,
        labels=class_names,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, test_predictions, labels=class_names)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / MODEL_FILENAME
    joblib.dump(
        {
            "model": search.best_estimator_,
            "classes": class_names,
            "image_size": MOBILENET_IMAGE_SIZE,
            "feature_version": MOBILENET_FEATURE_VERSION,
            "similarity_features": np.asarray(X_train, dtype=np.float32),
            "similarity_labels": [str(label) for label in y_train],
            "similarity_paths": [path.name for path in split_paths["train"]],
            "similarity_top_k": similarity_top_k,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        model_path,
    )

    summary = {
        "classes": class_names,
        "class_counts": class_counts,
        "dataset_layout": "class_folders" if split_class_folders else "pre_split",
        "allow_cross_class_near_duplicates": allow_cross_class_near_duplicates,
        "feature_extractor": MOBILENET_FEATURE_VERSION,
        "inference_method": "SVM classifier with cosine-similar training examples",
        "similarity_top_k": similarity_top_k,
        "similarity_selection_validation_minimum_class_recall": best_similarity_recall,
        "similarity_validation_accuracy": float(
            accuracy_score(y_validation, similarity_validation_predictions_for_best_k)
        ),
        "similarity_test_accuracy": float(
            accuracy_score(y_test, similarity_test_predictions)
        ),
        "similarity_test_classification_report": classification_report(
            y_test,
            similarity_test_predictions,
            labels=class_names,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        "probability_scores_available": probability,
        "train_accuracy": float(accuracy_score(y_train, validation_model.predict(X_train))),
        "validation_accuracy": float(accuracy_score(y_validation, validation_predictions)),
        "selection_metric": "maximum minimum per-class SVM recall, tie-broken by macro F1",
        "selection_validation_minimum_class_recall": float(
            search.cv_results_["mean_test_minimum_class_recall"][
                search.best_index_
            ]
        ),
        "validation_minimum_class_recall": float(
            min(validation_report[label]["recall"] for label in class_names)
        ),
        "validation_macro_f1": float(
            f1_score(
                y_validation,
                validation_predictions,
                labels=class_names,
                average="macro",
                zero_division=0,
            )
        ),
        "validation_classification_report": validation_report,
        "test_accuracy": float(accuracy_score(y_test, test_predictions)),
        "test_minimum_class_recall": float(
            min(report[label]["recall"] for label in class_names)
        ),
        "best_params": search.best_params_,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "train_size": len(y_train),
        "validation_size": len(y_validation),
        "test_size": len(y_test),
        "duration_seconds": round(time.time() - started_at, 3),
        "model_path": str(model_path),
    }
    with (model_dir / "training_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix - Dataset Test")
    fig.tight_layout()
    fig.savefig(model_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    test_root = data_root if split_class_folders else data_root / "test"
    pd.DataFrame(
        {
            "image": [
                str(path.relative_to(test_root))
                for path in split_paths["test"]
            ],
            "actual": y_test,
            "predicted": test_predictions,
        }
    ).to_csv(model_dir / "test_predictions.csv", index=False)
    return {
        **summary,
        "y_true_test": y_test.tolist(),
        "y_pred_test": test_predictions.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih classifier MobileNet dari dataset terpisah atau folder kelas."
    )
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Folder utama yang berisi train/, validation/, dan test/ (default: dataset)",
    )
    dataset.add_argument(
        "--source-dir",
        type=Path,
        help="Folder yang langsung berisi subfolder kelas; split 70/15/15 dibuat otomatis",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Folder untuk menyimpan model dan hasil evaluasi (default: models)",
    )
    parser.add_argument(
        "--allow-cross-class-near-duplicates",
        action="store_true",
        help=(
            "Lanjutkan meski gambar sangat mirip memiliki label berbeda; "
            "hasil evaluasi dapat kurang tepercaya"
        ),
    )
    parser.add_argument(
        "--extra-train-dir",
        type=Path,
        default=None,
        help=(
            "Folder foto tambahan berlabel, dengan satu subfolder per kelas; "
            "foto ini hanya ditambahkan ke data train"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.source_dir or args.data_root or Path("dataset")
    metrics = train_and_evaluate(
        data_root,
        args.model_dir,
        split_class_folders=args.source_dir is not None,
        allow_cross_class_near_duplicates=args.allow_cross_class_near_duplicates,
        extra_train_dir=args.extra_train_dir,
    )
    print("\n=== RINGKASAN EVALUASI ===")
    print(f"Kelas: {', '.join(metrics['classes'])}")
    print("Jumlah gambar per kelas:")
    for split, counts in metrics["class_counts"].items():
        print(f"  {split}: {counts}")
    print(f"Akurasi train: {metrics['train_accuracy']:.4f}")
    print(f"Akurasi validation: {metrics['validation_accuracy']:.4f}")
    print(
        "Recall minimum per kelas (validation): "
        f"{metrics['validation_minimum_class_recall']:.4f}"
    )
    print(
        "Recall minimum per kelas (test): "
        f"{metrics['test_minimum_class_recall']:.4f}"
    )
    print(f"Akurasi test: {metrics['test_accuracy']:.4f}")
    print(f"Waktu training: {metrics['duration_seconds']} detik")
    print(f"Parameter terbaik: {metrics['best_params']}")
    print(f"Model disimpan di: {metrics['model_path']}")
    print("\n=== CLASSIFICATION REPORT (TEST) ===")
    print(
        classification_report(
            metrics["y_true_test"],
            metrics["y_pred_test"],
            labels=metrics["classes"],
            target_names=metrics["classes"],
            digits=4,
            zero_division=0,
        )
    )
    print(f"Hasil evaluasi: {args.model_dir / 'training_summary.json'}")
    print(f"Confusion matrix: {args.model_dir / 'confusion_matrix.png'}")
    print(f"Perbandingan prediksi: {args.model_dir / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
