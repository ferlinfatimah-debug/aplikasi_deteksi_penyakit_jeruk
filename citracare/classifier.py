from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps

from citracare.object_recognition import extract_image_embedding

IMAGE_SIZE = 64
FEATURE_VERSION = "rgb_hsv_pooled_v1"
MOBILENET_IMAGE_SIZE = 224
MOBILENET_FEATURE_VERSION = "mobilenetv2_gap_v1"
MODEL_FILENAME = "citrus_mobilenet_svm.joblib"


def extract_features(image: Image.Image, image_size: int = IMAGE_SIZE) -> np.ndarray:
    prepared = ImageOps.exif_transpose(image).convert("RGB")
    prepared = prepared.resize((image_size, image_size))
    rgb = np.asarray(prepared, dtype=np.uint8)

    rgb_float = rgb.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    def pooled_blocks(channel: np.ndarray) -> np.ndarray:
        return channel.reshape(8, 8, 8, 8).mean(axis=(2, 3)).reshape(-1)

    features = [
        *(pooled_blocks(rgb_float[:, :, index]) for index in range(3)),
        *(pooled_blocks(hsv[:, :, index]) for index in range(3)),
        pooled_blocks(gray),
        rgb_float.mean(axis=(0, 1)),
        rgb_float.std(axis=(0, 1)),
        hsv.mean(axis=(0, 1)),
        hsv.std(axis=(0, 1)),
        np.array(
            [
                np.abs(np.diff(gray, axis=0)).mean(),
                np.abs(np.diff(gray, axis=1)).mean(),
                gray.mean(),
                gray.std(),
            ],
            dtype=np.float32,
        ),
    ]
    return np.concatenate(features).astype(np.float32)


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model terlatih tidak ditemukan: {model_path}. "
            f"Latih classifier terbaru dan simpan sebagai {MODEL_FILENAME}."
        )

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"File model tidak memiliki format bundle yang didukung: {model_path}")

    model = bundle["model"]
    if not hasattr(model, "classes_") or not hasattr(model, "predict"):
        raise ValueError("Objek model tidak memiliki antarmuka classifier yang didukung.")
    feature_version = bundle.get("feature_version")
    if feature_version not in {FEATURE_VERSION, MOBILENET_FEATURE_VERSION}:
        raise ValueError(
            "Versi preprocessing model tidak cocok dengan aplikasi. "
            "Gunakan model yang disimpan oleh train_model.py versi terbaru."
        )
    expected_image_size = (
        MOBILENET_IMAGE_SIZE
        if feature_version == MOBILENET_FEATURE_VERSION
        else IMAGE_SIZE
    )
    if int(bundle.get("image_size", 0)) != expected_image_size:
        raise ValueError(
            f"Ukuran preprocessing model harus "
            f"{expected_image_size}x{expected_image_size}."
        )
    if "similarity_features" in bundle or "similarity_labels" in bundle:
        reference_features = np.asarray(bundle.get("similarity_features"))
        reference_labels = bundle.get("similarity_labels")
        if (
            reference_features.ndim != 2
            or reference_features.shape[1] == 0
            or not np.isfinite(reference_features).all()
            or not isinstance(reference_labels, list)
            or len(reference_labels) != len(reference_features)
            or not reference_labels
        ):
            raise ValueError(
                "Contoh dataset untuk pencarian kemiripan tidak valid."
            )
        if not set(reference_labels).issubset(
            {str(name) for name in model.classes_}
        ):
            raise ValueError(
                "Label contoh kemiripan tidak cocok dengan kelas model."
            )
        reference_paths = bundle.get("similarity_paths")
        if reference_paths is not None and (
            not isinstance(reference_paths, list)
            or len(reference_paths) != len(reference_labels)
            or not all(isinstance(path, str) for path in reference_paths)
        ):
            raise ValueError("Nama file contoh kemiripan tidak valid.")
        top_k = int(bundle.get("similarity_top_k", 0))
        if top_k < 1 or top_k > len(reference_labels):
            raise ValueError("Jumlah contoh kemiripan model tidak valid.")
    return bundle


def predict_from_similar_examples(
    query_features: np.ndarray,
    reference_features: np.ndarray,
    reference_labels: list[str] | np.ndarray,
    class_names: list[str],
    top_k: int,
    reference_paths: list[str] | None = None,
) -> list[dict[str, Any]]:
    queries = np.asarray(query_features, dtype=np.float32)
    references = np.asarray(reference_features, dtype=np.float32)
    labels = np.asarray(reference_labels, dtype=str)
    if (
        queries.ndim != 2
        or references.ndim != 2
        or queries.shape[1] != references.shape[1]
        or not len(queries)
        or not len(references)
        or len(references) != len(labels)
        or not np.isfinite(queries).all()
        or not np.isfinite(references).all()
    ):
        raise ValueError("Fitur foto atau contoh dataset tidak valid.")
    if reference_paths is not None and len(reference_paths) != len(references):
        raise ValueError("Nama file contoh kemiripan tidak sesuai dengan dataset.")
    if top_k < 1 or top_k > len(references):
        raise ValueError("Jumlah contoh terdekat harus sesuai ukuran dataset.")
    if not set(labels).issubset(class_names):
        raise ValueError("Label contoh dataset tidak dikenal oleh model.")

    query_norms = np.linalg.norm(queries, axis=1, keepdims=True)
    reference_norms = np.linalg.norm(references, axis=1, keepdims=True)
    if np.any(query_norms == 0) or np.any(reference_norms == 0):
        raise ValueError("Fitur foto kosong sehingga kemiripan tidak dapat dihitung.")
    cosine_similarities = np.clip(
        (queries / query_norms) @ (references / reference_norms).T,
        -1.0,
        1.0,
    )

    results: list[dict[str, Any]] = []
    for similarities in cosine_similarities:
        neighbor_indices = np.argsort(similarities)[-top_k:][::-1]
        neighbor_weights = np.maximum(similarities[neighbor_indices], 0.0)
        class_weights = {
            class_name: float(
                neighbor_weights[labels[neighbor_indices] == class_name].sum()
            )
            for class_name in class_names
        }
        total_weight = sum(class_weights.values())
        if total_weight == 0:
            class_weights = {
                class_name: float(
                    np.count_nonzero(labels[neighbor_indices] == class_name)
                )
                for class_name in class_names
            }
            total_weight = sum(class_weights.values())
        class_scores = {
            class_name: weight / total_weight
            for class_name, weight in class_weights.items()
        }
        label = max(class_names, key=lambda class_name: class_scores[class_name])
        results.append(
            {
                "label": label,
                "class_probabilities": class_scores,
                "similarity_score": float(similarities[neighbor_indices[0]]),
                "similar_examples": [
                    {
                        "label": str(labels[index]),
                        "similarity": float(similarities[index]),
                        **(
                            {"image": reference_paths[index]}
                            if reference_paths is not None
                            else {}
                        ),
                    }
                    for index in neighbor_indices[: min(3, top_k)]
                ],
            }
        )
    return results


def predict_image(
    image: Image.Image,
    bundle: dict[str, Any],
    recognizer: Any | None = None,
) -> dict[str, Any]:
    model = bundle["model"]
    if bundle["feature_version"] == MOBILENET_FEATURE_VERSION:
        if recognizer is None:
            raise ValueError(
                "Model klasifikasi ini memerlukan model fitur MobileNet."
            )
        features = extract_image_embedding(image, recognizer)
    else:
        features = extract_features(image, image_size=int(bundle["image_size"]))
    feature_row = features.reshape(1, -1)
    class_names = [str(name) for name in model.classes_]
    label = str(model.predict(feature_row)[0])
    probabilities: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(feature_row)[0]
        probabilities = {
            class_name: float(probability)
            for class_name, probability in zip(class_names, values)
        }

    if label not in class_names:
        raise ValueError(f"Model mengembalikan kelas yang tidak dikenal: {label}")

    result: dict[str, Any] = {
        "label": label,
        "confidence": probabilities.get(label),
        "class_probabilities": probabilities,
    }
    if "similarity_features" in bundle:
        matches = predict_from_similar_examples(
            feature_row,
            bundle["similarity_features"],
            bundle["similarity_labels"],
            class_names,
            int(bundle["similarity_top_k"]),
            bundle.get("similarity_paths"),
        )[0]
        result.update(
            {
                "similarity_score": matches["similarity_score"],
                "similar_examples": matches["similar_examples"],
                "score_kind": "cosine_similarity",
            }
        )
    return result
