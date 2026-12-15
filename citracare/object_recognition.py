from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

OBJECT_IMAGE_SIZE = 224
EMBEDDING_LAYER_NAME = "onnx_node!GlobalAveragePool_97"
CITRUS_MIN_SCORE = 0.20
CITRUS_REVIEW_MIN_SCORE = 0.05
FRUIT_CANDIDATE_MIN_SCORE = 0.01
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_CITRUS_NAMES = {
    "orange",
    "lemon",
    "lime",
    "grapefruit",
    "tangerine",
    "mandarin",
    "clementine",
    "satsuma",
    "pomelo",
}
_CITRUS_DISPLAY_NAMES = {
    "orange": "Jeruk (kategori orange; varietas spesifik tidak diketahui)",
    "lemon": "Lemon",
    "lime": "Jeruk nipis/lime (perkiraan)",
    "grapefruit": "Grapefruit",
    "tangerine": "Mandarin/keprok (perkiraan)",
    "mandarin": "Mandarin/keprok (perkiraan)",
    "clementine": "Mandarin/keprok (perkiraan)",
    "satsuma": "Mandarin/keprok (perkiraan)",
    "pomelo": "Jeruk bali/pomelo (perkiraan)",
}
_FRUIT_DISPLAY_NAMES = {
    "banana": "Pisang",
    "custard apple": "Srikaya",
    "fig": "Buah ara/tin",
    "granny smith": "Apel Granny Smith",
    "jackfruit": "Nangka",
    "lemon": "Lemon",
    "orange": "Jeruk (jenis umum)",
    "pineapple": "Nanas",
    "pomegranate": "Delima",
    "strawberry": "Stroberi",
}
_RECOGNIZER_LOCK = Lock()


@dataclass(frozen=True)
class ObjectRecognition:
    is_citrus: bool
    label: str
    confidence: float
    citrus_candidate: str | None
    citrus_candidate_score: float | None
    fruit_type: str | None = None
    fruit_type_confidence: float | None = None
    fruit_candidates: tuple[tuple[str, float], ...] = ()


def load_object_recognizer(
    model_path: Path, labels_path: Path
) -> tuple[Any, list[str]]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model pengenal objek tidak ditemukan: {model_path}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"Label pengenal objek tidak ditemukan: {labels_path}")

    labels = [
        line.strip().split(maxsplit=1)[1]
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(labels) != 1000:
        raise ValueError(
            f"Model pengenal objek membutuhkan 1000 label ImageNet; ditemukan {len(labels)}."
        )

    try:
        recognizer = cv2.dnn.readNetFromONNX(str(model_path))
    except cv2.error as exc:
        raise ValueError(f"Model pengenal objek tidak dapat dibuka: {exc}") from exc
    recognizer.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    recognizer.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return recognizer, labels


def recognize_object(
    image: Image.Image, recognizer: Any, labels: list[str]
) -> ObjectRecognition:
    image_tensor = _prepare_image_tensor(image)
    try:
        with _RECOGNIZER_LOCK:
            recognizer.setInput(image_tensor)
            scores = np.asarray(recognizer.forward(), dtype=np.float32).reshape(-1)
    except cv2.error as exc:
        raise ValueError(f"Model pengenal objek gagal memproses gambar: {exc}") from exc
    if scores.size != len(labels) or not np.isfinite(scores).all():
        raise ValueError("Model pengenal objek menghasilkan keluaran yang tidak valid.")

    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    index = int(np.argmax(probabilities))
    class_names = {name.strip().lower() for name in labels[index].split(",")}
    score = float(probabilities[index])
    is_citrus = bool(class_names & _CITRUS_NAMES) and score >= CITRUS_MIN_SCORE
    fruit_type = _fruit_display_name(labels[index])
    fruit_candidates: list[tuple[str, float]] = []
    for candidate_index in np.argsort(probabilities)[::-1]:
        candidate_name = _fruit_display_name(labels[int(candidate_index)])
        candidate_score = float(probabilities[candidate_index])
        if (
            candidate_name is not None
            and candidate_score >= FRUIT_CANDIDATE_MIN_SCORE
        ):
            fruit_candidates.append((candidate_name, candidate_score))
            if len(fruit_candidates) == 3:
                break
    citrus_indices = [
        candidate_index
        for candidate_index, candidate_label in enumerate(labels)
        if {
            name.strip().lower() for name in candidate_label.split(",")
        } & _CITRUS_NAMES
    ]
    citrus_candidate = None
    citrus_score = None
    if citrus_indices:
        citrus_index = max(citrus_indices, key=lambda item: probabilities[item])
        citrus_score = float(probabilities[citrus_index])
        if (
            citrus_score >= CITRUS_REVIEW_MIN_SCORE
            and citrus_index in np.argsort(probabilities)[-5:]
            and not is_citrus
        ):
            citrus_candidate = labels[citrus_index]
    return ObjectRecognition(
        is_citrus=is_citrus,
        label=labels[index],
        confidence=score,
        citrus_candidate=citrus_candidate,
        citrus_candidate_score=citrus_score if citrus_candidate else None,
        fruit_type=fruit_type,
        fruit_type_confidence=score if fruit_type else None,
        fruit_candidates=tuple(fruit_candidates),
    )


def extract_image_embedding(image: Image.Image, recognizer: Any) -> np.ndarray:
    image_tensor = _prepare_image_tensor(image)
    try:
        with _RECOGNIZER_LOCK:
            recognizer.setInput(image_tensor)
            embedding = np.asarray(
                recognizer.forward(EMBEDDING_LAYER_NAME), dtype=np.float32
            ).reshape(-1)
    except cv2.error as exc:
        raise ValueError(f"Model pengenal objek gagal mengekstrak fitur: {exc}") from exc
    if embedding.size != 1280 or not np.isfinite(embedding).all():
        raise ValueError("Model pengenal objek menghasilkan fitur yang tidak valid.")
    return embedding


def _prepare_image_tensor(image: Image.Image) -> np.ndarray:
    prepared = ImageOps.fit(
        ImageOps.exif_transpose(image).convert("RGB"),
        (OBJECT_IMAGE_SIZE, OBJECT_IMAGE_SIZE),
    )
    pixels = np.asarray(prepared, dtype=np.float32) / 255.0
    normalized = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return normalized.transpose(2, 0, 1)[None, ...]


def citrus_display_name(label: str) -> str | None:
    for name in (part.strip().lower() for part in label.split(",")):
        if name in _CITRUS_DISPLAY_NAMES:
            return _CITRUS_DISPLAY_NAMES[name]
    return None


def _fruit_display_name(label: str) -> str | None:
    for name in (part.strip().lower() for part in label.split(",")):
        if name in _CITRUS_DISPLAY_NAMES:
            return _CITRUS_DISPLAY_NAMES[name]
        if name in _FRUIT_DISPLAY_NAMES:
            return _FRUIT_DISPLAY_NAMES[name]
    return None


CitrusRecognition = ObjectRecognition
recognize_citrus = recognize_object
