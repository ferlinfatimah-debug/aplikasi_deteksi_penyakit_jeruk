from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from PIL import Image, ImageOps
from tokenizers import Tokenizer

MODEL_ID = "Xenova/clip-vit-base-patch32"
MODEL_REVISION = "d15189d7028b43f1d3e65039190477f6af591c2a"
MODEL_FILES = [
    "config.json",
    "merges.txt",
    "onnx/text_model_quantized.onnx",
    "onnx/vision_model_quantized.onnx",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]
IMAGE_SIZE = 224
TEXT_MAX_LENGTH = 77
IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
LOGIT_SCALE = 14.285
_INFERENCE_LOCK = Lock()

_FRUIT_PROMPTS = {
    "Jeruk manis": (
        "a whole sweet orange fruit, Citrus sinensis",
        "a whole orange fruit with orange-colored peel",
        "a sweet orange fruit on a plain background",
    ),
    "Jeruk nipis": (
        "a whole green lime fruit, key lime, Citrus aurantiifolia",
        "a small round green lime fruit",
        "a green lime fruit on a plain background",
    ),
    "Lemon": (
        "a whole yellow lemon fruit, Citrus limon",
        "an oval lemon with bright yellow peel",
        "a lemon fruit on a plain background",
    ),
    "Mandarin/keprok": (
        "a whole mandarin orange fruit, Citrus reticulata",
        "a tangerine fruit with loose orange peel",
        "a mandarin fruit on a plain background",
    ),
    "Pomelo": (
        "a whole pomelo fruit, Citrus maxima",
        "a large pale green citrus pomelo fruit",
        "a pomelo fruit on a plain background",
    ),
    "Buah lain": (
        "a whole non-citrus fruit",
        "a fruit such as an apple, banana, mango, or pineapple, not citrus",
        "a non-citrus fruit on a plain background",
    ),
    "Bukan buah": (
        "an object that is not a fruit",
        "a vegetable or an everyday object, not a fruit",
        "a photo without any fruit",
    ),
}


@dataclass(frozen=True)
class FruitCandidate:
    name: str
    score: float


@dataclass(frozen=True)
class FruitRecognition:
    fruit_type: str
    confidence: float
    candidates: tuple[FruitCandidate, ...]


@dataclass(frozen=True)
class ZeroShotFruitModel:
    vision_session: Any
    text_session: Any
    tokenizer: Tokenizer
    candidate_embeddings: np.ndarray
    candidate_names: tuple[str, ...]


class ZeroShotFruitError(RuntimeError):
    pass


def load_zero_shot_fruit_model() -> ZeroShotFruitModel:
    try:
        model_dir = Path(
            snapshot_download(
                repo_id=MODEL_ID,
                revision=MODEL_REVISION,
                allow_patterns=MODEL_FILES,
                local_files_only=True,
            )
        )
    except LocalEntryNotFoundError:
        try:
            model_dir = Path(
                snapshot_download(
                    repo_id=MODEL_ID,
                    revision=MODEL_REVISION,
                    allow_patterns=MODEL_FILES,
                )
            )
        except HfHubHTTPError as exc:
            raise ZeroShotFruitError(
                "Model pengenal buah belum tersimpan di perangkat. "
                "Hubungkan perangkat ke internet untuk mengunduh model pertama kali."
            ) from exc
    except HfHubHTTPError as exc:
        raise ZeroShotFruitError(
            "Model pengenal buah tidak dapat dibaca dari cache lokal. "
            "Periksa koneksi internet lalu coba lagi."
        ) from exc

    try:
        import onnxruntime as ort
    except ModuleNotFoundError as exc:
        raise ZeroShotFruitError(
            "Dependensi ONNX Runtime belum terpasang. Pasang dependensi dari requirements.txt."
        ) from exc

    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        vision_session = ort.InferenceSession(
            str(model_dir / "onnx" / "vision_model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        text_session = ort.InferenceSession(
            str(model_dir / "onnx" / "text_model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        pad_token = "<|endoftext|>"
        pad_token_id = tokenizer.token_to_id(pad_token)
        if pad_token_id is None:
            raise ValueError("Token padding model zero-shot tidak ditemukan.")
        tokenizer.enable_truncation(max_length=TEXT_MAX_LENGTH)
        tokenizer.enable_padding(
            length=TEXT_MAX_LENGTH,
            pad_id=pad_token_id,
            pad_token=pad_token,
        )
        candidate_names = tuple(_FRUIT_PROMPTS)
        prompt_texts = [
            prompt for prompts in _FRUIT_PROMPTS.values() for prompt in prompts
        ]
        text_embeddings = _encode_texts(text_session, tokenizer, prompt_texts)
        candidate_embeddings = []
        prompt_offset = 0
        for prompts in _FRUIT_PROMPTS.values():
            class_embeddings = text_embeddings[
                prompt_offset : prompt_offset + len(prompts)
            ].mean(axis=0)
            candidate_embeddings.append(_normalize(class_embeddings[None, :])[0])
            prompt_offset += len(prompts)
    except OSError as exc:
        raise ZeroShotFruitError(
            "File model zero-shot tidak lengkap atau tidak dapat dibaca."
        ) from exc
    except RuntimeError as exc:
        raise ZeroShotFruitError(
            f"Model zero-shot gagal dimuat atau dijalankan: {exc}"
        ) from exc

    return ZeroShotFruitModel(
        vision_session=vision_session,
        text_session=text_session,
        tokenizer=tokenizer,
        candidate_embeddings=np.asarray(candidate_embeddings, dtype=np.float32),
        candidate_names=candidate_names,
    )


def recognize_fruit_zero_shot(
    image: Image.Image, model: ZeroShotFruitModel
) -> FruitRecognition:
    image_tensor = _prepare_image_tensor(image)
    input_name = model.vision_session.get_inputs()[0].name
    try:
        with _INFERENCE_LOCK:
            outputs = model.vision_session.run(None, {input_name: image_tensor})
    except RuntimeError as exc:
        raise ZeroShotFruitError(
            f"Model zero-shot gagal memproses foto: {exc}"
        ) from exc
    if not outputs:
        raise ValueError("Model zero-shot tidak mengembalikan fitur foto.")
    image_embedding = _normalize(
        np.asarray(outputs[0], dtype=np.float32).reshape(1, -1)
    )
    if image_embedding.shape[1] != model.candidate_embeddings.shape[1]:
        raise ValueError("Dimensi fitur gambar dan teks model zero-shot tidak cocok.")
    scores = (image_embedding @ model.candidate_embeddings.T).reshape(-1)
    scores *= LOGIT_SCALE
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    ranked_indices = np.argsort(probabilities)[::-1]
    candidates = tuple(
        FruitCandidate(
            name=model.candidate_names[int(index)],
            score=float(probabilities[index]),
        )
        for index in ranked_indices[:3]
    )
    winner = candidates[0]
    return FruitRecognition(
        fruit_type=winner.name,
        confidence=winner.score,
        candidates=candidates,
    )


def _encode_texts(
    text_session: Any,
    tokenizer: Tokenizer,
    texts: list[str],
) -> np.ndarray:
    encodings = tokenizer.encode_batch(texts)
    input_names = {item.name for item in text_session.get_inputs()}
    inputs: dict[str, np.ndarray] = {}
    if "input_ids" in input_names:
        inputs["input_ids"] = np.asarray(
            [encoding.ids for encoding in encodings], dtype=np.int64
        )
    if "attention_mask" in input_names:
        inputs["attention_mask"] = np.asarray(
            [encoding.attention_mask for encoding in encodings], dtype=np.int64
        )
    if "position_ids" in input_names:
        inputs["position_ids"] = np.broadcast_to(
            np.arange(len(encodings[0].ids), dtype=np.int64),
            (len(encodings), len(encodings[0].ids)),
        )
    if not inputs:
        raise ValueError("Masukan model teks zero-shot tidak dikenali.")
    outputs = text_session.run(None, inputs)
    if not outputs:
        raise ValueError("Model zero-shot tidak mengembalikan fitur teks.")
    embeddings = _normalize(np.asarray(outputs[0], dtype=np.float32))
    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise ValueError("Model zero-shot menghasilkan fitur teks yang tidak valid.")
    return embeddings


def _prepare_image_tensor(image: Image.Image) -> np.ndarray:
    prepared = ImageOps.exif_transpose(image).convert("RGB")
    width, height = prepared.size
    scale = IMAGE_SIZE / min(width, height)
    resized = prepared.resize(
        (round(width * scale), round(height * scale)),
        Image.Resampling.BICUBIC,
    )
    left = (resized.width - IMAGE_SIZE) // 2
    top = (resized.height - IMAGE_SIZE) // 2
    cropped = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    pixels = np.asarray(cropped, dtype=np.float32) / 255.0
    normalized = (pixels - IMAGE_MEAN) / IMAGE_STD
    return normalized.transpose(2, 0, 1)[None, ...]


def _normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norms == 0):
        raise ValueError("Model zero-shot menghasilkan fitur yang tidak valid.")
    return values / norms
