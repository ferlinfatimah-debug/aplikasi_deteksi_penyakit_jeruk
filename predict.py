from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from citracare.classifier import (
    MODEL_FILENAME,
    load_model_bundle,
    predict_image,
)
from citracare.object_recognition import load_object_recognizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prediksi kelas jeruk dengan model MobileNet lokal.")
    parser.add_argument("--image", type=str, required=True, help="Path ke file gambar jeruk")
    parser.add_argument("--model", type=str, default=f"models/{MODEL_FILENAME}", help="Path ke model joblib")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    model_path = Path(args.model)

    if not image_path.is_file():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    bundle = load_model_bundle(model_path)
    model_dir = Path(__file__).resolve().parent / "models"
    object_recognizer, _ = load_object_recognizer(
        model_dir / "mobilenetv2-12.onnx",
        model_dir / "imagenet_synset.txt",
    )
    with Image.open(image_path) as image:
        result = predict_image(image, bundle, object_recognizer)

    print(f"Prediksi kelas: {result['label']}")
    if result["confidence"] is not None:
        print(f"Probabilitas kelas terpilih: {result['confidence']:.4f}")
        print("Probabilitas bukan jaminan diagnosis; nilai ini adalah skor keluaran model.")
        print("Distribusi probabilitas per kelas:")
        for label, prob in result["class_probabilities"].items():
            print(f"  - {label}: {prob:.4f}")
    else:
        print("Model tidak menyediakan probabilitas prediksi.")

    print("Hasil merupakan prediksi model dan bukan diagnosis pasti. Konsultasikan dengan penyuluh atau ahli pertanian.")


if __name__ == "__main__":
    main()
