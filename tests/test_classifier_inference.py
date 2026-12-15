from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from citracare.classifier import (
    FEATURE_VERSION,
    MOBILENET_FEATURE_VERSION,
    extract_features,
    predict_image,
    predict_from_similar_examples,
)
from train_model import extract_features as extract_features_from_path


class FakeClassifier:
    classes_ = np.array(["healthy", "scab"])

    def predict(self, features):
        assert features.shape[0] == 1
        assert features.shape[1] in (464, 1280)
        return np.array(["scab"])

    def predict_proba(self, features):
        return np.array([[0.25, 0.75]])


class FakeEmbeddingRecognizer:
    def forward(self, layer_name):
        assert layer_name == "onnx_node!GlobalAveragePool_97"
        return np.full((1, 1280, 1, 1), 0.5, dtype=np.float32)

    def setInput(self, image):
        assert image.shape == (1, 3, 224, 224)


def test_inference_preprocessing_matches_training_preprocessing(tmp_path: Path):
    image_path = tmp_path / "sample.jpg"
    image = Image.new("RGB", (96, 80), (220, 110, 45))
    image.save(image_path)

    with Image.open(image_path) as opened:
        from_image = extract_features(opened)
    from_training_path = extract_features_from_path(image_path)

    np.testing.assert_allclose(from_image, from_training_path)
    assert from_image.shape == (464,)


def test_predict_image_returns_model_class_and_probabilities():
    image = Image.new("RGB", (96, 80), (220, 110, 45))
    bundle = {
        "model": FakeClassifier(),
        "classes": ["healthy", "scab"],
        "image_size": 64,
        "feature_version": FEATURE_VERSION,
    }

    result = predict_image(image, bundle)

    assert result == {
        "label": "scab",
        "confidence": 0.75,
        "class_probabilities": {"healthy": 0.25, "scab": 0.75},
    }


def test_predict_image_uses_mobilenet_embedding_for_updated_model():
    image = Image.new("RGB", (96, 80), (220, 110, 45))
    bundle = {
        "model": FakeClassifier(),
        "classes": ["healthy", "scab"],
        "image_size": 224,
        "feature_version": MOBILENET_FEATURE_VERSION,
    }

    result = predict_image(image, bundle, FakeEmbeddingRecognizer())

    assert result["label"] == "scab"
    assert result["confidence"] == 0.75
    assert result["class_probabilities"] == {"healthy": 0.25, "scab": 0.75}


def test_predict_image_requires_embedding_recognizer_for_updated_model():
    image = Image.new("RGB", (96, 80), (220, 110, 45))
    bundle = {
        "model": FakeClassifier(),
        "classes": ["healthy", "scab"],
        "image_size": 224,
        "feature_version": MOBILENET_FEATURE_VERSION,
    }

    with pytest.raises(ValueError, match="memerlukan model fitur MobileNet"):
        predict_image(image, bundle)


def test_similar_examples_rank_cosine_matches_and_vote_by_class():
    results = predict_from_similar_examples(
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array(
            [
                [0.9, 0.1],
                [0.8, 0.2],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        ["canker", "canker", "healthy"],
        ["healthy", "canker"],
        top_k=2,
        reference_paths=["canker-1.jpg", "canker-2.jpg", "healthy-1.jpg"],
    )

    assert results[0]["label"] == "canker"
    assert results[0]["class_probabilities"]["canker"] > 0.99
    assert results[0]["similarity_score"] == pytest.approx(
        0.9 / np.sqrt(0.9**2 + 0.1**2)
    )
    assert [item["label"] for item in results[0]["similar_examples"]] == [
        "canker",
        "canker",
    ]
    assert [item["image"] for item in results[0]["similar_examples"]] == [
        "canker-1.jpg",
        "canker-2.jpg",
    ]


def test_predict_image_uses_labeled_dataset_neighbors_when_available():
    image = Image.new("RGB", (96, 80), (220, 110, 45))
    bundle = {
        "model": FakeClassifier(),
        "classes": ["healthy", "scab"],
        "image_size": 224,
        "feature_version": MOBILENET_FEATURE_VERSION,
        "similarity_features": np.vstack(
            (
                np.full(1280, -0.5, dtype=np.float32),
                np.full(1280, 0.5, dtype=np.float32),
            )
        ),
        "similarity_labels": ["healthy", "scab"],
        "similarity_paths": ["healthy.jpg", "scab.jpg"],
        "similarity_top_k": 1,
    }

    result = predict_image(image, bundle, FakeEmbeddingRecognizer())

    assert result["label"] == "scab"
    assert result["confidence"] == 0.75
    assert result["class_probabilities"] == {"healthy": 0.25, "scab": 0.75}
    assert result["score_kind"] == "cosine_similarity"
    assert result["similarity_score"] == pytest.approx(1.0)
    assert result["similar_examples"] == [
        {
            "label": "scab",
            "similarity": pytest.approx(1.0),
            "image": "scab.jpg",
        }
    ]


@pytest.mark.parametrize(
    ("query", "references", "labels", "classes", "top_k", "message"),
    [
        (
            np.ones((1, 2), dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            ["unknown"],
            ["healthy"],
            1,
            "Label contoh dataset tidak dikenal",
        ),
        (
            np.ones((1, 2), dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            ["healthy"],
            ["healthy"],
            2,
            "Jumlah contoh terdekat",
        ),
    ],
)
def test_similar_example_search_rejects_invalid_inputs(
    query, references, labels, classes, top_k, message
):
    with pytest.raises(ValueError, match=message):
        predict_from_similar_examples(
            query,
            references,
            labels,
            classes,
            top_k,
        )
