import numpy as np
import pytest
from PIL import Image

from citracare.object_recognition import (
    citrus_display_name,
    extract_image_embedding,
    recognize_citrus,
)


class FakeRecognizer:
    def __init__(self, scores: np.ndarray):
        self.scores = scores

    def setInput(self, image: np.ndarray) -> None:
        assert image.shape == (1, 3, 224, 224)

    def forward(self) -> np.ndarray:
        return self.scores


class FakeEmbeddingRecognizer:
    def setInput(self, image: np.ndarray) -> None:
        assert image.shape == (1, 3, 224, 224)

    def forward(self, layer_name: str) -> np.ndarray:
        assert layer_name == "onnx_node!GlobalAveragePool_97"
        return np.full((1, 1280, 1, 1), 0.25, dtype=np.float32)


def test_extract_image_embedding_returns_finite_mobile_net_features():
    embedding = extract_image_embedding(
        Image.new("RGB", (320, 240), "orange"),
        FakeEmbeddingRecognizer(),
    )

    assert embedding.shape == (1280,)
    assert np.isfinite(embedding).all()
    np.testing.assert_array_equal(embedding, np.full(1280, 0.25))


def test_recognize_citrus_accepts_an_orange_top_prediction():
    labels = ["person"] * 1000
    labels[951] = "orange, orange"
    scores = np.full(1000, -100, dtype=np.float32)
    scores[951] = 5

    result = recognize_citrus(
        Image.new("RGB", (320, 240), "orange"), FakeRecognizer(scores), labels
    )

    assert result.is_citrus
    assert result.label == "orange, orange"
    assert result.confidence > 0.9
    assert result.fruit_type == (
        "Jeruk (kategori orange; varietas spesifik tidak diketahui)"
    )
    assert result.fruit_candidates[0] == (result.fruit_type, result.confidence)


def test_recognize_citrus_identifies_other_supported_imagenet_fruit_types():
    labels = ["person"] * 1000
    labels[954] = "banana"
    scores = np.full(1000, -10, dtype=np.float32)
    scores[954] = 5

    result = recognize_citrus(
        Image.new("RGB", (224, 224)), FakeRecognizer(scores), labels
    )

    assert not result.is_citrus
    assert result.fruit_type == "Pisang"
    assert result.fruit_type_confidence == result.confidence
    assert result.fruit_candidates[0] == ("Pisang", result.confidence)


def test_recognize_citrus_lists_ranked_fruit_candidates_without_duplicate_aliases():
    labels = ["person"] * 1000
    labels[0] = "banana"
    labels[1] = "orange, orange"
    labels[2] = "pineapple, ananas"
    scores = np.full(1000, -100, dtype=np.float32)
    scores[0] = np.log(0.5)
    scores[1] = np.log(0.3)
    scores[2] = np.log(0.2)

    result = recognize_citrus(
        Image.new("RGB", (224, 224)), FakeRecognizer(scores), labels
    )

    assert [name for name, _ in result.fruit_candidates] == [
        "Pisang",
        "Jeruk (kategori orange; varietas spesifik tidak diketahui)",
        "Nanas",
    ]
    assert [score for _, score in result.fruit_candidates] == pytest.approx(
        [0.5, 0.3, 0.2]
    )


def test_recognize_citrus_rejects_a_non_citrus_top_prediction():
    labels = ["person"] * 1000
    labels[951] = "orange, orange"
    scores = np.full(1000, -10, dtype=np.float32)
    scores[1] = 5

    result = recognize_citrus(
        Image.new("RGB", (320, 240), "blue"), FakeRecognizer(scores), labels
    )

    assert not result.is_citrus
    assert result.label == "person"
    assert result.citrus_candidate is None


def test_recognize_citrus_accepts_lemon_and_rejects_similar_class_names():
    labels = ["orangutan"] * 1000
    labels[0] = "lemon, Citrus limon"
    scores = np.full(1000, -10, dtype=np.float32)
    scores[0] = 5

    result = recognize_citrus(
        Image.new("RGB", (224, 224)), FakeRecognizer(scores), labels
    )

    assert result.is_citrus


def test_recognize_citrus_rejects_a_low_confidence_citrus_prediction():
    labels = ["person"] * 1000
    labels[951] = "orange"
    scores = np.zeros(1000, dtype=np.float32)
    scores[951] = 0.001

    result = recognize_citrus(
        Image.new("RGB", (224, 224)), FakeRecognizer(scores), labels
    )

    assert not result.is_citrus
    assert result.label == "orange"
    assert result.confidence < 0.01
    assert result.citrus_candidate is None


def test_recognize_citrus_surfaces_a_top_five_citrus_candidate_for_confirmation():
    labels = ["person"] * 1000
    labels[0] = "lemon, Citrus limon"
    labels[1] = "Granny Smith"
    labels[2] = "fig"
    labels[3] = "strawberry"
    labels[4] = "car"
    scores = np.full(1000, -20, dtype=np.float32)
    scores[0] = np.log(0.096)
    scores[1] = np.log(0.365)
    scores[2] = np.log(0.353)
    scores[3] = np.log(0.076)
    scores[4] = np.log(0.11)

    result = recognize_citrus(
        Image.new("RGB", (224, 224)), FakeRecognizer(scores), labels
    )

    assert not result.is_citrus
    assert result.label == "Granny Smith"
    assert result.citrus_candidate == "lemon, Citrus limon"
    assert result.citrus_candidate_score == pytest.approx(0.096, abs=1e-6)


def test_citrus_display_name_maps_imagenet_orange_and_lemon():
    assert citrus_display_name("orange, orange") == (
        "Jeruk (kategori orange; varietas spesifik tidak diketahui)"
    )
    assert citrus_display_name("lemon, Citrus limon") == "Lemon"


def test_citrus_display_name_does_not_infer_a_type_from_unknown_labels():
    assert citrus_display_name("apple, Malus domestica") is None
