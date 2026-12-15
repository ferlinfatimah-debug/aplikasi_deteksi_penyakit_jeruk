from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from citracare.zero_shot_fruit import (
    FruitCandidate,
    ZeroShotFruitModel,
    recognize_fruit_zero_shot,
)


class FakeVisionSession:
    def __init__(self, embedding):
        self.embedding = np.asarray([embedding], dtype=np.float32)

    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values")]

    def run(self, _outputs, inputs):
        assert inputs["pixel_values"].shape == (1, 3, 224, 224)
        return [self.embedding]


def _model(embedding):
    return ZeroShotFruitModel(
        vision_session=FakeVisionSession(embedding),
        text_session=None,
        tokenizer=None,
        candidate_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32
        ),
        candidate_names=("Jeruk manis", "Jeruk nipis", "Lemon"),
    )


def test_zero_shot_ranks_candidates_from_local_image_embedding():
    result = recognize_fruit_zero_shot(
        Image.new("RGB", (80, 60), color=(200, 120, 40)),
        _model([1.0, 0.0]),
    )

    assert result.fruit_type == "Jeruk manis"
    assert result.confidence > 0.99
    assert result.candidates[0] == FruitCandidate("Jeruk manis", result.confidence)
    assert len(result.candidates) == 3


def test_zero_shot_rejects_mismatched_image_and_text_embeddings():
    with pytest.raises(ValueError, match="Dimensi fitur gambar dan teks"):
        recognize_fruit_zero_shot(Image.new("RGB", (40, 40)), _model([1.0, 0.0, 0.0]))
