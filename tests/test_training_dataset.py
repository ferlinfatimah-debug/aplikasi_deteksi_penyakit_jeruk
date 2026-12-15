from pathlib import Path

import joblib
import pytest
import numpy as np
from PIL import Image, ImageDraw

from citracare.classifier import MODEL_FILENAME
from train_model import (
    _minimum_class_recall,
    load_additional_training_data,
    load_class_folder_dataset,
    load_dataset,
    train_and_evaluate,
)


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(sum(color))
    base = np.asarray(color, dtype=np.int16)
    pixels = np.clip(
        base + rng.integers(-35, 36, size=(80, 80, 3)), 0, 255
    ).astype(np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    draw = ImageDraw.Draw(image)
    offset_x = color[0] % 30 + 8
    offset_y = color[1] % 30 + 8
    draw.rectangle(
        (offset_x, offset_y, offset_x + 18, offset_y + 18),
        fill=(245 - color[0] // 2, 235 - color[1] // 2, 225),
    )
    image.save(path)


def _make_dataset(root: Path) -> None:
    splits = ("train", "validation", "test")
    classes = ("sehat", "canker")
    for split_index, split in enumerate(splits):
        for class_index, class_name in enumerate(classes):
            color = (20 + split_index * 30, 40 + class_index * 70, 90)
            _write_image(
                root / split / class_name / f"{split}_{class_name}.jpg",
                color,
            )


def test_load_dataset_reads_all_splits_without_moving_images(tmp_path):
    _make_dataset(tmp_path)

    split_data, class_names, counts, paths = load_dataset(tmp_path)

    assert class_names == ["healthy", "canker"]
    assert set(split_data) == {"train", "validation", "test"}
    assert counts == {
        "train": {"healthy": 1, "canker": 1},
        "validation": {"healthy": 1, "canker": 1},
        "test": {"healthy": 1, "canker": 1},
    }
    assert len(paths["train"]) == len(paths["validation"]) == len(paths["test"]) == 2
    assert all(path.exists() for split_paths in paths.values() for path in split_paths)


def test_load_class_folder_dataset_creates_splits_without_moving_images(tmp_path):
    for class_index, class_name in enumerate(("sehat", "canker")):
        for image_index in range(8):
            color = (
                20 + class_index * 80 + image_index * 3,
                40 + class_index * 55 + image_index * 5,
                90 + image_index * 7,
            )
            _write_image(
                tmp_path / class_name / f"{class_name}_{image_index}.jpg",
                color,
            )
    duplicate = tmp_path / "sehat" / "sehat_0_salinan.jpg"
    duplicate.write_bytes((tmp_path / "sehat" / "sehat_0.jpg").read_bytes())

    split_data, class_names, counts, paths = load_class_folder_dataset(tmp_path)

    assert class_names == ["healthy", "canker"]
    assert set(split_data) == {"train", "validation", "test"}
    assert all(sum(split_counts.values()) > 0 for split_counts in counts.values())
    assert all(path.exists() for split_paths in paths.values() for path in split_paths)
    assert sum(len(labels) for _, labels in split_data.values()) == 17
    image_splits = {
        path.name: split for split, split_paths in paths.items() for path in split_paths
    }
    assert image_splits["sehat_0.jpg"] == image_splits["sehat_0_salinan.jpg"]


def test_load_class_folder_dataset_can_allow_cross_class_duplicates(tmp_path):
    for class_index, class_name in enumerate(("sehat", "canker")):
        for image_index in range(5):
            color = (
                20 + class_index * 90 + image_index * 3,
                35 + class_index * 60 + image_index * 5,
                80 + image_index * 9,
            )
            _write_image(
                tmp_path / class_name / f"{class_name}_{image_index}.jpg",
                color,
            )
    duplicate = tmp_path / "canker" / "sehat_0_salinan.jpg"
    duplicate.write_bytes((tmp_path / "sehat" / "sehat_0.jpg").read_bytes())

    with pytest.raises(ValueError, match="label kelas berbeda"):
        load_class_folder_dataset(tmp_path)

    split_data, class_names, counts, paths = load_class_folder_dataset(
        tmp_path, allow_cross_class_near_duplicates=True
    )

    assert class_names == ["healthy", "canker"]
    assert sum(len(labels) for _, labels in split_data.values()) == 11
    assert all(counts[split]["healthy"] > 0 for split in counts)
    assert all(counts[split]["canker"] > 0 for split in counts)
    assert sum(len(split_paths) for split_paths in paths.values()) == 11


def test_load_dataset_rejects_missing_class_in_split(tmp_path):
    _make_dataset(tmp_path)
    (tmp_path / "validation" / "canker" / "validation_canker.jpg").unlink()

    with pytest.raises(ValueError, match="Tidak ada gambar"):
        load_dataset(tmp_path)


def test_additional_training_data_loads_existing_disease_classes(tmp_path):
    _write_image(tmp_path / "black spot" / "extra.jpg", (90, 120, 160))
    (tmp_path / "canker").mkdir()

    features, labels, paths, counts = load_additional_training_data(
        tmp_path,
        ["healthy", "canker", "black_spot"],
        lambda path: np.asarray([len(path.name)], dtype=np.float32),
    )

    assert features.shape == (1, 1)
    assert labels.tolist() == ["black_spot"]
    assert paths == [tmp_path / "black spot" / "extra.jpg"]
    assert counts == {"black_spot": 1}


def test_additional_training_data_rejects_unknown_classes(tmp_path):
    _write_image(tmp_path / "unknown disease" / "extra.jpg", (90, 120, 160))

    with pytest.raises(ValueError, match="kelas yang tidak ada"):
        load_additional_training_data(
            tmp_path, ["healthy", "canker"], lambda path: np.zeros(2)
        )


def test_minimum_class_recall_uses_worst_class_not_overall_accuracy():
    actual = np.asarray(["healthy"] * 8 + ["black_spot"] * 2)
    predicted = np.asarray(["healthy"] * 8 + ["black_spot", "canker"])

    assert _minimum_class_recall(
        actual, predicted, ["healthy", "black_spot", "canker"]
    ) == 0.0


def test_load_dataset_rejects_identical_image_across_splits(tmp_path):
    _make_dataset(tmp_path)
    train_image = tmp_path / "train" / "sehat" / "train_sehat.jpg"
    validation_image = tmp_path / "validation" / "sehat" / "validation_sehat.jpg"
    with Image.open(train_image) as image:
        image.save(validation_image, quality=50)

    with pytest.raises(ValueError, match="identik"):
        load_dataset(tmp_path)


def test_load_dataset_can_allow_cross_split_duplicates(tmp_path):
    _make_dataset(tmp_path)
    duplicate = tmp_path / "test" / "canker" / "test_canker.jpg"
    duplicate.write_bytes((tmp_path / "train" / "sehat" / "train_sehat.jpg").read_bytes())

    with pytest.raises(ValueError, match="identik"):
        load_dataset(tmp_path)

    split_data, class_names, counts, paths = load_dataset(
        tmp_path, allow_cross_class_near_duplicates=True
    )

    assert class_names == ["healthy", "canker"]
    assert set(split_data) == {"train", "validation", "test"}
    assert all(counts[split] == {"healthy": 1, "canker": 1} for split in counts)
    assert sum(len(split_paths) for split_paths in paths.values()) == 6


def test_training_uses_validation_and_saves_test_outputs(tmp_path):
    dataset_root = tmp_path / "dataset"
    model_dir = tmp_path / "models"
    _make_dataset(dataset_root)

    result = train_and_evaluate(dataset_root, model_dir)

    assert result["train_size"] == 2
    assert result["validation_size"] == 2
    assert result["test_size"] == 2
    assert result["classes"] == ["healthy", "canker"]
    assert "validation_classification_report" in result
    assert "selection_validation_minimum_class_recall" in result
    assert "test_minimum_class_recall" in result
    assert (model_dir / MODEL_FILENAME).is_file()
    assert (model_dir / "training_summary.json").is_file()
    assert (model_dir / "confusion_matrix.png").is_file()
    assert (model_dir / "test_predictions.csv").is_file()
    bundle = joblib.load(model_dir / MODEL_FILENAME)
    assert bundle["similarity_features"].shape[0] == result["train_size"]
    assert len(bundle["similarity_labels"]) == result["train_size"]
    assert len(bundle["similarity_paths"]) == result["train_size"]
    assert bundle["similarity_top_k"] == result["similarity_top_k"]
    assert (
        result["inference_method"]
        == "SVM classifier with cosine-similar training examples"
    )
    assert "similarity_test_accuracy" in result
