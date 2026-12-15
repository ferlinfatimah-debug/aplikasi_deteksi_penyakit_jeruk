import importlib
import os

from PIL import Image
import pytest

from citracare.zero_shot_fruit import FruitCandidate, FruitRecognition


def _reload_modules(tmp_path, monkeypatch):
    monkeypatch.setenv("CITRACARE_DATA_DIR", str(tmp_path))
    import app
    import citracare.core as core

    importlib.reload(core)
    importlib.reload(app)
    return app, core


def test_get_authenticated_user_requires_db_match(tmp_path, monkeypatch):
    app, core = _reload_modules(tmp_path, monkeypatch)
    core.initialize_database()

    ok, _ = core.register("alice", "password123")
    assert ok is True
    assert app.get_authenticated_user({"user": {"id": 1, "username": "alice"}}) == {"id": 1, "username": "alice"}
    assert app.get_authenticated_user({"user": {"id": 1, "username": "mallory"}}) is None
    assert app.get_authenticated_user({}) is None


def test_register_and_authenticate_validate_credentials(tmp_path, monkeypatch):
    _, core = _reload_modules(tmp_path, monkeypatch)
    core.initialize_database()

    ok, _ = core.register("alice", "password123")
    assert ok is True

    assert core.authenticate("alice", "password123")[0] is True
    assert core.authenticate("alice", "wrongpass")[0] is False
    assert core.authenticate("unknown", "password123")[0] is False


def test_accounts_and_prediction_history_use_configured_database(tmp_path, monkeypatch):
    _, core = _reload_modules(tmp_path, monkeypatch)
    core.initialize_database()

    assert core.register("alice", "password123")[0] is True
    assert core.register("ALICE", "password456")[0] is False
    result = {
        "label": "healthy",
        "confidence": 0.8,
        "display_name": "Tampak sehat",
    }

    core.save_prediction(1, result)
    history = core.get_history(1)
    assert len(history) == 1
    assert history[0]["result"] == result
    assert core.delete_prediction(1, history[0]["id"]) is True
    assert core.get_history(1) == []


def test_local_models_format_classifier_and_zero_shot_fruit_results(
    tmp_path, monkeypatch
):
    app, _ = _reload_modules(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "load_local_models", lambda: ("bundle", "net", "clip"))
    monkeypatch.setattr(
        app,
        "predict_image",
        lambda image, bundle, recognizer: {
            "label": "greening",
            "confidence": 0.73,
            "class_probabilities": {"healthy": 0.27, "greening": 0.73},
        },
    )
    monkeypatch.setattr(
        app,
        "recognize_fruit_zero_shot",
        lambda image, model: FruitRecognition(
            "Lemon",
            0.91,
            (FruitCandidate("Lemon", 0.91), FruitCandidate("Jeruk nipis", 0.04)),
        ),
    )

    result = app.analyze_with_local_models(Image.new("RGB", (80, 60)))

    assert result["fruit_type"] == "Lemon"
    assert result["fruit_type_confidence"] == 0.91
    assert result["fruit_type_candidates"] == [
        {"name": "Lemon", "score": 0.91},
        {"name": "Jeruk nipis", "score": 0.04},
    ]
    assert result["display_name"] == "CVPD / citrus greening"
    assert result["closest_class"] == "CVPD / citrus greening"
    assert "black_spot" not in result["class_probabilities"]
    assert "bukan konfirmasi gejala pada foto" in result["summary"]
    assert "tidak memastikan buah sehat maupun sakit" in result["summary"]
    assert result["confidence"] == 0.73
    assert result["similarity_score"] == 0.73
    assert "certainty" not in result
    assert result["review_required"] is False
    assert result["class_probabilities"] == {
        "healthy": 0.27,
        "greening": 0.73,
    }
    assert result["score_format"] == "dataset_similarity_v1"
    assert result["class_candidates"] == [
        {
            "label": "greening",
            "name": "CVPD / citrus greening",
            "score": 0.73,
            "summary": app.KNOWN_CLASSES["greening"]["summary"],
        },
        {
            "label": "healthy",
            "name": "Tampak sehat",
            "score": 0.27,
            "summary": app.KNOWN_CLASSES["healthy"]["summary"],
        },
    ]
    assert result["analysis_method"] == "local_classifier"


def test_show_prediction_displays_model_score_and_low_score_warning(
    tmp_path, monkeypatch
):
    app, _ = _reload_modules(tmp_path, monkeypatch)

    class StreamlitStub:
        def __init__(self):
            self.metrics = []
            self.warnings = []
            self.captions = []

        def columns(self, *_args, **_kwargs):
            class Column:
                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

            return Column(), Column()

        def image(self, *_args, **_kwargs):
            pass

        def markdown(self, *_args, **_kwargs):
            pass

        def metric(self, label, value, **_kwargs):
            self.metrics.append((label, value))

        def caption(self, *_args, **_kwargs):
            self.captions.append(_args[0])

        def warning(self, message, **_kwargs):
            self.warnings.append(message)

        def write(self, *_args, **_kwargs):
            pass

    streamlit = StreamlitStub()
    monkeypatch.setattr(app, "st", streamlit)
    app.show_prediction(
        {
            "analysis_method": "local_classifier",
            "display_name": "Kondisi belum dapat dipastikan",
            "fruit_type": "Jeruk manis",
            "fruit_type_confidence": 0.8,
            "fruit_type_candidates": [],
            "confidence": 0.42,
            "review_required": True,
            "label": "greening",
            "image_source": "Kamera",
            "similar_examples": [
                {"name": "Kanker jeruk", "image": "canker-1.jpg"}
            ],
            "summary": "Ringkasan",
            "action": "Langkah berikutnya",
            "class_candidates": [],
        },
        b"image",
    )

    assert ("Kondisi pada foto kamera", "Kondisi belum dapat dipastikan") in streamlit.metrics
    assert ("Skor prediksi kondisi", "42.0%") in streamlit.metrics
    assert (
        "Model belum dapat memastikan kondisi buah. Coba foto ulang "
        "dengan pencahayaan merata dan seluruh permukaan buah terlihat."
        in streamlit.warnings
    )
    assert all(
        "Indeks kecocokan" not in caption
        for caption in streamlit.captions
    )
    assert any(
        "Kanker jeruk (canker-1.jpg)" in caption
        for caption in streamlit.captions
    )


@pytest.mark.parametrize(
    ("draft_image", "current_image", "draft_source", "current_source", "matches"),
    [
        (b"same-photo", b"same-photo", "Kamera", "Kamera", True),
        (b"old-photo", b"new-photo", "Kamera", "Kamera", False),
        (b"same-photo", b"same-photo", "Kamera", "Pilih foto", False),
        (b"old-photo", None, "Kamera", "Kamera", False),
        (None, b"new-photo", None, "Kamera", False),
    ],
)
def test_draft_result_is_bound_to_the_exact_photo_and_source(
    tmp_path,
    monkeypatch,
    draft_image,
    current_image,
    draft_source,
    current_source,
    matches,
):
    app, _ = _reload_modules(tmp_path, monkeypatch)

    assert (
        app.draft_matches_photo(
            draft_image,
            current_image,
            draft_source,
            current_source,
        )
        is matches
    )


def test_local_models_report_zero_shot_other_fruit_candidates(
    tmp_path, monkeypatch
):
    app, _ = _reload_modules(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "load_local_models", lambda: ("bundle", "net", "clip"))
    monkeypatch.setattr(
        app,
        "predict_image",
        lambda image, bundle, recognizer: {
            "label": "healthy",
            "confidence": 0.6,
            "class_probabilities": {"healthy": 0.6},
        },
    )
    monkeypatch.setattr(
        app,
        "recognize_fruit_zero_shot",
        lambda image, model: FruitRecognition(
            "Buah lain",
            0.66,
            (FruitCandidate("Buah lain", 0.66), FruitCandidate("Jeruk nipis", 0.08)),
        ),
    )

    result = app.analyze_with_local_models(Image.new("RGB", (80, 60)))

    assert result["fruit_type"] == "Buah lain"
    assert result["fruit_type_confidence"] == 0.66
    assert result["fruit_type_candidates"] == [
        {"name": "Buah lain", "score": 0.66},
        {"name": "Jeruk nipis", "score": 0.08},
    ]
    assert result["display_name"] == "Belum dapat dipastikan dari foto"
    assert result["closest_class"] == "Tampak sehat"
    assert "tidak membuktikan buah bebas penyakit" in result["summary"]
    assert result["review_required"] is True
    assert "certainty" not in result


def test_local_models_display_black_spot_prediction_and_its_own_score(
    tmp_path, monkeypatch
):
    app, _ = _reload_modules(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "load_local_models", lambda: ("bundle", "net", "clip"))
    monkeypatch.setattr(
        app,
        "predict_image",
        lambda image, bundle, recognizer: {
            "label": "black_spot",
            "confidence": 0.81,
            "class_probabilities": {
                "healthy": 0.04,
                "canker": 0.1,
                "black_spot": 0.81,
                "greening": 0.03,
                "scab": 0.02,
            },
        },
    )
    monkeypatch.setattr(
        app,
        "recognize_fruit_zero_shot",
        lambda image, model: FruitRecognition("Jeruk manis", 0.8, ()),
    )

    result = app.analyze_with_local_models(Image.new("RGB", (80, 60)))

    assert result["label"] == "black_spot"
    assert result["display_name"] == "Bercak hitam"
    assert result["closest_class"] == "Bercak hitam"
    assert result["confidence"] == 0.81
    assert result["review_required"] is False
    assert result["class_probabilities"]["black_spot"] == 0.81
    assert "certainty" not in result


def test_local_models_report_nearest_dataset_examples(tmp_path, monkeypatch):
    app, _ = _reload_modules(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "load_local_models", lambda: ("bundle", "net", "clip"))
    monkeypatch.setattr(
        app,
        "predict_image",
        lambda image, bundle, recognizer: {
            "label": "canker",
            "confidence": 0.8,
            "similarity_score": 0.8,
            "similar_examples": [
                {"label": "canker", "similarity": 0.8},
                {"label": "black_spot", "similarity": 0.74},
            ],
            "class_probabilities": {"canker": 0.53, "black_spot": 0.47},
        },
    )
    monkeypatch.setattr(
        app,
        "recognize_fruit_zero_shot",
        lambda image, model: FruitRecognition("Jeruk manis", 0.8, ()),
    )

    result = app.analyze_with_local_models(Image.new("RGB", (80, 60)))

    assert result["label"] == "canker"
    assert result["similarity_score"] == 0.8
    assert result["confidence"] == 0.53
    assert "similarity_display_score" not in result
    assert result["similar_examples"] == [
        {"name": "Kanker jeruk", "similarity": 0.8, "image": None},
        {"name": "Bercak hitam", "similarity": 0.74, "image": None},
    ]


@pytest.mark.parametrize(
    ("score", "review_required"),
    [(0.699, True), (0.70, False)],
)
def test_local_models_apply_review_threshold_at_70_percent(
    tmp_path, monkeypatch, score, review_required
):
    app, _ = _reload_modules(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "load_local_models", lambda: ("bundle", "net", "clip"))
    monkeypatch.setattr(
        app,
        "predict_image",
        lambda image, bundle, recognizer: {
            "label": "greening",
            "confidence": score,
            "class_probabilities": {"healthy": 1 - score, "greening": score},
        },
    )
    monkeypatch.setattr(
        app,
        "recognize_fruit_zero_shot",
        lambda image, model: FruitRecognition("Jeruk manis", 0.8, ()),
    )

    result = app.analyze_with_local_models(Image.new("RGB", (80, 60)))

    assert result["review_required"] is review_required
    assert result["confidence"] == score
    assert "certainty" not in result
    assert result["display_name"] == "CVPD / citrus greening"
    assert "Model memilih kelas CVPD / citrus greening" in result["summary"]
    assert result["action"] == app.KNOWN_CLASSES["greening"]["action"]
    assert result["display_name"] == "CVPD / citrus greening"
    assert "Model memilih kelas CVPD / citrus greening" in result["summary"]


@pytest.mark.parametrize("score", [0.6, 0.98])
def test_healthy_prediction_is_displayed_with_an_explicit_caveat(
    tmp_path, monkeypatch, score
):
    app, _ = _reload_modules(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "load_local_models", lambda: ("bundle", "net", "clip"))
    monkeypatch.setattr(
        app,
        "predict_image",
        lambda image, bundle, recognizer: {
            "label": "healthy",
            "confidence": score,
            "class_probabilities": {"healthy": score},
        },
    )
    monkeypatch.setattr(
        app,
        "recognize_fruit_zero_shot",
        lambda image, model: FruitRecognition("Jeruk manis", 0.8, ()),
    )

    result = app.analyze_with_local_models(Image.new("RGB", (80, 60)))

    assert result["display_name"] == "Belum dapat dipastikan dari foto"
    assert result["closest_class"] == "Tampak sehat"
    assert result["review_required"] is True
    assert result["confidence"] == score
    assert "certainty" not in result
    assert "tidak membuktikan buah bebas penyakit" in result["summary"]


def test_healthy_model_result_is_shown_as_unconfirmed_with_other_classes(
    tmp_path, monkeypatch
):
    app, _ = _reload_modules(tmp_path, monkeypatch)

    class StreamlitStub:
        def __init__(self):
            self.metrics = []
            self.warnings = []
            self.captions = []

        def columns(self, *_args, **_kwargs):
            class Column:
                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

            return Column(), Column()

        def image(self, *_args, **_kwargs):
            pass

        def markdown(self, *_args, **_kwargs):
            pass

        def metric(self, label, value, **_kwargs):
            self.metrics.append((label, value))

        def caption(self, message, **_kwargs):
            self.captions.append(message)

        def warning(self, message, **_kwargs):
            self.warnings.append(message)

        def write(self, *_args, **_kwargs):
            pass

    streamlit = StreamlitStub()
    monkeypatch.setattr(app, "st", streamlit)
    app.show_prediction(
        {
            "analysis_method": "local_classifier",
            "display_name": "Belum dapat dipastikan dari foto",
            "fruit_type": "Jeruk manis",
            "fruit_type_confidence": 0.8,
            "fruit_type_candidates": [],
            "confidence": 0.98,
            "review_required": True,
            "label": "healthy",
            "class_candidates": [
                {"label": "healthy", "name": "Tampak sehat"},
                {"label": "black_spot", "name": "Bercak hitam"},
                {"label": "canker", "name": "Kanker jeruk"},
            ],
            "summary": "Ringkasan",
            "action": "Langkah berikutnya",
        },
        b"image",
    )

    assert (
        "Kondisi pada foto",
        "Belum dapat dipastikan dari foto",
    ) in streamlit.metrics
    assert any("tidak menyingkirkan penyakit" in message for message in streamlit.warnings)
    assert any(
        "Bercak hitam, Kanker jeruk" in message for message in streamlit.captions
    )


def test_local_models_display_general_fruit_categories_and_candidates(
    tmp_path, monkeypatch
):
    app, _ = _reload_modules(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "load_local_models", lambda: ("bundle", "net", "clip"))
    monkeypatch.setattr(
        app,
        "predict_image",
        lambda image, bundle, recognizer: {
            "label": "healthy",
            "confidence": 0.6,
            "class_probabilities": {"healthy": 0.6},
        },
    )
    monkeypatch.setattr(
        app,
        "recognize_fruit_zero_shot",
        lambda image, model: FruitRecognition(
            "Jeruk manis",
            0.55,
            (
                FruitCandidate("Jeruk manis", 0.55),
                FruitCandidate("Jeruk nipis", 0.12),
            ),
        ),
    )

    result = app.analyze_with_local_models(Image.new("RGB", (80, 60)))

    assert result["fruit_type"] == "Jeruk manis"
    assert result["fruit_type_confidence"] == 0.55
    assert result["fruit_type_candidates"] == [
        {"name": "Jeruk manis", "score": 0.55},
        {"name": "Jeruk nipis", "score": 0.12},
    ]
