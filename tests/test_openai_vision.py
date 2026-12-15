import base64
import json
from io import BytesIO
from urllib.request import Request

import pytest
from PIL import Image

from citracare.openai_vision import (
    OPENAI_RESPONSES_URL,
    OpenAIVisionError,
    analyze_citrus_photo,
)


def _assessment(**overrides):
    result = {
        "fruit_type": "lime",
        "fruit_confidence": "medium",
        "condition": "uncertain",
        "condition_confidence": "low",
        "observed_signs": "Buah tampak hijau dan berkulit berpori.",
        "explanation": "Jenis buah diperkirakan jeruk nipis, tetapi foto saja tidak memastikan penyakit.",
        "recommendation": "Periksa buah dan pohonnya langsung.",
    }
    result.update(overrides)
    return result


def _api_response(result):
    return json.dumps(
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(result),
                        }
                    ],
                }
            ],
        }
    ).encode()


def test_analyze_citrus_photo_sends_image_and_requests_structured_output(
    monkeypatch,
):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return BytesIO(_api_response(_assessment()))

    monkeypatch.setattr("citracare.openai_vision.urllib.request.urlopen", fake_urlopen)

    result = analyze_citrus_photo(Image.new("RGB", (80, 60), "green"), "test-key")

    request = captured["request"]
    assert isinstance(request, Request)
    assert request.full_url == OPENAI_RESPONSES_URL
    assert request.get_header("Authorization") == "Bearer test-key"
    assert captured["timeout"] > 0
    payload = json.loads(request.data)
    assert payload["store"] is False
    assert payload["text"]["format"]["type"] == "json_schema"
    image_url = payload["input"][0]["content"][1]["image_url"]
    assert image_url.startswith("data:image/jpeg;base64,")
    image_data = base64.b64decode(image_url.split(",", maxsplit=1)[1])
    assert Image.open(BytesIO(image_data)).size == (80, 60)
    assert result["fruit_type"] == "lime"
    assert result["condition"] == "uncertain"


def test_analyze_citrus_photo_prevents_disease_prediction_for_non_citrus(
    monkeypatch,
):
    def fake_urlopen(request, timeout):
        return BytesIO(
            _api_response(
                _assessment(fruit_type="non_citrus", condition="canker")
            )
        )

    monkeypatch.setattr("citracare.openai_vision.urllib.request.urlopen", fake_urlopen)

    result = analyze_citrus_photo(Image.new("RGB", (80, 60)), "test-key")

    assert result["fruit_type"] == "non_citrus"
    assert result["condition"] == "uncertain"


def test_analyze_citrus_photo_rejects_missing_api_key():
    with pytest.raises(OpenAIVisionError, match="API key"):
        analyze_citrus_photo(Image.new("RGB", (80, 60)), " ")


def test_analyze_citrus_photo_rejects_invalid_structured_result(monkeypatch):
    def fake_urlopen(request, timeout):
        return BytesIO(_api_response(_assessment(fruit_type="kumquat")))

    monkeypatch.setattr("citracare.openai_vision.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(OpenAIVisionError, match="format analisis"):
        analyze_citrus_photo(Image.new("RGB", (80, 60)), "test-key")


def test_analyze_citrus_photo_reports_refusal(monkeypatch):
    refusal_response = json.dumps(
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "refusal", "refusal": "Cannot analyze"}],
                }
            ],
        }
    ).encode()

    def fake_urlopen(request, timeout):
        return BytesIO(refusal_response)

    monkeypatch.setattr("citracare.openai_vision.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(OpenAIVisionError, match="tidak dapat menganalisis"):
        analyze_citrus_photo(Image.new("RGB", (80, 60)), "test-key")
