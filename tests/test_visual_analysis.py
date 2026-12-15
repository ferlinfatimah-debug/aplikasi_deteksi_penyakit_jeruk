from io import BytesIO

from PIL import Image, ImageDraw

from citracare.core import analyze_fruit_image, validate_image


def test_visual_analysis_requires_no_model_and_reports_visual_cues():
    image = Image.new("RGB", (160, 160), (235, 145, 35))
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 60, 100, 100), fill=(45, 35, 25))

    result = analyze_fruit_image(image)

    assert result["analysis_method"] == "visual_rules"
    assert result["display_name"] == "Bercak gelap/kontras terlihat"
    assert result["dark_spot_ratio"] > 0
    assert "bukan" in result["summary"]


def test_visual_analysis_does_not_claim_healthy_for_uniform_fruit():
    image = Image.new("RGB", (160, 160), (235, 145, 35))

    result = analyze_fruit_image(image)

    assert result["display_name"] == "Tidak tampak bercak kontras kuat"
    assert "tidak membuktikan" in result["summary"]


def test_validate_image_applies_camera_exif_orientation():
    image = Image.new("RGB", (120, 80), (235, 145, 35))
    exif = Image.Exif()
    exif[274] = 6
    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG", exif=exif)

    result = validate_image(image_bytes.getvalue())

    assert result.error is None
    assert result.image.size == (80, 120)
