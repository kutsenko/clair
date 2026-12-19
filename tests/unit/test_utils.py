import os
from pathlib import Path

from clair import is_image, is_video, read_text_file, build_user_content


def test_is_image_and_video_detection():
    assert is_image("photo.jpg")
    assert not is_image("document.txt")
    assert is_video("clip.mp4")
    assert not is_video("image.png")


def test_read_text_file_truncation(tmp_path):
    p = tmp_path / "test.txt"
    p.write_text("1234567890ABC", encoding="utf-8")
    content, truncated = read_text_file(str(p), max_chars=10)
    assert truncated is True
    assert content.endswith("[... truncated ...]")


def test_build_user_content():
    prompt = "Hello"
    attachments = [("file.txt", "content")]
    notes = ["note"]
    result = build_user_content(prompt, attachments, notes)
    assert "Hello" in result
    assert "file.txt" in result
    assert "content" in result
    assert "Video Notes" in result
    assert "- note" in result


class _ErrorResponse:
    def __init__(self, status, text):
        self.status_code = status
        self.text = text

    def raise_for_status(self):
        import clair

        raise clair.requests.HTTPError(f"{self.status_code} Client Error")


def test_raise_for_status_keeps_ollama_reason():
    import pytest

    from clair import _raise_for_status, requests

    resp = _ErrorResponse(400, '{"error":"\\"m\\" does not support generate"}')
    with pytest.raises(requests.HTTPError, match='"m" does not support generate'):
        _raise_for_status(resp)


def test_raise_for_status_reads_openai_style_message():
    import pytest

    from clair import _raise_for_status, requests

    resp = _ErrorResponse(400, '{"error": {"message": "Invalid image"}}')
    with pytest.raises(requests.HTTPError, match="Invalid image"):
        _raise_for_status(resp)


def test_raise_for_status_ignores_html_pages():
    import pytest

    from clair import _raise_for_status, requests

    resp = _ErrorResponse(400, "<html><body>Bad Request</body></html>")
    with pytest.raises(requests.HTTPError) as info:
        _raise_for_status(resp)
    assert str(info.value) == "400 Client Error"


def test_sniff_image_format_ignores_the_file_name():
    from clair import sniff_image_format

    assert sniff_image_format(b"\xff\xd8\xff\xe0rest") == "jpeg"
    assert sniff_image_format(b"\x89PNG\r\n\x1a\nrest") == "png"
    assert sniff_image_format(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "webp"
    assert sniff_image_format(b"\x00\x00\x00\x1cftypavif") == "avif"
    assert sniff_image_format(b"\x00\x00\x00\x18ftypheic") == "heic"
    assert sniff_image_format(b"plain text") is None


def test_prepare_image_passes_supported_formats_through():
    import base64

    from clair import prepare_image

    blob = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    # Named .jpg, but a PNG: sent unchanged with the right MIME type.
    b64, mime = prepare_image(blob, "image/jpeg", "a.jpg")
    assert base64.b64decode(b64) == blob
    assert mime == "image/png"


def test_prepare_image_converts_avif_named_jpg():
    import base64
    import io

    import pytest

    image = pytest.importorskip("PIL.Image")
    from PIL import features

    if not features.check("avif"):
        pytest.skip("Pillow without AVIF support")
    from clair import prepare_image

    out = io.BytesIO()
    image.new("RGB", (32, 24), "red").save(out, format="AVIF")
    b64, mime = prepare_image(out.getvalue(), "image/jpeg", "photo.jpg")
    assert mime == "image/jpeg"
    assert base64.b64decode(b64).startswith(b"\xff\xd8\xff")


def test_prepare_image_keeps_transparency_as_png():
    import base64
    import io

    import pytest

    image = pytest.importorskip("PIL.Image")
    from clair import prepare_image

    out = io.BytesIO()
    image.new("RGBA", (8, 8), (0, 255, 0, 100)).save(out, format="TIFF")
    b64, mime = prepare_image(out.getvalue(), None, "a.tif")
    assert mime == "image/png"
    assert base64.b64decode(b64).startswith(b"\x89PNG")
