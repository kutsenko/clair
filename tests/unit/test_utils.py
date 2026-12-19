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
