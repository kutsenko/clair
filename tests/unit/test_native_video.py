import base64
import sys

import pytest

import clair

VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42"
VIDEO_B64 = base64.b64encode(VIDEO_BYTES).decode("ascii")


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(VIDEO_BYTES)
    return path


@pytest.fixture
def no_frames(monkeypatch):
    """Fail loudly if frame extraction runs although native mode should skip it."""
    calls = []

    def fake_extract(*args, **kwargs):
        calls.append(args)
        return [("frame1", 0.0)], 1.0

    monkeypatch.setattr(clair, "extract_video_frames", fake_extract)
    return calls


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["clair.py", *argv])
    clair.main()


def test_openai_compatible_sends_video_url(monkeypatch, video, no_frames):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    sent = []
    monkeypatch.setattr(
        clair, "send_openai", lambda host, payload, **kw: sent.append(payload) or ""
    )
    _run(
        monkeypatch,
        *("-p", "Describe", "-f", str(video), "-b", "openai"),
        *("--host", "http://vllm:8000", "-m", "Qwen/Qwen4-VL"),
        *("--video-mode", "native"),
    )
    parts = sent[0]["messages"][0]["content"]
    assert parts[-1] == {
        "type": "video_url",
        "video_url": {"url": f"data:video/mp4;base64,{VIDEO_B64}"},
    }
    assert not any(p["type"] == "image_url" for p in parts)
    assert no_frames == []


def test_gemini_sends_inline_video(monkeypatch, video, no_frames):
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    sent = []
    monkeypatch.setattr(
        clair, "send_gemini", lambda host, payload, **kw: sent.append(payload) or ""
    )
    _run(
        monkeypatch,
        *("-p", "Describe", "-f", str(video), "-b", "gemini", "--video-mode", "native"),
    )
    parts = sent[0]["contents"][0]["parts"]
    assert parts[-1] == {"inline_data": {"mime_type": "video/mp4", "data": VIDEO_B64}}
    assert no_frames == []


def test_default_mode_still_extracts_frames(monkeypatch, video, no_frames):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    sent = []
    monkeypatch.setattr(
        clair, "send_openai", lambda host, payload, **kw: sent.append(payload) or ""
    )
    _run(monkeypatch, "-p", "Describe", "-f", str(video), "-b", "openai")
    parts = sent[0]["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url"]
    assert len(no_frames) == 1


def test_ollama_falls_back_to_frames_with_warning(
    monkeypatch, video, no_frames, capsys
):
    sent = []

    def fake_send(host, payload, images_present, user_content, stream):
        sent.append(payload)
        return ""

    monkeypatch.setattr(clair, "send_with_fallback", fake_send)
    _run(monkeypatch, "-p", "Describe", "-f", str(video), "--video-mode", "native")
    assert sent[0]["messages"][0]["images"] == ["frame1"]
    assert "does not accept video files" in capsys.readouterr().err


def test_native_with_describe_and_combine_is_rejected(monkeypatch, video, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    with pytest.raises(SystemExit) as exc:
        _run(
            monkeypatch,
            *("-p", "x", "-f", str(video), "-b", "gemini"),
            *("--video-mode", "native", "--describe-and-combine"),
        )
    assert exc.value.code == 1
    assert "--describe-and-combine" in capsys.readouterr().err


def test_gemini_large_video_warns(monkeypatch, tmp_path, no_frames, caplog):
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(clair, "GEMINI_INLINE_VIDEO_LIMIT", 4)
    monkeypatch.setattr(clair, "send_gemini", lambda *a, **kw: "")
    path = tmp_path / "big.webm"
    path.write_bytes(VIDEO_BYTES)
    _run(
        monkeypatch,
        *("-p", "x", "-f", str(path), "-b", "gemini", "--video-mode", "native"),
    )
    assert "~20 MB" in caplog.text


@pytest.mark.parametrize(
    "name, expected",
    [("a.mp4", "video/mp4"), ("a.webm", "video/webm"), ("a.unknown", "video/mp4")],
)
def test_video_mime(name, expected):
    assert clair.video_mime(name) == expected


def _llamacpp_sent(monkeypatch):
    sent = []
    monkeypatch.setattr(
        clair,
        "send_llamacpp",
        lambda host, payload, *a, **kw: sent.append(payload) or "",
    )
    return sent


def test_llamacpp_sends_video_natively_by_default(monkeypatch, video, no_frames):
    sent = _llamacpp_sent(monkeypatch)
    _run(monkeypatch, "-p", "Describe", "-f", str(video), "-b", "llamacpp", "-m", "q")
    parts = sent[0]["messages"][0]["content"]
    assert parts[-1] == {
        "type": "video_url",
        "video_url": {"url": f"data:video/mp4;base64,{VIDEO_B64}"},
    }
    assert no_frames == []


def test_llamacpp_frames_on_request(monkeypatch, video, no_frames):
    sent = _llamacpp_sent(monkeypatch)
    _run(
        monkeypatch,
        *("-p", "Describe", "-f", str(video), "-b", "llamacpp", "-m", "q"),
        *("--video-mode", "frames"),
    )
    parts = sent[0]["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url"]
    assert len(no_frames) == 1
