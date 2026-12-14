import logging
import sys

import clair


def _fake_frames(*args, **kwargs):
    return [("f1", 0.0), ("f2", 1.5)], 3.0


def _run(monkeypatch, tmp_path, *extra):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"data")
    monkeypatch.setattr(clair, "extract_video_frames", _fake_frames)

    calls = []

    def fake_send(host, payload, images_present, user_content, stream):
        calls.append(payload)
        result = f"resp{len(calls)}"
        print(result)
        return result

    monkeypatch.setattr(clair, "send_with_fallback", fake_send)
    monkeypatch.setattr(
        sys,
        "argv",
        ["clair.py", "-p", "What happens?", "-f", str(video), "--describe-and-combine"]
        + list(extra),
    )
    monkeypatch.chdir(tmp_path)
    clair.main()
    return calls


def test_each_frame_is_described_alone_with_its_position(monkeypatch, tmp_path):
    calls = _run(monkeypatch, tmp_path)

    # One request per frame plus one combining request
    assert len(calls) == 3
    first, second, combine = (c["messages"][0] for c in calls)
    assert first["images"] == ["f1"]
    assert second["images"] == ["f2"]
    assert "frame 1 of 2 of video 'video.mp4' at 0.0 s" in first["content"]
    assert "frame 2 of 2 of video 'video.mp4' at 1.5 s" in second["content"]
    assert "What happens?" in first["content"]
    # Per-frame requests are never streamed
    assert calls[0]["stream"] is False and calls[1]["stream"] is False
    assert "images" not in combine


def test_combining_request_gets_all_descriptions_in_order(monkeypatch, tmp_path):
    calls = _run(monkeypatch, tmp_path)
    combine = calls[2]["messages"][0]["content"]
    assert combine.index("1. frame 1 of 2") < combine.index("2. frame 2 of 2")
    assert ": resp1" in combine and ": resp2" in combine
    assert "one continuous account" in combine
    assert "What happens?" in combine
    assert "3.0 s long" in combine


def test_only_the_combined_answer_is_printed(monkeypatch, tmp_path, capsys):
    _run(monkeypatch, tmp_path)
    assert capsys.readouterr().out == "resp3\n"


def test_per_frame_descriptions_are_logged(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="clair"):
        _run(monkeypatch, tmp_path, "-v")
    assert "Image 1/2 (frame 1 of 2 of video 'video.mp4' at 0.0 s): resp1" in (
        caplog.text
    )


def test_output_file_holds_the_combined_answer(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, "-o", "out.txt")
    assert (tmp_path / "out.txt").read_text() == "resp3"


def test_default_mode_tells_the_model_the_frame_times(monkeypatch, tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"data")
    monkeypatch.setattr(clair, "extract_video_frames", _fake_frames)
    calls = []
    monkeypatch.setattr(
        clair,
        "send_with_fallback",
        lambda host, payload, images_present, user_content, stream: calls.append(
            payload
        )
        or "",
    )
    monkeypatch.setattr(sys, "argv", ["clair.py", "-p", "hi", "-f", str(video)])
    clair.main()
    assert len(calls) == 1
    message = calls[0]["messages"][0]
    assert message["images"] == ["f1", "f2"]
    assert "chronological order, taken at 0.0 s, 1.5 s" in message["content"]
    assert "(3.0 s long)" in message["content"]


def test_extract_video_frames_returns_times(monkeypatch):
    import types

    class Capture:
        def __init__(self, path):
            self.pos = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return {7: 30, 5: 10.0}.get(prop, 0)  # 30 frames at 10 fps

        def set(self, prop, idx):
            self.pos = idx

        def read(self):
            return True, types.SimpleNamespace(shape=(10, 10, 3))

        def release(self):
            pass

    class Buf:
        def tobytes(self):
            return b"x"

    cv2 = types.SimpleNamespace(
        VideoCapture=Capture,
        imencode=lambda ext, frame: (True, Buf()),
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_POS_FRAMES=1,
        INTER_AREA=0,
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    frames, duration = clair.extract_video_frames("v.mp4", max_frames=3)
    assert duration == 3.0
    assert [round(t, 2) for _, t in frames] == [0.0, 1.4, 2.9]


def test_frame_by_frame_works_for_openai_style_backends(monkeypatch, tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"data")
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setattr(clair, "extract_video_frames", _fake_frames)
    sent = []

    def fake_openai(host, payload, api_key, stream):
        sent.append(payload)
        return f"r{len(sent)}"

    monkeypatch.setattr(clair, "send_openai", fake_openai)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "clair.py",
            "-p",
            "hi",
            "-f",
            str(video),
            "-b",
            "openai",
            "--describe-and-combine",
        ],
    )
    clair.main()
    kinds = [[p["type"] for p in s["messages"][0]["content"]] for s in sent]
    assert kinds == [["text", "image_url"], ["text", "image_url"], ["text"]]


def test_later_frames_are_described_by_their_changes(monkeypatch, tmp_path):
    calls = _run(monkeypatch, tmp_path)
    first, second = (c["messages"][0]["content"] for c in calls[:2])
    assert "setting in one short sentence" in first
    assert "previous image (frame 1 of 2 of video 'video.mp4' at 0.0 s)" in second
    assert "resp1" in second  # the previous description is passed on
    assert "only what is different" in second
    assert "Do not repeat anything that is unchanged" in second


def test_no_change_keeps_comparing_with_the_last_real_description(
    monkeypatch, tmp_path
):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"data")
    monkeypatch.setattr(
        clair,
        "extract_video_frames",
        lambda *a, **k: ([("f1", 0.0), ("f2", 1.0), ("f3", 2.0)], 3.0),
    )
    answers = iter(["red ball right", "No change.", "ball moved left", "story"])
    prompts = []

    def fake_send(host, payload, images_present, user_content, stream):
        prompts.append(payload["messages"][0]["content"])
        return next(answers)

    monkeypatch.setattr(clair, "send_with_fallback", fake_send)
    monkeypatch.setattr(
        sys,
        "argv",
        ["clair.py", "-p", "hi", "-f", str(video), "--describe-and-combine"],
    )
    clair.main()
    third = prompts[2]
    assert "was described:\nred ball right\n" in third
    assert "previous image (frame 1 of 3" in third


def test_old_flag_still_works_with_a_warning(monkeypatch, tmp_path, capsys):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"data")
    monkeypatch.setattr(clair, "extract_video_frames", _fake_frames)
    calls = []
    monkeypatch.setattr(
        clair,
        "send_with_fallback",
        lambda host, payload, images_present, user_content, stream: calls.append(1)
        or "x",
    )
    monkeypatch.setattr(
        sys, "argv", ["clair.py", "-p", "hi", "-f", str(video), "--frame-by-frame"]
    )
    clair.main()
    assert len(calls) == 3
    assert "use --describe-and-combine" in capsys.readouterr().err


def test_old_flag_is_hidden_from_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["clair.py", "-h"])
    try:
        clair.main()
    except SystemExit:
        pass
    out = capsys.readouterr().out
    assert "--describe-and-combine" in out and "--frame-by-frame" not in out
