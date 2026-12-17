import sys
from pathlib import Path

import pytest

import clair


def test_directory_processes_files(tmp_path, monkeypatch):
    responses = {"a.txt": "resp_a", "b.txt": "resp_b"}

    def fake_send(*args, **kwargs):
        user_content = kwargs.get("user_content", "")
        # determine which file is being processed by checking filename in prompt
        for name in responses:
            if name in user_content:
                print(responses[name])
                return responses[name]
        return ""

    monkeypatch.setattr(clair, "send_with_fallback", fake_send)

    dir_path = tmp_path / "files"
    dir_path.mkdir()
    for name in responses:
        (dir_path / name).write_text("data", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["clair.py", "-p", "hi", "-d", str(dir_path)])
    monkeypatch.chdir(tmp_path)
    clair.main()

    for name, resp in responses.items():
        outfile = dir_path / f"{name}.txt"
        assert outfile.read_text(encoding="utf-8") == resp


def test_directory_recurses(tmp_path, monkeypatch):
    responses = {"a.txt": "resp_a", "b.txt": "resp_b"}

    def fake_send(*args, **kwargs):
        user_content = kwargs.get("user_content", "")
        for name, resp in responses.items():
            if name in user_content:
                print(resp)
                return resp
        return ""

    monkeypatch.setattr(clair, "send_with_fallback", fake_send)

    root = tmp_path / "files"
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("data", encoding="utf-8")
    (root / "sub" / "b.txt").write_text("data", encoding="utf-8")

    out_dir = tmp_path / "out"

    monkeypatch.setattr(
        sys,
        "argv",
        ["clair.py", "-p", "hi", "-d", str(root), "-o", str(out_dir)],
    )
    monkeypatch.chdir(tmp_path)
    clair.main()

    assert (out_dir / "a.txt.txt").read_text(encoding="utf-8") == "resp_a"
    assert (out_dir / "sub" / "b.txt.txt").read_text(encoding="utf-8") == "resp_b"


def run_directory(monkeypatch, directory, *options, answer="answer"):
    """Run clair on a directory; return the names of the files that were sent."""
    sent = []
    original = clair.process_single

    def record(args):
        sent.extend(Path(f).name for f in args.files)
        original(args)

    with monkeypatch.context() as patch:
        patch.setattr(clair, "send_with_fallback", lambda *a, **k: answer)
        patch.setattr(clair, "process_single", record)
        patch.setattr(
            sys, "argv", ["clair.py", "-p", "hi", "-d", str(directory), *options]
        )
        clair.main()
    return sent


def names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_second_run_skips_processed_files(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.md").write_text("data", encoding="utf-8")
    (tmp_path / "b.txt").write_text("data", encoding="utf-8")

    assert run_directory(monkeypatch, tmp_path) == ["a.md", "b.txt"]
    assert run_directory(monkeypatch, tmp_path, answer="other") == []

    assert "Skipped 2 file(s)" in capsys.readouterr().err
    assert names(tmp_path) == ["a.md", "a.md.txt", "b.txt", "b.txt.txt"]
    assert (tmp_path / "a.md.txt").read_text(encoding="utf-8") == "answer"

    (tmp_path / "c.md").write_text("data", encoding="utf-8")
    assert run_directory(monkeypatch, tmp_path) == ["c.md"]


def test_reprocess_writes_numbered_files(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("data", encoding="utf-8")
    run_directory(monkeypatch, tmp_path, answer="zero")

    for answer in ("one", "two"):
        sent = run_directory(monkeypatch, tmp_path, "--reprocess", answer=answer)
        assert sent == ["a.md"]

    assert names(tmp_path) == ["a.md", "a.md-1.txt", "a.md-2.txt", "a.md.txt"]
    assert (tmp_path / "a.md.txt").read_text(encoding="utf-8") == "zero"
    assert (tmp_path / "a.md-1.txt").read_text(encoding="utf-8") == "one"
    assert (tmp_path / "a.md-2.txt").read_text(encoding="utf-8") == "two"
    assert run_directory(monkeypatch, tmp_path) == []


def test_answers_to_answers_from_older_versions_are_ignored(tmp_path, monkeypatch):
    for name in ("a.md", "a.md.txt", "a.md.txt.txt", "a.md.txt.txt.txt"):
        (tmp_path / name).write_text("data", encoding="utf-8")
    assert run_directory(monkeypatch, tmp_path, "--reprocess") == ["a.md"]


def test_empty_answer_is_processed_again(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("data", encoding="utf-8")
    run_directory(monkeypatch, tmp_path, answer="")
    assert run_directory(monkeypatch, tmp_path) == ["a.md"]
    assert names(tmp_path) == ["a.md", "a.md.txt"]
    assert (tmp_path / "a.md.txt").read_text(encoding="utf-8") == "answer"


def test_output_directory_inside_input_directory(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("data", encoding="utf-8")
    out_dir = tmp_path / "out"
    options = ("-o", str(out_dir))

    assert run_directory(monkeypatch, tmp_path, *options) == ["a.md"]
    assert run_directory(monkeypatch, tmp_path, *options) == []
    assert run_directory(monkeypatch, tmp_path, *options, "--reprocess") == ["a.md"]
    assert names(out_dir / "sub") == ["a.md-1.txt", "a.md.txt"]


def test_numbered_text_files_without_source_are_input(tmp_path, monkeypatch):
    for name in ("chapter-1.txt", "chapter-2.txt"):
        (tmp_path / name).write_text("data", encoding="utf-8")
    sent = run_directory(monkeypatch, tmp_path)
    assert sent == ["chapter-1.txt", "chapter-2.txt"]


def test_reprocess_requires_directory(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["clair.py", "-p", "hi", "--reprocess"])
    with pytest.raises(SystemExit):
        clair.main()
    assert "--reprocess requires -d" in capsys.readouterr().err
