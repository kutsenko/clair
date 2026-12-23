"""Tests for clair_view: everything that works without GTK."""

import os
import sys
import types

import pytest

import clair_view as view


@pytest.fixture
def xdg(tmp_path, monkeypatch):
    """Point config, data and state directories into tmp_path."""
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    return tmp_path


def write_config(text):
    path = view.config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


@pytest.mark.parametrize(
    "environ, expected",
    [
        ({"LANG": "de_DE.UTF-8"}, "de"),
        ({"LANG": "en_GB.UTF-8"}, "en"),
        ({"LANGUAGE": "de_AT:en", "LANG": "en_US.UTF-8"}, "de"),
        ({"LC_ALL": "fr_FR.UTF-8", "LANG": "de_DE.UTF-8"}, "en"),
    ],
)
def test_system_language(environ, expected):
    assert view.system_language(environ) == expected


def test_every_language_has_every_text():
    assert set(view.TEXTS["de"]) == set(view.TEXTS["en"])


def test_default_prompt_per_file_type():
    config = view.Config()
    assert "Bild" in view.default_prompt("/x/a.JPG", config, "de")
    assert "Video" in view.default_prompt("/x/a.mp4", config, "de")
    assert "Dokument" in view.default_prompt("/x/a.pdf", config, "de")
    assert "picture" in view.default_prompt("/x/a.png", config, "en")


def test_configured_prompt_wins():
    config = view.Config(prompt="What colour is it?")
    assert view.default_prompt("/x/a.mp4", config, "de") == "What colour is it?"


def test_file_kind():
    assert view.file_kind("a.webp") == "image"
    assert view.file_kind("a.MOV") == "video"
    assert view.file_kind("a.docx") == "document"
    assert view.file_kind("a.txt") == "other"


@pytest.mark.parametrize(
    "line, segments",
    [
        ("## Overview", [("Overview", "heading")]),
        ("**Note:** red", [("Note:", "bold"), (" red", "")]),
        ("* a **b** *c*", [("• ", ""), ("a ", ""), ("b", "bold"), (" c", "")]),
        ("  - nested", [("  • ", ""), ("nested", "")]),
        ("---", []),
        ("2 * 3 * 4 = 24", [("2 * 3 * 4 = 24", "")]),
        ("run `ls`", [("run ls", "")]),
        ("", []),
    ],
)
def test_markdown_line(line, segments):
    assert view.markdown_line(line) == segments


def test_plain_text_drops_markdown_marks():
    answer = "## Title\n\n**A:** b\n* c\n---\nd\n"
    assert view.plain_text(answer) == "Title\n\nA: b\n• c\nd"


def test_save_answer_uses_directory_mode_names(tmp_path):
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"x")
    assert view.save_answer(str(source), "one") == str(source) + ".txt"
    assert view.save_answer(str(source), "two") == str(source) + "-1.txt"
    assert (tmp_path / "photo.jpg-1.txt").read_text(encoding="utf-8") == "two"


def test_empty_result_file_is_reused(tmp_path):
    source = tmp_path / "photo.jpg"
    (tmp_path / "photo.jpg.txt").write_text("", encoding="utf-8")
    assert view.next_result_path(str(source)) == str(source) + ".txt"


def test_load_config(xdg):
    write_config('backend = "claude"\nhost = " http://h:1 "\nmodel = "m"\n')
    config = view.load_config()
    assert (config.backend, config.host, config.model) == ("claude", "http://h:1", "m")
    assert config.service == "Anthropic Claude"
    assert config.needs_consent
    assert config.problems == []


def test_missing_config_gives_ollama(xdg):
    config = view.load_config()
    assert config.backend == "ollama"
    assert not config.needs_consent


def test_bad_config_is_reported_not_fatal(xdg):
    write_config('backend = "nope"\ncolour = "red"\nmodel = 3\n')
    config = view.load_config()
    assert config.backend == "ollama"
    assert len(config.problems) == 3

    write_config("backend = \n")
    assert view.load_config().problems


def test_consent_is_remembered(xdg):
    assert view.consent_given("ollama")
    assert not view.consent_given("openai")
    view.remember_consent("openai")
    assert view.consent_given("openai")
    assert not view.consent_given("gemini")


def test_clair_command():
    config = view.Config(backend="ollama", host="http://h:11434", model="gemma")
    assert view.clair_command("/bin/clair", config, "/p/a b.jpg", "Hi?") == [
        "/bin/clair",
        "-p",
        "Hi?",
        "-f",
        "/p/a b.jpg",
        "-b",
        "ollama",
        "--stream",
        "--host",
        "http://h:11434",
        "-m",
        "gemma",
    ]
    assert "--host" not in view.clair_command("c", view.Config(), "f", "p")


def test_find_clair_prefers_config(tmp_path, monkeypatch):
    clair = tmp_path / "clair"
    clair.write_text("#!/bin/sh\n", encoding="utf-8")
    clair.chmod(0o755)
    monkeypatch.delenv(view.ENV_CLAIR_BIN, raising=False)
    assert view.find_clair(view.Config(clair=str(clair))) == str(clair)
    monkeypatch.setenv(view.ENV_CLAIR_BIN, str(clair))
    assert view.find_clair(view.Config(clair=str(tmp_path / "missing"))) == str(clair)


def test_error_message():
    stderr = "[WARN] x\n[ERROR] Request to Ollama failed: refused\n"
    assert view.error_message(stderr) == "Request to Ollama failed: refused"
    assert view.error_message("Traceback\nValueError: bad\n") == "ValueError: bad"
    assert view.error_message("") == ""


def test_desktop_file():
    text = view.render_desktop_file('/home/a b/bin/clair-view "x" 100%')
    assert 'Exec="/home/a b/bin/clair-view \\"x\\" 100%%" %F' in text
    assert "MimeType=image/jpeg;" in text
    assert "GenericName[de]=Mit Clair erkennen" in text


class FakeFile:
    def __init__(self, path, mime, scheme="file", directory=False):
        self.path, self.mime, self.scheme, self.directory = (
            path,
            mime,
            scheme,
            directory,
        )

    def get_uri_scheme(self):
        return self.scheme

    def is_directory(self):
        return self.directory

    def get_mime_type(self):
        return self.mime

    def get_location(self):
        return types.SimpleNamespace(get_path=lambda: self.path)


@pytest.fixture
def extension(monkeypatch, tmp_path):
    """Load the generated Nautilus extension against stand-in gi modules."""

    class MenuItem:
        def __init__(self, name, label, tip):
            self.name, self.label, self.tip = name, label, tip
            self.handlers = []

        def connect(self, signal, callback, *data):
            self.handlers.append((callback, data))

        def activate(self):
            for callback, data in self.handlers:
                callback(self, *data)

    nautilus = types.SimpleNamespace(
        MenuProvider=type("MenuProvider", (), {}), MenuItem=MenuItem
    )
    gobject = types.SimpleNamespace(GObject=type("GObject", (), {}))
    repository = types.ModuleType("gi.repository")
    repository.Nautilus, repository.GObject = nautilus, gobject
    gi = types.ModuleType("gi")
    gi.repository = repository
    monkeypatch.setitem(sys.modules, "gi", gi)
    monkeypatch.setitem(sys.modules, "gi.repository", repository)

    source = view.render_extension("/opt/bin/clair-view")
    namespace = {"__name__": "clair_view_nautilus"}
    exec(compile(source, "clair_view_nautilus.py", "exec"), namespace)
    return namespace


def test_extension_menu_entry(extension, monkeypatch):
    monkeypatch.setenv("LANG", "de_DE.UTF-8")
    provider = extension["ClairViewMenuProvider"]()
    files = [
        FakeFile("/p/a.jpg", "image/jpeg"),
        FakeFile("/p/b.pdf", "application/pdf"),
    ]
    (item,) = provider.get_file_items(files)
    assert item.label == "Mit Clair erkennen"

    started = []
    monkeypatch.setattr(
        extension["subprocess"], "Popen", lambda cmd, **kw: started.append(cmd)
    )
    item.activate()
    assert started == [["/opt/bin/clair-view", "--", "/p/a.jpg", "/p/b.pdf"]]


def test_extension_old_signature(extension):
    provider = extension["ClairViewMenuProvider"]()
    assert provider.get_file_items(None, [FakeFile("/p/a.mp4", "video/mp4")])


@pytest.mark.parametrize(
    "files",
    [
        [FakeFile("/p/a.jpg", "image/jpeg"), FakeFile("/p/t.txt", "text/plain")],
        [FakeFile("/p", "inode/directory", directory=True)],
        [FakeFile("/p/a.jpg", "image/jpeg", scheme="sftp")],
        [FakeFile("/p/a.svg", "image/svg+xml")],
        [],
    ],
)
def test_extension_hides_entry(extension, files):
    assert extension["ClairViewMenuProvider"]().get_file_items(files) == []


def test_install_and_uninstall(xdg, monkeypatch, capsys):
    monkeypatch.setenv(view.ENV_SELF_BIN, "/opt/bin/clair-view")
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama.example:11434")
    assert view.main(["--install"]) == 0

    extension = open(view.extension_path(), encoding="utf-8").read()
    assert "CLAIR_VIEW = '/opt/bin/clair-view'" in extension
    assert (
        'Exec="/opt/bin/clair-view" %F'
        in open(view.desktop_path(), encoding="utf-8").read()
    )
    config = view.load_config()
    assert config.host == "http://ollama.example:11434"
    assert config.problems == []

    write_config('backend = "gemini"\n')
    view.main(["--install"])
    assert view.load_config().backend == "gemini"  # existing config is kept

    assert view.main(["--uninstall"]) == 0
    assert not os.path.exists(view.extension_path())
    assert not os.path.exists(view.desktop_path())
    assert os.path.exists(view.config_path())
    assert "Restart Nautilus" in capsys.readouterr().out


def test_restart_command(monkeypatch):
    monkeypatch.delenv(view.ENV_RESTARTED, raising=False)
    monkeypatch.setattr(view.os.path, "isfile", lambda p: p == view.SYSTEM_PYTHON)
    monkeypatch.setattr(view.sys, "executable", "/venv/bin/python")
    command = view.restart_command(["--", "/p/a.jpg"])
    assert command[:2] == [view.SYSTEM_PYTHON, "-I"]
    assert command[2].endswith("clair_view.py")
    assert command[3:] == ["--", "/p/a.jpg"]

    monkeypatch.setenv(view.ENV_RESTARTED, "1")
    assert view.restart_command([]) is None


def test_restart_command_in_venv_of_system_python(monkeypatch):
    # Ubuntu's pipx builds its venvs from /usr/bin/python3: same interpreter,
    # but without the system's site-packages, so a restart is still needed.
    monkeypatch.delenv(view.ENV_RESTARTED, raising=False)
    monkeypatch.setattr(view.os.path, "isfile", lambda p: p == view.SYSTEM_PYTHON)
    monkeypatch.setattr(view.os.path, "realpath", lambda p: "/usr/bin/python3.14")
    monkeypatch.setattr(view.sys, "prefix", "/home/u/.local/share/pipx/venvs/clair")
    monkeypatch.setattr(view.sys, "base_prefix", "/usr")
    assert view.restart_command(["/p/a.jpg"])[0] == view.SYSTEM_PYTHON

    monkeypatch.setattr(view.sys, "prefix", "/usr")
    assert view.restart_command(["/p/a.jpg"]) is None


def test_main_without_gtk_reports_error(monkeypatch, capsys):
    monkeypatch.setattr(view, "gtk_available", lambda: False)
    monkeypatch.setattr(view, "restart_command", lambda argv: None)
    monkeypatch.setattr(view.shutil, "which", lambda name: None)
    assert view.main(["/p/a.jpg"]) == 1
    assert "python3-gi" in capsys.readouterr().err


def test_report_error_notifies_without_terminal(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(view.shutil, "which", lambda name: "/usr/bin/notify-send")
    monkeypatch.setattr(view.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    view.report_error("broken")
    assert "[ERROR] broken" in capsys.readouterr().err
    assert calls and calls[0][0] == "/usr/bin/notify-send"
    assert calls[0][-1] == "broken"


def test_bool_settings(xdg):
    write_config("sound = false\nlive_answer = true\n")
    config = view.load_config()
    assert (config.sound, config.live_answer) == (False, True)
    assert config.problems == []

    write_config('sound = "no"\n')
    config = view.load_config()
    assert config.sound is True
    assert "'sound' must be true or false" in config.problems[0]


def test_default_config_plays_sound_and_waits_for_the_whole_answer(xdg):
    write_config(view.CONFIG_TEMPLATE.format(host=""))
    config = view.load_config()
    assert config.problems == []
    assert config.sound and not config.live_answer


def test_sound_command_prefers_canberra():
    found = {"canberra-gtk-play": "/usr/bin/canberra-gtk-play", "pw-play": "/b/pw"}
    command = view.sound_command("done", which=found.get)
    assert command[:3] == ["/usr/bin/canberra-gtk-play", "--id", "complete"]


def test_sound_command_plays_theme_file(monkeypatch):
    wanted = "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga"
    monkeypatch.setattr(view.os.path, "isfile", lambda p: p == wanted)
    command = view.sound_command("failed", which={"paplay": "/usr/bin/paplay"}.get)
    assert command == ["/usr/bin/paplay", wanted]
    assert view.sound_command("done", which=lambda name: None) is None


def test_script_passes_selected_files(tmp_path):
    import subprocess

    fake = tmp_path / "clair-view"
    fake.write_text('#!/bin/sh\nfor a in "$@"; do echo "[$a]"; done\n')
    fake.chmod(0o755)
    script = tmp_path / "script"
    script.write_text(view.render_script(str(fake)))
    script.chmod(0o755)
    env = {"NAUTILUS_SCRIPT_SELECTED_FILE_PATHS": "/p/a b.jpg\n/p/*.png\n"}
    out = subprocess.run([str(script), "x"], env=env, capture_output=True, text=True)
    assert out.stdout.splitlines() == ["[--]", "[/p/a b.jpg]", "[/p/*.png]"]


def test_add_accel_keeps_other_lines(tmp_path):
    path = str(tmp_path / "nautilus" / "scripts-accels")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as fh:
        fh.write("; my shortcuts\nF4 Terminal\n\n")
    message = view.add_accel(path, "<Control><Alt>c", "Mit Clair erkennen")
    assert message.startswith("Added")
    # Blank lines end Nautilus' reading of the file, so none may stay in front.
    assert open(path).read() == (
        "; my shortcuts\nF4 Terminal\n<Control><Alt>c Mit Clair erkennen\n"
    )
    assert view.add_accel(path, "<Control><Alt>c", "Mit Clair erkennen").startswith(
        "Kept"
    )
    assert view.add_accel(path, "F4", "Other").startswith("Note")

    assert view.remove_accels(path, ["Mit Clair erkennen"])
    assert open(path).read() == "; my shortcuts\nF4 Terminal\n"


def test_install_adds_script_with_shortcut(xdg, monkeypatch):
    monkeypatch.setenv(view.ENV_SELF_BIN, "/opt/bin/clair-view")
    monkeypatch.setenv("LANGUAGE", "de")
    assert view.main(["--install"]) == 0
    script = view.script_path()
    assert os.path.basename(script) == "Mit Clair erkennen"
    assert os.access(script, os.X_OK)
    assert "exec /opt/bin/clair-view --" in open(script).read()
    accels = open(view.accels_path()).read()
    assert accels == "<Control><Alt>c Mit Clair erkennen\n"

    assert view.main(["--uninstall"]) == 0
    assert not os.path.exists(script)
    assert open(view.accels_path()).read() == ""


def test_llamacpp_is_local_and_thinking_can_be_switched_off(xdg):
    write_config(
        'backend = "llamacpp"\nhost = "http://box:8080/v1"\nthinking = false\n'
    )
    config = view.load_config()
    assert config.problems == []
    assert not config.needs_consent
    assert config.service == "llama.cpp"
    command = view.clair_command("/bin/clair", config, "/p/a.jpg", "q")
    assert command[-1] == "--no-thinking"
    assert command[command.index("-b") + 1] == "llamacpp"


def test_install_writes_clair_config(xdg, monkeypatch, tmp_path):
    fake = tmp_path / "clair"
    fake.write_text(
        "#!/bin/sh\n"
        '[ "$1" = --init-config ] || exit 2\n'
        'mkdir -p "$XDG_CONFIG_HOME/clair"\n'
        'echo x > "$XDG_CONFIG_HOME/clair/config.toml"\n'
        'echo "Wrote $XDG_CONFIG_HOME/clair/config.toml"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv(view.ENV_CLAIR_BIN, str(fake))
    monkeypatch.setenv(view.ENV_SELF_BIN, "/opt/bin/clair-view")
    assert view.main(["--install"]) == 0
    assert os.path.exists(os.path.join(view.config_home(), "clair", "config.toml"))


def test_window_switch_overrides_thinking_from_config(xdg):
    config = view.Config(thinking=False)
    assert "--no-thinking" in view.clair_command("c", config, "f", "p")
    assert "--no-thinking" not in view.clair_command(
        "c", config, "f", "p", thinking=True
    )
    on = view.Config(thinking=True)
    assert "--no-thinking" in view.clair_command("c", on, "f", "p", thinking=False)


def test_thinking_switch_is_labelled_in_both_languages():
    for language in ("en", "de"):
        t = view.texts(language)
        assert t["thinking"].count("_") == 1
        assert "Ctrl+T" in t["thinking_tip"] or "Strg+T" in t["thinking_tip"]


def test_file_list_and_save_all_texts_in_both_languages():
    for language in ("en", "de"):
        t = view.texts(language)
        assert "Ctrl+Shift+S" in t["save_all_tip"] or "Strg+Umschalt+S" in (
            t["save_all_tip"]
        )
        position = t["file_position"].format(index=2, total=5, name="a.jpg", state="x")
        assert "2" in position and "5" in position and "a.jpg" in position
        assert "{count}" in t["saved_all"] and "{missing}" in t["saved_some"]
        assert t["busy"]
