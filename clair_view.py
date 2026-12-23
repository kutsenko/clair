#!/usr/bin/env python3
"""clair-view: show what clair recognises in a file, in a desktop window.

This module holds everything that works without GTK: configuration, default
questions, the clair command line, result file names, consent for cloud
backends, and installing the Nautilus extension and the ``.desktop`` file.
The window itself lives in ``clair_view_gtk`` and is imported only when needed.

See docs/clair-view.md for the concept.
"""

from __future__ import annotations

import argparse
import glob
import json
import locale
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

APP_ID = "io.github.kutsenko.ClairView"
SYSTEM_PYTHON = "/usr/bin/python3"

# Environment variables used to hand paths to the restarted process.
ENV_CLAIR_BIN = "CLAIR_VIEW_CLAIR"
ENV_SELF_BIN = "CLAIR_VIEW_SELF"
ENV_RESTARTED = "CLAIR_VIEW_RESTARTED"

IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp", "image/gif")
VIDEO_TYPES = ("video/mp4", "video/quicktime", "video/webm")
DOCUMENT_TYPES = (
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
)
SUPPORTED_TYPES = IMAGE_TYPES + VIDEO_TYPES + DOCUMENT_TYPES

EXTENSION_KINDS = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".webp": "image",
    ".gif": "image",
    ".mp4": "video",
    ".mov": "video",
    ".webm": "video",
    ".pdf": "document",
    ".docx": "document",
}

BACKEND_NAMES = {
    "ollama": "Ollama",
    "llamacpp": "llama.cpp",
    "openai": "OpenAI",
    "huggingface": "Hugging Face",
    "xai": "xAI",
    "gemini": "Google Gemini",
    "claude": "Anthropic Claude",
}
# Backends that run on a server the user controls; no consent needed.
LOCAL_BACKENDS = {"ollama", "llamacpp"}

# --------------------------------------------------------------------------
# Language
# --------------------------------------------------------------------------

TEXTS: Dict[str, Dict[str, str]] = {
    "en": {
        "menu_label": "Recognise with Clair",
        "menu_tip": "Let clair describe the selected files",
        "app_name": "Clair",
        "app_comment": "Describe pictures, videos and documents with AI",
        "prompt_image": "Describe this picture. Answer in English.",
        "prompt_video": "Describe what happens in this video. Answer in English.",
        "prompt_document": "Summarise this document. Answer in English.",
        "preset_describe": "Describe",
        "preset_describe_text": "Describe this file in detail. Answer in English.",
        "preset_ocr": "Read the text",
        "preset_ocr_text": (
            "Write out all text visible in this file, keeping its order."
            " Answer in English unless the text is in another language."
        ),
        "preset_alt": "Alt text",
        "preset_alt_text": (
            "Write a short alt text (one or two sentences) for this picture,"
            " for people who cannot see it. Answer in English."
        ),
        "preset_summary": "Summarise",
        "preset_summary_text": "Summarise the content in a few sentences."
        " Answer in English.",
        "question": "Question",
        "ask": "Ask",
        "ask_tip": "Ask again with this question (Ctrl+R)",
        "presets_tip": "Ready-made questions",
        "thinking": "_Think first",
        "thinking_tip": (
            "Let the model think before it answers: slower, more careful"
            " (Ctrl+T, then ask again)"
        ),
        "answer": "Answer",
        "preview": "Preview: {name}",
        "copy": "Copy",
        "copy_tip": "Copy the whole answer (Ctrl+Shift+C)",
        "save": "Save",
        "save_tip": "Save the answer next to the file (Ctrl+S)",
        "save_all": "Save all",
        "save_all_tip": "Save the answers for all files (Ctrl+Shift+S)",
        "saved_all": "Answers saved: {count}",
        "saved_some": "Answers saved: {count}; not ready yet: {missing}",
        "files": "Files",
        "file_position": "File {index} of {total}: {name}, {state}",
        "busy": "Working",
        "waiting": "Waiting",
        "working": "Clair is working on {name} …",
        "done": "Done",
        "failed": "Failed",
        "stopped": "Stopped",
        "answer_ready": "Answer ready for {name}",
        "copied": "Answer copied",
        "saved": "Saved as {name}",
        "save_failed": "Could not save: {error}",
        "nothing_to_save": "There is no answer yet",
        "try_again": "Try again",
        "error_prefix": "Clair failed: {error}",
        "empty_answer": "Clair returned no answer.",
        "clair_missing": (
            "The clair command was not found. Install it with:"
            ' pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"'
        ),
        "consent_title": "Send files to {service}?",
        "consent_body": (
            "The configured backend is {service}. The selected files will be"
            " uploaded to this service to be recognised."
        ),
        "consent_cancel": "Cancel",
        "consent_once": "Send this time",
        "consent_always": "Always allow",
        "consent_refused": "Not sent to {service}",
        "choose_files": "Choose files to recognise",
        "no_files": "No file chosen.",
    },
    "de": {
        "menu_label": "Mit Clair erkennen",
        "menu_tip": "Die ausgewählten Dateien von clair beschreiben lassen",
        "app_name": "Clair",
        "app_comment": "Bilder, Videos und Dokumente mit KI beschreiben",
        "prompt_image": "Beschreibe dieses Bild. Antworte auf Deutsch.",
        "prompt_video": "Beschreibe, was in diesem Video passiert."
        " Antworte auf Deutsch.",
        "prompt_document": "Fasse dieses Dokument zusammen. Antworte auf Deutsch.",
        "preset_describe": "Beschreiben",
        "preset_describe_text": "Beschreibe diese Datei ausführlich."
        " Antworte auf Deutsch.",
        "preset_ocr": "Text lesen",
        "preset_ocr_text": (
            "Gib den gesamten sichtbaren Text dieser Datei in der richtigen"
            " Reihenfolge wieder, in der Sprache, in der er geschrieben ist."
        ),
        "preset_alt": "Alternativtext",
        "preset_alt_text": (
            "Schreibe einen kurzen Alternativtext (ein bis zwei Sätze) für"
            " dieses Bild, für Menschen, die es nicht sehen können."
            " Antworte auf Deutsch."
        ),
        "preset_summary": "Zusammenfassen",
        "preset_summary_text": "Fasse den Inhalt in wenigen Sätzen zusammen."
        " Antworte auf Deutsch.",
        "question": "Frage",
        "ask": "Fragen",
        "ask_tip": "Mit dieser Frage neu fragen (Strg+R)",
        "presets_tip": "Vorgefertigte Fragen",
        "thinking": "_Gründlich nachdenken",
        "thinking_tip": (
            "Das Modell vor der Antwort nachdenken lassen: langsamer, sorgfältiger"
            " (Strg+T, dann neu fragen)"
        ),
        "answer": "Antwort",
        "preview": "Vorschau: {name}",
        "copy": "Kopieren",
        "copy_tip": "Die ganze Antwort kopieren (Strg+Umschalt+C)",
        "save": "Speichern",
        "save_tip": "Die Antwort neben der Datei speichern (Strg+S)",
        "save_all": "Alle speichern",
        "save_all_tip": "Die Antworten zu allen Dateien speichern (Strg+Umschalt+S)",
        "saved_all": "Antworten gespeichert: {count}",
        "saved_some": "Antworten gespeichert: {count}; noch nicht fertig: {missing}",
        "files": "Dateien",
        "file_position": "Datei {index} von {total}: {name}, {state}",
        "busy": "In Arbeit",
        "waiting": "Wartet",
        "working": "Clair bearbeitet {name} …",
        "done": "Fertig",
        "failed": "Fehlgeschlagen",
        "stopped": "Abgebrochen",
        "answer_ready": "Antwort fertig für {name}",
        "copied": "Antwort kopiert",
        "saved": "Gespeichert als {name}",
        "save_failed": "Speichern fehlgeschlagen: {error}",
        "nothing_to_save": "Es gibt noch keine Antwort",
        "try_again": "Erneut versuchen",
        "error_prefix": "Clair ist fehlgeschlagen: {error}",
        "empty_answer": "Clair hat keine Antwort geliefert.",
        "clair_missing": (
            "Der Befehl clair wurde nicht gefunden. Installieren mit:"
            ' pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"'
        ),
        "consent_title": "Dateien an {service} senden?",
        "consent_body": (
            "Als Backend ist {service} eingestellt. Die ausgewählten Dateien"
            " werden zur Erkennung zu diesem Dienst hochgeladen."
        ),
        "consent_cancel": "Abbrechen",
        "consent_once": "Diesmal senden",
        "consent_always": "Immer erlauben",
        "consent_refused": "Nicht an {service} gesendet",
        "choose_files": "Dateien zum Erkennen auswählen",
        "no_files": "Keine Datei ausgewählt.",
    },
}


def system_language(environ: Optional[Dict[str, str]] = None) -> str:
    """Return the interface language: 'de' for German locales, else 'en'."""
    environ = os.environ if environ is None else environ
    for name in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        value = environ.get(name, "")
        if value:
            # LANGUAGE may list several, e.g. "de_DE:en".
            first = value.split(":")[0]
            return "de" if first.lower().startswith("de") else "en"
    try:
        current = locale.getlocale(locale.LC_MESSAGES)[0] or ""
    except (AttributeError, ValueError):
        current = ""
    return "de" if current.lower().startswith("de") else "en"


def texts(language: Optional[str] = None) -> Dict[str, str]:
    return TEXTS.get(language or system_language(), TEXTS["en"])


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def file_kind(path: str) -> str:
    """Classify a file as 'image', 'video', 'document' or 'other'."""
    return EXTENSION_KINDS.get(os.path.splitext(path)[1].lower(), "other")


def default_prompt(path: str, config: "Config", language: str) -> str:
    """The question asked first: the configured one, else one per file type."""
    if config.prompt:
        return config.prompt
    kind = file_kind(path)
    key = {"video": "prompt_video", "document": "prompt_document"}.get(
        kind, "prompt_image"
    )
    return texts(language)[key]


def presets(language: str) -> List[tuple]:
    """Ready-made questions as (label, question) pairs."""
    t = texts(language)
    return [
        (t["preset_describe"], t["preset_describe_text"]),
        (t["preset_ocr"], t["preset_ocr_text"]),
        (t["preset_alt"], t["preset_alt_text"]),
        (t["preset_summary"], t["preset_summary_text"]),
    ]


# --------------------------------------------------------------------------
# Answer text
# --------------------------------------------------------------------------

# Models often answer in Markdown. Shown raw, screen readers read out every
# "*" and "#", so lines are turned into plain text with bold parts instead.
Segment = Tuple[str, str]  # (text, style) with style "", "bold" or "heading"

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_BULLET = re.compile(r"^(\s*)[*+-]\s+(.*)$")
_RULE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_ITALIC = re.compile(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])")
_CODE = re.compile(r"`([^`]+)`")


def _clean(text: str) -> str:
    return _CODE.sub(r"\1", _ITALIC.sub(r"\1", text))


def _inline(text: str, style: str = "") -> List[Segment]:
    segments: List[Segment] = []
    position = 0
    for match in _BOLD.finditer(text):
        if match.start() > position:
            segments.append((_clean(text[position : match.start()]), style))
        segments.append((_clean(match.group(1) or match.group(2)), style or "bold"))
        position = match.end()
    if position < len(text):
        segments.append((_clean(text[position:]), style))
    return segments


def markdown_line(line: str) -> List[Segment]:
    """Turn one line of Markdown into styled plain-text segments."""
    if _RULE.match(line):
        return []
    heading = _HEADING.match(line)
    if heading:
        return _inline(heading.group(1), "heading")
    bullet = _BULLET.match(line)
    if bullet:
        return [(bullet.group(1) + "• ", "")] + _inline(bullet.group(2))
    return _inline(line)


def plain_text(answer: str) -> str:
    """The answer as shown in the window, without Markdown marks."""
    lines = []
    for line in answer.split("\n"):
        if _RULE.match(line):
            continue
        lines.append("".join(text for text, _ in markdown_line(line)))
    return "\n".join(lines).strip("\n")


# Same naming rule as directory mode in clair.py (``<file>.txt``, then
# ``<file>-N.txt``), so ``clair -d`` later skips files saved from the window.
# Kept separate because this module must not import clair (it runs with the
# system Python, which may not have clair's dependencies).
def has_result(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def next_result_path(source: str) -> str:
    path = source + ".txt"
    number = 0
    while has_result(path):
        number += 1
        path = f"{source}-{number}.txt"
    return path


def save_answer(source: str, answer: str) -> str:
    """Write the answer next to ``source`` and return the file name used."""
    path = next_result_path(source)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(answer)
    return path


# --------------------------------------------------------------------------
# Configuration and state
# --------------------------------------------------------------------------


def config_home() -> str:
    return os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")


def data_home() -> str:
    return os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")


def state_home() -> str:
    return os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")


def config_path() -> str:
    return os.path.join(config_home(), "clair", "view.toml")


def state_path() -> str:
    return os.path.join(state_home(), "clair", "view-state.json")


STRING_SETTINGS = ("backend", "host", "model", "prompt", "clair")
BOOL_SETTINGS = ("sound", "live_answer", "thinking")


@dataclass
class Config:
    backend: str = "ollama"
    host: str = ""
    model: str = ""
    prompt: str = ""
    clair: str = ""
    sound: bool = True
    live_answer: bool = False
    thinking: bool = True
    problems: List[str] = field(default_factory=list)

    @property
    def service(self) -> str:
        return BACKEND_NAMES.get(self.backend, self.backend)

    @property
    def needs_consent(self) -> bool:
        return self.backend not in LOCAL_BACKENDS


def load_config(path: Optional[str] = None) -> Config:
    """Read view.toml; unknown or broken entries are reported, not fatal."""
    path = path or config_path()
    config = Config()
    if not os.path.isfile(path):
        return config
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as e:
        config.problems.append(f"{path}: {e}")
        return config
    for key, value in data.items():
        if key in BOOL_SETTINGS:
            if isinstance(value, bool):
                setattr(config, key, value)
            else:
                config.problems.append(f"{path}: '{key}' must be true or false")
        elif key not in STRING_SETTINGS:
            config.problems.append(f"{path}: unknown setting '{key}'")
        elif not isinstance(value, str):
            config.problems.append(f"{path}: '{key}' must be a string")
        else:
            setattr(config, key, value.strip())
    if config.backend not in BACKEND_NAMES:
        config.problems.append(
            f"{path}: unknown backend '{config.backend}', using ollama"
        )
        config.backend = "ollama"
    return config


def load_state() -> dict:
    try:
        with open(state_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    path = state_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)


def consent_given(backend: str) -> bool:
    return backend in LOCAL_BACKENDS or backend in load_state().get("allowed", [])


def remember_consent(backend: str) -> None:
    state = load_state()
    allowed = set(state.get("allowed", []))
    allowed.add(backend)
    state["allowed"] = sorted(allowed)
    save_state(state)


# --------------------------------------------------------------------------
# Running clair
# --------------------------------------------------------------------------


def find_clair(config: Config) -> Optional[str]:
    """Locate the clair command: config, the one handed over, next to us, PATH."""
    candidates = [
        config.clair,
        os.environ.get(ENV_CLAIR_BIN, ""),
        os.path.join(os.path.dirname(sys.executable), "clair"),
        shutil.which("clair") or "",
        os.path.expanduser("~/.local/bin/clair"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def clair_command(
    clair: str,
    config: Config,
    path: str,
    prompt: str,
    thinking: Optional[bool] = None,
) -> List[str]:
    """The command line that asks clair about one file, streaming the answer.

    thinking overrides config.thinking (the window's switch).
    """
    command = [clair, "-p", prompt, "-f", path, "-b", config.backend, "--stream"]
    if config.host:
        command += ["--host", config.host]
    if config.model:
        command += ["-m", config.model]
    if not (config.thinking if thinking is None else thinking):
        command.append("--no-thinking")
    return command


def error_message(stderr: str) -> str:
    """Pick the most useful line from clair's stderr."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("[ERROR]"):
            return line[len("[ERROR]") :].strip()
    for line in reversed(lines):
        if "error" in line.lower() or "failed" in line.lower():
            return line
    return lines[-1] if lines else ""


# --------------------------------------------------------------------------
# Sounds
# --------------------------------------------------------------------------

# Event sound names from the freedesktop sound naming specification.
SOUND_EVENTS = {"done": "complete", "failed": "dialog-warning"}
SOUND_DIRS = (
    "/usr/share/sounds/Yaru/stereo",  # Ubuntu
    "/usr/share/sounds/freedesktop/stereo",
)


def sound_command(event: str, which=shutil.which) -> Optional[List[str]]:
    """Command that plays the event sound, or None if nothing can play it.

    canberra-gtk-play follows the sound theme and the "event sounds" switch
    of the desktop; pw-play (PipeWire) and paplay play the theme's file.
    """
    name = SOUND_EVENTS[event]
    tool = which("canberra-gtk-play")
    if tool:
        return [tool, "--id", name, "--description", "Clair"]
    for directory in SOUND_DIRS:
        for ext in (".oga", ".ogg", ".wav"):
            path = os.path.join(directory, name + ext)
            if not os.path.isfile(path):
                continue
            for player in ("pw-play", "paplay"):
                tool = which(player)
                if tool:
                    return [tool, path]
    return None


def play_sound(event: str) -> bool:
    """Play the sound in the background; False if there was none to play."""
    command = sound_command(event)
    if command is None:
        return False
    try:
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    return True


# --------------------------------------------------------------------------
# Installing into the desktop
# --------------------------------------------------------------------------

NAUTILUS_EXTENSION = '''\
"""Nautilus menu entry "Recognise with Clair". Written by clair-view --install."""

import os
import subprocess

from gi.repository import GObject, Nautilus

CLAIR_VIEW = {clair_view!r}
SUPPORTED_TYPES = {types!r}
LABELS = {labels!r}


def _language():
    for name in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        value = os.environ.get(name, "")
        if value:
            return "de" if value.split(":")[0].lower().startswith("de") else "en"
    return "en"


def _local_paths(files):
    """Paths of the selection, or None if anything in it is not supported."""
    paths = []
    for item in files:
        if item.get_uri_scheme() != "file" or item.is_directory():
            return None
        if item.get_mime_type() not in SUPPORTED_TYPES:
            return None
        location = item.get_location()
        path = location.get_path() if location is not None else None
        if not path:
            return None
        paths.append(path)
    return paths or None


class ClairViewMenuProvider(GObject.GObject, Nautilus.MenuProvider):
    def get_file_items(self, *args):
        # Nautilus 43+ passes (files); older versions passed (window, files).
        paths = _local_paths(args[-1])
        if not paths:
            return []
        label, tip = LABELS.get(_language(), LABELS["en"])
        item = Nautilus.MenuItem(name="ClairView::Recognise", label=label, tip=tip)
        item.connect("activate", self._open, paths)
        return [item]

    def _open(self, _item, paths):
        subprocess.Popen(
            [CLAIR_VIEW, "--", *paths],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
'''

CONFIG_TEMPLATE = """\
# Settings for clair-view (the "Recognise with Clair" window).
# Programs started from the file manager do not read ~/.bashrc, so put the
# server address here. API keys and the other variables clair reads go into
# ~/.config/clair/config.toml (clair --init-config writes it).

# ollama, llamacpp, openai, huggingface, xai, gemini or claude
backend = "ollama"

# Server address, passed to clair as --host (empty: clair's default)
host = "{host}"

# Model name (empty: clair's default for the backend)
model = ""

# Question asked first (empty: a question per file type, in the system language)
prompt = ""

# Path of the clair command (empty: found automatically)
clair = ""

# Play a sound when an answer is ready or a request failed
sound = true

# false: ask thinking models (Qwen3, ...) to answer without thinking first.
# Much faster for describing pictures; less careful on hard questions.
thinking = true

# Show the answer while it is written. Off by default: text streaming into
# the answer field makes the Orca screen reader speak in choppy bits.
live_answer = false
"""


def self_command() -> str:
    """Absolute path of the clair-view command to put into menu entries."""
    handed_over = os.environ.get(ENV_SELF_BIN)
    if handed_over:
        return handed_over
    found = shutil.which("clair-view")
    if found:
        return os.path.abspath(found)
    return os.path.abspath(sys.argv[0])


def extension_path() -> str:
    return os.path.join(
        data_home(), "nautilus-python", "extensions", "clair_view_nautilus.py"
    )


def desktop_path() -> str:
    return os.path.join(data_home(), "applications", APP_ID + ".desktop")


def render_extension(clair_view: str) -> str:
    labels = {
        lang: (TEXTS[lang]["menu_label"], TEXTS[lang]["menu_tip"]) for lang in TEXTS
    }
    return NAUTILUS_EXTENSION.format(
        clair_view=clair_view, types=list(SUPPORTED_TYPES), labels=labels
    )


def _desktop_quote(path: str) -> str:
    escaped = path.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`")
    escaped = escaped.replace("$", "\\$").replace("%", "%%")
    return f'"{escaped}"'


def render_desktop_file(clair_view: str) -> str:
    en, de = TEXTS["en"], TEXTS["de"]
    return "\n".join(
        [
            "[Desktop Entry]",
            "Type=Application",
            f"Name={en['app_name']}",
            f"GenericName={en['menu_label']}",
            f"GenericName[de]={de['menu_label']}",
            f"Comment={en['app_comment']}",
            f"Comment[de]={de['app_comment']}",
            f"Exec={_desktop_quote(clair_view)} %F",
            "Icon=system-search",
            "Terminal=false",
            "StartupNotify=true",
            "Categories=Utility;Accessibility;",
            "MimeType=" + ";".join(SUPPORTED_TYPES) + ";",
            "",
        ]
    )


# Nautilus gives scripts in ~/.local/share/nautilus/scripts a keyboard
# shortcut through ~/.config/nautilus/scripts-accels ("<accel> <name>" lines;
# Nautilus stops reading at the first line without a space). Menu entries of
# extensions cannot have one, so the script is the way to a shortcut.
SCRIPT_ACCEL = "<Control><Alt>c"
SCRIPT_MARKER = "# clair-view: added by 'clair-view --install'"


def scripts_dir() -> str:
    return os.path.join(data_home(), "nautilus", "scripts")


def script_path(language: Optional[str] = None) -> str:
    name = TEXTS[language or system_language()]["menu_label"]
    return os.path.join(scripts_dir(), name)


def accels_path() -> str:
    return os.path.join(config_home(), "nautilus", "scripts-accels")


def render_script(clair_view: str) -> str:
    return "\n".join(
        [
            "#!/bin/sh",
            SCRIPT_MARKER,
            "# Nautilus passes the selected local files one per line.",
            "IFS='",
            "'",
            "set -f",
            'if [ -n "$NAUTILUS_SCRIPT_SELECTED_FILE_PATHS" ]; then',
            "    set -- $NAUTILUS_SCRIPT_SELECTED_FILE_PATHS",
            "fi",
            f'exec {shlex.quote(clair_view)} -- "$@"',
            "",
        ]
    )


def _read_lines(path: str) -> List[str]:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().splitlines()
    except FileNotFoundError:
        return []


def add_accel(path: str, accel: str, name: str) -> str:
    """Add "<accel> <name>" to scripts-accels; returns what happened."""
    lines = [line for line in _read_lines(path) if line.strip()]
    for line in lines:
        if line.startswith(";"):
            continue
        key, _, script = line.partition(" ")
        if script == name:
            return f"Kept the shortcut {key} for '{name}' in {path}"
        if key.lower() == accel.lower():
            return (
                f"Note: {accel} is already used for '{script}' in {path};"
                f" add a line '<shortcut> {name}' there yourself"
            )
    lines.append(f"{accel} {name}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return f"Added the shortcut {accel} for '{name}' to {path}"


def remove_accels(path: str, names: Sequence[str]) -> bool:
    lines = _read_lines(path)
    kept = [line for line in lines if line.partition(" ")[2] not in names]
    if kept == lines:
        return False
    kept = [line for line in kept if line.strip()]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(line + "\n" for line in kept))
    return True


def nautilus_python_available() -> bool:
    patterns = (
        "/usr/lib/*/nautilus/extensions-4/libnautilus-python.so",
        "/usr/lib/nautilus/extensions-4/libnautilus-python.so",
        "/usr/lib64/nautilus/extensions-4/libnautilus-python.so",
    )
    return any(glob.glob(pattern) for pattern in patterns)


def install(out=None) -> int:
    out = out or sys.stdout
    clair_view = self_command()
    script = script_path()
    files = {
        extension_path(): render_extension(clair_view),
        desktop_path(): render_desktop_file(clair_view),
        script: render_script(clair_view),
    }
    for path, content in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"Wrote {path}", file=out)
    os.chmod(script, 0o755)
    print(add_accel(accels_path(), SCRIPT_ACCEL, os.path.basename(script)), file=out)

    cfg = config_path()
    if os.path.exists(cfg):
        print(f"Kept {cfg}", file=out)
    else:
        os.makedirs(os.path.dirname(cfg), exist_ok=True)
        host = os.environ.get("OLLAMA_HOST", "").replace('"', "")
        with open(cfg, "w", encoding="utf-8") as fh:
            fh.write(CONFIG_TEMPLATE.format(host=host))
        print(f"Wrote {cfg}", file=out)

    clair = find_clair(load_config())
    if clair:
        result = subprocess.run(
            [clair, "--init-config"],
            check=False,
            capture_output=True,
            text=True,
        )
        print((result.stdout or result.stderr).strip(), file=out)

    tool = shutil.which("update-desktop-database")
    if tool:
        subprocess.run(
            [tool, os.path.dirname(desktop_path())],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    if not nautilus_python_available():
        print(
            "Note: the Nautilus menu entry needs nautilus-python:"
            " sudo apt install python3-nautilus",
            file=out,
        )
    if not (gtk_available() or system_python_has_gtk()):
        print(
            "Note: the window needs GTK 4 and libadwaita for Python:"
            " sudo apt install python3-gi gir1.2-adw-1",
            file=out,
        )
    print("Restart Nautilus to load the menu entry: nautilus -q", file=out)
    return 0


def uninstall(out=None) -> int:
    out = out or sys.stdout
    for path in (extension_path(), desktop_path()):
        if os.path.exists(path):
            os.remove(path)
            print(f"Removed {path}", file=out)
    names = []
    for language in TEXTS:
        path = script_path(language)
        if os.path.exists(path) and SCRIPT_MARKER in "\n".join(_read_lines(path)):
            os.remove(path)
            names.append(os.path.basename(path))
            print(f"Removed {path}", file=out)
    if names and remove_accels(accels_path(), names):
        print(f"Removed the shortcut from {accels_path()}", file=out)
    print(f"Kept {config_path()}", file=out)
    return 0


# --------------------------------------------------------------------------
# Start-up
# --------------------------------------------------------------------------


def gtk_available() -> bool:
    """Whether PyGObject with GTK 4 and libadwaita can be loaded here."""
    try:
        import gi

        gi.require_version("Gtk", "4.0")
        gi.require_version("Adw", "1")
        from gi.repository import Adw, Gtk  # noqa: F401
    except (ImportError, ValueError):
        return False
    return True


def system_python_has_gtk() -> bool:
    """Whether the system Python, used after a restart, can load the window."""
    if not os.path.isfile(SYSTEM_PYTHON):
        return False
    check = (
        "import gi; gi.require_version('Gtk', '4.0'); gi.require_version('Adw', '1');"
        " from gi.repository import Adw, Gtk"
    )
    try:
        result = subprocess.run(
            [SYSTEM_PYTHON, "-I", "-c", check],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def restart_command(argv: Sequence[str]) -> Optional[List[str]]:
    """Command that runs this module with the system Python, or None.

    pipx installs clair-view into a virtual environment without PyGObject;
    the system Python has it from apt.
    """
    if os.environ.get(ENV_RESTARTED):
        return None
    if not os.path.isfile(SYSTEM_PYTHON):
        return None
    # A virtual environment made from the system Python resolves to the same
    # interpreter but still hides the system's site-packages (Ubuntu's pipx).
    in_venv = sys.prefix != sys.base_prefix
    same_python = os.path.realpath(sys.executable) == os.path.realpath(SYSTEM_PYTHON)
    if same_python and not in_venv:
        return None
    return [SYSTEM_PYTHON, "-I", os.path.abspath(__file__), *argv]


def restart_with_system_python(argv: Sequence[str]) -> None:
    command = restart_command(argv)
    if command is None:
        return
    env = dict(os.environ)
    env[ENV_RESTARTED] = "1"
    env[ENV_SELF_BIN] = self_command()
    clair = find_clair(Config())
    if clair:
        env[ENV_CLAIR_BIN] = clair
    os.execve(command[0], command, env)


def report_error(message: str) -> None:
    """Print an error; started from Nautilus, also show it as a notification.

    Without a terminal nobody sees stderr, and the click seems to do nothing.
    """
    print(f"[ERROR] {message}", file=sys.stderr)
    if sys.stderr is not None and sys.stderr.isatty():
        return
    notify = shutil.which("notify-send")
    if not notify:
        return
    try:
        subprocess.run(
            [notify, "--app-name=Clair", "--icon=dialog-error", "Clair", message],
            check=False,
            timeout=10,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="clair-view",
        description="Show what clair recognises in pictures, videos and documents.",
    )
    parser.add_argument("files", nargs="*", help="Files to recognise")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--install",
        action="store_true",
        help="Add the Nautilus menu entry and the 'Open With' entry",
    )
    group.add_argument(
        "--uninstall", action="store_true", help="Remove what --install added"
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.install:
        return install()
    if args.uninstall:
        return uninstall()

    if not gtk_available():
        restart_with_system_python(argv)
        report_error(
            "clair-view needs GTK 4 and libadwaita for Python:"
            " sudo apt install python3-gi gir1.2-adw-1"
        )
        return 1

    # Restarted with the system Python, this module's directory (pipx's
    # site-packages) is not on sys.path; the window module lives next to it.
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.append(here)
    files = [os.path.abspath(f) for f in args.files]
    try:
        import clair_view_gtk

        return clair_view_gtk.run(files)
    except Exception as exc:  # shown to users who started it from Nautilus
        import traceback

        traceback.print_exc()
        report_error(f"clair-view could not start: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
