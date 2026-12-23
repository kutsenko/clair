"""GTK 4 / libadwaita window of clair-view.

Runs clair as a subprocess per file and shows the streamed answer. Logic that
does not need GTK lives in ``clair_view``; see docs/clair-view.md.
"""

from __future__ import annotations

import codecs
import os
import signal
import subprocess
import sys
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional

import gi

gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

import clair_view as core  # noqa: E402

ZOOM_STEPS = (0.8, 0.9, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5)
ZOOM_DEFAULT = ZOOM_STEPS.index(1.0)

ACCELS = {
    "win.copy": ["<Control><Shift>c"],
    "win.save": ["<Control>s"],
    "win.save-all": ["<Control><Shift>s"],
    "win.next-file": ["<Control>Page_Down", "<Alt>Page_Down"],
    "win.previous-file": ["<Control>Page_Up", "<Alt>Page_Up"],
    "win.ask": ["<Control>r"],
    "win.focus-question": ["<Control>l"],
    "win.thinking": ["<Control>t"],
    "win.zoom-in": ["<Control>plus", "<Control>equal", "<Control>KP_Add"],
    "win.zoom-out": ["<Control>minus", "<Control>KP_Subtract"],
    "win.zoom-reset": ["<Control>0", "<Control>KP_0"],
    "win.close": ["Escape", "<Control>w"],
}


@dataclass
class Job:
    """One file and the latest question and answer about it."""

    path: str
    prompt: str
    answer: str = ""
    state: str = "waiting"  # waiting, working, done, failed, stopped
    error: str = ""
    saved_as: str = ""  # file the current answer was saved to
    shown: int = 0  # characters of the answer already shown

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


class ClairRunner:
    """Run one clair process and report its output on the GTK main loop."""

    def __init__(self) -> None:
        self._process: Optional[subprocess.Popen] = None
        self._generation = 0

    @property
    def busy(self) -> bool:
        return self._process is not None

    def start(
        self,
        command: List[str],
        on_chunk: Callable[[str], None],
        on_finished: Callable[[int, str], None],
    ) -> None:
        self.cancel()
        self._generation += 1
        generation = self._generation
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as e:
            GLib.idle_add(on_finished, 127, f"[ERROR] {e}")
            return
        self._process = process

        def deliver(callback, *values):
            # Drop output of a process that was cancelled or replaced.
            if generation == self._generation:
                callback(*values)
            return GLib.SOURCE_REMOVE

        def read_stderr(chunks: List[bytes]) -> None:
            chunks.append(process.stderr.read())

        def read_stdout() -> None:
            stderr_chunks: List[bytes] = []
            stderr_thread = threading.Thread(
                target=read_stderr, args=(stderr_chunks,), daemon=True
            )
            stderr_thread.start()
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            fd = process.stdout.fileno()
            while True:
                data = os.read(fd, 4096)
                if not data:
                    break
                text = decoder.decode(data)
                if text:
                    GLib.idle_add(deliver, on_chunk, text)
            tail = decoder.decode(b"", final=True)
            if tail:
                GLib.idle_add(deliver, on_chunk, tail)
            code = process.wait()
            stderr_thread.join()
            stderr = b"".join(stderr_chunks).decode("utf-8", errors="replace")
            GLib.idle_add(self._finished, generation, process)
            GLib.idle_add(deliver, on_finished, code, stderr)

        threading.Thread(target=read_stdout, daemon=True).start()

    def _finished(self, generation: int, process: subprocess.Popen) -> bool:
        if self._process is process:
            self._process = None
        return GLib.SOURCE_REMOVE

    def cancel(self) -> None:
        """Stop the running process; its remaining output is ignored."""
        self._generation += 1
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass


class ClairWindow(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application, paths: List[str]) -> None:
        super().__init__(application=app)
        self.language = core.system_language()
        self.t = core.texts(self.language)
        self.config = core.load_config()
        self.clair = core.find_clair(self.config)
        self.jobs = [
            Job(p, core.default_prompt(p, self.config, self.language)) for p in paths
        ]
        self.current = self.jobs[0]
        self.running: Optional[Job] = None
        self.runner = ClairRunner()
        self.zoom = ZOOM_DEFAULT
        self.allowed = not self.config.needs_consent or core.consent_given(
            self.config.backend
        )

        state = core.load_state().get("window", {})
        self.set_default_size(state.get("width", 720), state.get("height", 640))
        self.set_title(self.t["app_name"])

        self._build()
        self._add_actions()
        self.connect("close-request", self._on_close_request)

        for problem in self.config.problems:
            print(f"[WARN] {problem}", file=sys.stderr)
            self.toasts.add_toast(Adw.Toast(title=problem))

        self.show_job(self.current)
        GLib.idle_add(self._start)

    # ----------------------------------------------------------------- layout

    def _build(self) -> None:
        t = self.t
        self.title = Adw.WindowTitle()
        header = Adw.HeaderBar(title_widget=self.title)

        self.banner = Adw.Banner(button_label=t["try_again"])
        self.banner.connect("button-clicked", lambda *_: self.ask())

        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for side in ("top", "bottom", "start", "end"):
            getattr(page, f"set_margin_{side}")(12)

        self.preview_stack = Gtk.Stack()
        self.picture = Gtk.Picture(
            content_fit=Gtk.ContentFit.CONTAIN, can_shrink=True, height_request=200
        )
        self.icon = Gtk.Image(pixel_size=96, height_request=120)
        self.preview_stack.add_named(self.picture, "picture")
        self.preview_stack.add_named(self.icon, "icon")
        # Keep the preview small so the answer gets most of the window.
        page.append(
            Adw.Clamp(
                child=self.preview_stack,
                orientation=Gtk.Orientation.VERTICAL,
                maximum_size=220,
            )
        )

        question_label = Gtk.Label(label=t["question"], xalign=0)
        question_label.add_css_class("heading")
        page.append(question_label)

        question = Gtk.Box(spacing=6)
        self.entry = Gtk.Entry(hexpand=True)
        self.entry.update_property([Gtk.AccessibleProperty.LABEL], [t["question"]])
        self.entry.connect("activate", lambda *_: self.ask())
        question_label.set_mnemonic_widget(self.entry)
        question.append(self.entry)

        menu = Gio.Menu()
        for label, text in core.presets(self.language):
            item = Gio.MenuItem.new(label, None)
            item.set_action_and_target_value("win.preset", GLib.Variant("s", text))
            menu.append_item(item)
        presets = Gtk.MenuButton(
            icon_name="view-list-bullet-symbolic",
            menu_model=menu,
            tooltip_text=t["presets_tip"],
        )
        presets.update_property([Gtk.AccessibleProperty.LABEL], [t["presets_tip"]])
        question.append(presets)

        page.append(question)

        # The controls follow the order of use, on screen and for Tab (and
        # so for Orca): question, how to ask, ask; answer, what to do with it.
        asking = Gtk.Box(spacing=6)
        # Starts as thinking in view.toml; applies to the next question, so
        # a quick answer can be followed by a careful one.
        self.thinking_check = Gtk.CheckButton(
            label=t["thinking"],
            use_underline=True,
            tooltip_text=t["thinking_tip"],
            hexpand=True,
        )
        self.thinking_check.set_action_name("win.thinking")
        asking.append(self.thinking_check)
        ask = Gtk.Button(label=t["ask"], tooltip_text=t["ask_tip"])
        ask.set_action_name("win.ask")
        ask.add_css_class("suggested-action")
        asking.append(ask)
        page.append(asking)

        status = Gtk.Box(spacing=8)
        self.spinner = Gtk.Spinner()
        self.status = Gtk.Label(xalign=0, wrap=True, hexpand=True)
        status.append(self.spinner)
        status.append(self.status)
        page.append(status)

        answer_label = Gtk.Label(label=t["answer"], xalign=0)
        answer_label.add_css_class("heading")
        page.append(answer_label)

        self.buffer = Gtk.TextBuffer()
        self.size_tag = self.buffer.create_tag("size", scale=1.0)
        self.style_tags = {
            "bold": self.buffer.create_tag("bold", weight=700),
            "heading": self.buffer.create_tag("heading", weight=700, scale=1.15),
        }
        self.answer = Gtk.TextView(
            buffer=self.buffer,
            editable=False,
            cursor_visible=True,
            wrap_mode=Gtk.WrapMode.WORD_CHAR,
            top_margin=8,
            bottom_margin=8,
            left_margin=10,
            right_margin=10,
            pixels_inside_wrap=2,
        )
        self.answer.update_property([Gtk.AccessibleProperty.LABEL], [t["answer"]])
        answer_label.set_mnemonic_widget(self.answer)
        scroller = Gtk.ScrolledWindow(vexpand=True, child=self.answer)
        frame = Gtk.Frame(child=scroller)
        page.append(frame)

        actions = Gtk.Box(spacing=6, halign=Gtk.Align.END)
        self.copy_button = self._action_button(
            "edit-copy-symbolic", t["copy"], t["copy_tip"], "win.copy"
        )
        self.save_button = self._action_button(
            "document-save-symbolic", t["save"], t["save_tip"], "win.save"
        )
        actions.append(self.copy_button)
        actions.append(self.save_button)
        if len(self.jobs) > 1:
            actions.append(
                self._action_button(
                    "document-save-as-symbolic",
                    t["save_all"],
                    t["save_all_tip"],
                    "win.save-all",
                )
            )
        page.append(actions)

        body: Gtk.Widget = page
        if len(self.jobs) > 1:
            # BROWSE: one file is always shown. The shown file follows the
            # keyboard focus, so moving through the list with the arrow keys
            # (as Orca users do) switches files without a further key; Enter
            # goes on to the answer.
            self.list = Gtk.ListBox(selection_mode=Gtk.SelectionMode.BROWSE)
            self.list.add_css_class("navigation-sidebar")
            self.list.update_property([Gtk.AccessibleProperty.LABEL], [t["files"]])
            self.rows = {}
            for job in self.jobs:
                row = Adw.ActionRow(
                    title=job.name, subtitle=t["waiting"], activatable=True
                )
                row.set_title_lines(1)
                focus = Gtk.EventControllerFocus()
                focus.connect("enter", lambda _c, r=row: self.list.select_row(r))
                row.add_controller(focus)
                self.rows[id(job)] = row
                self.list.append(row)
            self.list.connect("row-selected", self._on_row_selected)
            self.list.connect("row-activated", self._on_row_activated)
            sidebar = Gtk.ScrolledWindow(child=self.list, width_request=220)
            # A plain box keeps the list first for Tab and Orca (the split
            # view put it after the answer buttons).
            split = Gtk.Box()
            split.append(sidebar)
            split.append(Gtk.Separator(orientation=Gtk.Orientation.VERTICAL))
            page.set_hexpand(True)
            split.append(page)
            body = split
        else:
            self.list = None
            self.rows = {}

        self.toasts = Adw.ToastOverlay(child=body)
        view = Adw.ToolbarView(content=self.toasts)
        view.add_top_bar(header)
        view.add_top_bar(self.banner)
        self.set_content(view)

    def _action_button(self, icon: str, label: str, tip: str, action: str):
        button = Gtk.Button(
            child=Adw.ButtonContent(icon_name=icon, label=label), tooltip_text=tip
        )
        button.set_action_name(action)
        return button

    def _add_actions(self) -> None:
        simple = {
            "copy": self.copy_answer,
            "save": self.save_answer,
            "save-all": self.save_all_answers,
            "next-file": lambda: self.step_file(1),
            "previous-file": lambda: self.step_file(-1),
            "ask": self.ask,
            "focus-question": self.entry.grab_focus,
            "zoom-in": lambda: self.set_zoom(self.zoom + 1),
            "zoom-out": lambda: self.set_zoom(self.zoom - 1),
            "zoom-reset": lambda: self.set_zoom(ZOOM_DEFAULT),
            "close": self.close,
        }
        for name, callback in simple.items():
            action = Gio.SimpleAction(name=name)
            action.connect("activate", lambda _a, _p, cb=callback: cb())
            self.add_action(action)
        thinking = Gio.SimpleAction.new_stateful(
            "thinking", None, GLib.Variant("b", self.config.thinking)
        )
        thinking.connect("activate", self._on_thinking)
        self.add_action(thinking)
        self.thinking_action = thinking
        preset = Gio.SimpleAction(name="preset", parameter_type=GLib.VariantType("s"))
        preset.connect("activate", self._on_preset)
        self.add_action(preset)

    # ------------------------------------------------------------------ state

    def subtitle(self) -> str:
        parts = [self.config.service, self.config.model]
        if self.config.host and self.config.backend in core.LOCAL_BACKENDS:
            parts.append(GLib.uri_parse(self.config.host, 0).get_host() or "")
        return " · ".join(p for p in parts if p)

    def show_job(self, job: Job) -> None:
        self.current = job
        self.title.set_title(job.name)
        # Window title as read by screen readers when switching windows.
        self.set_title(f"{job.name} – {self.t['app_name']}")
        self.title.set_subtitle(self.subtitle())
        texture = None
        if core.file_kind(job.path) == "image":
            try:
                texture = Gdk.Texture.new_from_filename(job.path)
            except GLib.Error:
                # e.g. an AVIF picture named .jpg without an AVIF loader;
                # clair converts it, the window just shows the type icon.
                texture = None
        if texture is not None:
            self.picture.set_paintable(texture)
            self.preview_stack.set_visible_child_name("picture")
        else:
            content_type, _ = Gio.content_type_guess(job.path, None)
            self.icon.set_from_gicon(Gio.content_type_get_icon(content_type))
            self.preview_stack.set_visible_child_name("icon")
        preview = self.preview_stack.get_visible_child()
        preview.update_property(
            [Gtk.AccessibleProperty.LABEL], [self.t["preview"].format(name=job.name)]
        )
        self.entry.set_text(job.prompt)
        if job.state != "working":
            self._show_whole(job, len(job.answer))
        elif self.config.live_answer:
            self._show_whole(job, job.answer.rfind("\n") + 1)
        else:
            self._show_whole(job, 0)
        self._update_status()
        if self.list is not None:
            row = self.rows[id(job)]
            if self.list.get_selected_row() is not row:
                self.list.select_row(row)

    def _update_status(self) -> None:
        job, t = self.current, self.t
        working = job.state == "working"
        self.spinner.set_spinning(working)
        self.spinner.set_visible(working)
        self.status.set_text(
            {
                "waiting": t["waiting"],
                "working": t["working"].format(name=job.name),
                "done": t["done"],
                "failed": t["failed"],
                "stopped": t["stopped"],
            }[job.state]
        )
        if job.state in ("failed", "stopped") and job.error:
            self.banner.set_title(job.error)
            self.banner.set_revealed(True)
        else:
            self.banner.set_revealed(False)
        has_answer = bool(job.answer.strip()) and job.state == "done"
        self.lookup_action("copy").set_enabled(has_answer)
        self.lookup_action("save").set_enabled(has_answer)

    def _set_state(self, job: Job, state: str, error: str = "") -> None:
        job.state, job.error = state, error
        if id(job) in self.rows:
            row = self.rows[id(job)]
            row.set_subtitle(self.state_text(job))
        if job is self.current:
            self._update_status()

    def _show_lines(self, job: Job, final: bool = False) -> None:
        """Show the lines of the answer that are complete and not shown yet.

        Waiting for the end of a line lets Markdown become formatting; with
        ``final`` the rest is shown as well.
        """
        end = len(job.answer) if final else job.answer.rfind("\n") + 1
        if end <= job.shown:
            return
        lines = job.answer[job.shown : end].split("\n")
        job.shown = end
        for index, line in enumerate(lines):
            if index:
                self._insert("\n")
            for text, style in core.markdown_line(line):
                self._insert(text, style)

    def _show_whole(self, job: Job, end: int) -> None:
        """Show the first ``end`` characters of the answer in one step.

        The text goes into a new buffer that replaces the old one, so a
        screen reader gets one change instead of one per piece of text and
        per caret move, which Orca reads as many choppy utterances.
        """
        buffer = Gtk.TextBuffer(tag_table=self.buffer.get_tag_table())
        for index, line in enumerate(job.answer[:end].split("\n") if end else []):
            if index:
                self._insert("\n", buffer=buffer)
            for text, style in core.markdown_line(line):
                self._insert(text, style, buffer=buffer)
        buffer.place_cursor(buffer.get_start_iter())
        job.shown = end
        self.buffer = buffer
        self.answer.set_buffer(buffer)

    def _insert(self, text: str, style: str = "", buffer=None) -> None:
        buffer = buffer or self.buffer
        tags = [self.size_tag]
        if style:
            tags.append(self.style_tags[style])
        buffer.insert_with_tags(buffer.get_end_iter(), text, *tags)

    def announce(self, message: str, important: bool = False) -> None:
        priority = (
            Gtk.AccessibleAnnouncementPriority.HIGH
            if important
            else Gtk.AccessibleAnnouncementPriority.MEDIUM
        )
        Gtk.Accessible.announce(self.answer, message, priority)

    # ---------------------------------------------------------------- running

    def _start(self) -> bool:
        self.answer.grab_focus()
        if self.clair is None:
            for job in self.jobs:
                self._set_state(job, "failed", self.t["clair_missing"])
            self.announce(self.t["clair_missing"], important=True)
        elif self.allowed:
            self._run_next()
        else:
            self._ask_consent()
        return GLib.SOURCE_REMOVE

    def _ask_consent(self) -> None:
        t, service = self.t, self.config.service
        dialog = Adw.AlertDialog(
            heading=t["consent_title"].format(service=service),
            body=t["consent_body"].format(service=service),
        )
        dialog.add_response("cancel", t["consent_cancel"])
        dialog.add_response("once", t["consent_once"])
        dialog.add_response("always", t["consent_always"])
        dialog.set_response_appearance("once", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        dialog.connect("response", self._on_consent)
        dialog.present(self)

    def _on_consent(self, _dialog, response: str) -> None:
        if response == "cancel":
            refused = self.t["consent_refused"].format(service=self.config.service)
            for job in self.jobs:
                if job.state == "waiting":
                    self._set_state(job, "stopped", refused)
            self.announce(refused)
            return
        if response == "always":
            core.remember_consent(self.config.backend)
        self.allowed = True
        self._run_next()

    def _run_next(self) -> None:
        if self.runner.busy or not self.allowed or self.clair is None:
            return
        job = next((j for j in self.jobs if j.state == "waiting"), None)
        if job is None:
            return
        self._run(job)

    def _run(self, job: Job) -> None:
        self.running = job
        job.answer = job.saved_as = ""
        # Nothing of the new answer is shown yet; without this the first
        # len(old answer) characters of the new one would be skipped.
        job.shown = 0
        self._set_state(job, "working")
        if job is self.current:
            self._show_whole(job, 0)
            self.announce(self.t["working"].format(name=job.name))
        command = core.clair_command(
            self.clair, self.config, job.path, job.prompt, thinking=self.thinking
        )
        self.runner.start(
            command,
            lambda text: self._on_chunk(job, text),
            lambda code, stderr: self._on_finished(job, code, stderr),
        )

    def _on_chunk(self, job: Job, text: str) -> None:
        job.answer += text
        # By default the answer appears when it is complete: text streaming
        # into the focused view makes Orca speak in choppy bits.
        if job is self.current and self.config.live_answer:
            cursor = self.buffer.get_iter_at_mark(self.buffer.get_insert())
            offset = cursor.get_offset()
            self._show_lines(job)
            # Keep the caret where the reader left it.
            cursor = self.buffer.get_iter_at_mark(self.buffer.get_insert())
            if cursor.get_offset() != offset:
                self.buffer.place_cursor(self.buffer.get_iter_at_offset(offset))

    def _on_finished(self, job: Job, code: int, stderr: str) -> None:
        self.running = None
        if job is self.current:
            if self.config.live_answer:
                self._show_lines(job, final=True)
            else:
                self._show_whole(job, len(job.answer))
        if code == 0 and job.answer.strip():
            self._set_state(job, "done")
            self._sound("done")
            if job is self.current:
                self.announce(self.t["answer_ready"].format(name=job.name))
        else:
            error = core.error_message(stderr) or self.t["empty_answer"]
            self._set_state(job, "failed", self.t["error_prefix"].format(error=error))
            self._sound("failed")
            if job is self.current:
                self.announce(job.error, important=True)
        self._run_next()

    def _sound(self, event: str) -> None:
        if not self.config.sound:
            return
        if not core.play_sound(event):
            self.get_display().beep()

    def ask(self) -> None:
        """Ask again about the shown file with the question in the entry."""
        if self.clair is None:
            return
        job = self.current
        job.prompt = self.entry.get_text().strip() or core.default_prompt(
            job.path, self.config, self.language
        )
        running = self.running
        if running is not None:
            self.runner.cancel()
            self.running = None
            if running is not job:
                # Interrupted to answer this question first; redo it later.
                self._set_state(running, "waiting")
        if not self.allowed:
            self._set_state(job, "waiting")
            self._ask_consent()
            return
        self._run(job)

    # ---------------------------------------------------------------- actions

    def copy_answer(self) -> None:
        text = core.plain_text(self.current.answer)
        if not text:
            return
        self.get_clipboard().set(text)
        self._notify(self.t["copied"])

    def save_answer(self) -> None:
        job = self.current
        if not job.answer.strip() or job.state != "done":
            self._notify(self.t["nothing_to_save"])
            return
        if job.saved_as:
            self._notify(self.t["saved"].format(name=os.path.basename(job.saved_as)))
            return
        try:
            path = core.save_answer(job.path, core.plain_text(job.answer) + "\n")
        except OSError as e:
            self._notify(self.t["save_failed"].format(error=e), important=True)
            return
        job.saved_as = path
        self._notify(self.t["saved"].format(name=os.path.basename(path)))

    def save_all_answers(self) -> None:
        saved = missing = 0
        for job in self.jobs:
            if not job.answer.strip() or job.state != "done":
                missing += 1
                continue
            if not job.saved_as:
                try:
                    job.saved_as = core.save_answer(
                        job.path, core.plain_text(job.answer) + "\n"
                    )
                except OSError as e:
                    self._notify(self.t["save_failed"].format(error=e), important=True)
                    return
            saved += 1
        if not saved:
            self._notify(self.t["nothing_to_save"])
        elif missing:
            self._notify(self.t["saved_some"].format(count=saved, missing=missing))
        else:
            self._notify(self.t["saved_all"].format(count=saved))

    def state_text(self, job: Job) -> str:
        return self.t["busy"] if job.state == "working" else self.t[job.state]

    def step_file(self, step: int) -> None:
        """Show the next or previous file and say which one it is."""
        if len(self.jobs) < 2:
            return
        index = (self.jobs.index(self.current) + step) % len(self.jobs)
        job = self.jobs[index]
        self.show_job(job)
        self.announce(
            self.t["file_position"].format(
                index=index + 1,
                total=len(self.jobs),
                name=job.name,
                state=self.state_text(job),
            )
        )

    def set_zoom(self, step: int) -> None:
        self.zoom = max(0, min(len(ZOOM_STEPS) - 1, step))
        self.size_tag.set_property("scale", ZOOM_STEPS[self.zoom])

    def _notify(self, message: str, important: bool = False) -> None:
        self.toasts.add_toast(Adw.Toast(title=message))
        self.announce(message, important)

    @property
    def thinking(self) -> bool:
        return self.thinking_action.get_state().get_boolean()

    def _on_thinking(self, action, _value) -> None:
        action.set_state(GLib.Variant("b", not self.thinking))

    def _on_preset(self, _action, value: GLib.Variant) -> None:
        self.entry.set_text(value.get_string())
        self.ask()

    def _on_row_selected(self, _list, row) -> None:
        if row is None:
            return
        job = self.jobs[row.get_index()]
        if job is not self.current:
            self.show_job(job)

    def _on_row_activated(self, _list, row) -> None:
        self._on_row_selected(_list, row)
        self.answer.grab_focus()

    def _on_close_request(self, *_args) -> bool:
        self.runner.cancel()
        state = core.load_state()
        width, height = self.get_default_size()
        state["window"] = {"width": width, "height": height}
        try:
            core.save_state(state)
        except OSError:
            pass
        return False


class ClairViewApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(
            application_id=core.APP_ID, flags=Gio.ApplicationFlags.HANDLES_OPEN
        )
        self.connect("startup", self._on_startup)

    def _on_startup(self, *_args) -> None:
        for action, accels in ACCELS.items():
            self.set_accels_for_action(action, accels)

    def do_open(self, files, n_files, hint) -> None:
        paths = [f.get_path() for f in files if f.get_path()]
        if not paths:
            return
        try:
            ClairWindow(self, paths).present()
        except Exception as exc:  # otherwise lost when started from Nautilus
            traceback.print_exc()
            core.report_error(f"clair-view could not open a window: {exc}")

    def do_activate(self) -> None:
        t = core.texts()
        dialog = Gtk.FileDialog(title=t["choose_files"], modal=True)
        filters = Gio.ListStore.new(Gtk.FileFilter)
        supported = Gtk.FileFilter(name=t["app_comment"])
        for mime in core.SUPPORTED_TYPES:
            supported.add_mime_type(mime)
        filters.append(supported)
        dialog.set_filters(filters)
        self.hold()
        dialog.open_multiple(None, None, self._on_chosen)

    def _on_chosen(self, dialog, result) -> None:
        self.release()
        try:
            files = dialog.open_multiple_finish(result)
        except GLib.Error:
            print(core.texts()["no_files"], file=sys.stderr)
            return
        self.do_open([files.get_item(i) for i in range(files.get_n_items())], 0, "")


def run(paths: List[str]) -> int:
    app = ClairViewApp()
    argv = [sys.argv[0], *paths]
    return app.run(argv)
