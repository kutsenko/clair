# clair-view: recognise files from the file manager

Concept for a desktop front end to `clair` on Ubuntu 26.04 (GNOME, Nautilus).
Version 1 is implemented in `clair_view.py` and `clair_view_gtk.py`.

## Goal

Right-click a picture, video, PDF or DOCX file in Nautilus and choose
**Recognise with Clair**. A window opens that shows the file, the question and
the answer as it is written. The answer can be copied, saved or asked again
with a few keys, and the whole window works with the keyboard and the Orca
screen reader.

## Decisions

| Topic | Decision |
|---|---|
| Question | A default question per file type starts at once; it can be changed in the window and asked again |
| Saving | Only on request (button or Ctrl+S), never automatically |
| File types | Images (JPEG, PNG, WebP, GIF), videos (MP4, MOV, WebM), PDF and DOCX |
| Accessibility | Part of version 1: keyboard use, Orca announcements, tested with the accessibility tree |
| Backends | All clair backends; before the first file goes to a cloud service the window asks once |
| Language | Interface and default questions follow the system language (German and English in version 1) |
| Several files | One window with a list; files are recognised one after the other |

## Architecture

```
Nautilus (right-click)
  └─ "Recognise with Clair"        nautilus-python extension, written by --install
       └─ clair-view FILE...       GTK 4 + libadwaita window (system Python)
            └─ clair -p ... -f FILE --stream      existing CLI, as a subprocess
```

* `clair_view.py` holds everything that does not need GTK: configuration,
  default questions, the clair command line, result file names, the
  Nautilus extension and `.desktop` file, `--install` and `--uninstall`.
  It is testable with plain `pytest`.
* `clair_view_gtk.py` holds the window. It is imported only when a window is
  needed.
* clair is installed with pipx, whose virtual environment has no PyGObject
  (installing it with pip needs compilers and GTK headers). The `clair-view`
  command therefore restarts itself with the system Python (`/usr/bin/python3`),
  which gets PyGObject from apt, and passes the path of the `clair` command on.
* The window runs `clair` as a subprocess with `--stream`. By default it shows
  the answer once it is complete, in one step: text streaming into the focused
  answer field produced one accessibility event per piece of text and per
  caret move, and Orca read them as many choppy utterances. `live_answer =
  true` shows the answer while it is written. Closing the window or asking
  again stops a running request.
* A second `clair-view` call opens a new window in the running application
  (one `Gtk.Application`, one window per call).

### Entry points into Nautilus

1. **nautilus-python extension** (`python3-nautilus`): a top-level menu entry,
   shown only when every selected item is a supported local file.
2. **`.desktop` file** with the supported MIME types: the window also appears
   under *Open With* in Nautilus and other file managers. It is not made the
   default application for any type.
3. **Nautilus script** `~/.local/share/nautilus/scripts/<menu label>` with the
   keyboard shortcut **Ctrl+Alt+C** in `~/.config/nautilus/scripts-accels`.
   Menu entries of extensions cannot have a shortcut; scripts can. The script
   also appears under *Scripts* in the context menu. `--install` does not
   take over a shortcut another script already uses.

## Window

![clair-view with three files](clair-view.png)


| Area | Content |
|---|---|
| Header bar | File name; backend and model as subtitle (e.g. "Ollama · gemma4:e4b") |
| Sidebar | Only with several files: list with name and state (waiting, working, done, failed) |
| Preview | Picture for images; a type icon for other files. Accessible label "Preview: NAME" |
| Question | Entry with the current question, a menu with ready-made questions; below it *Think first* and the *Ask* button |
| Answer | Read-only text with a keyboard caret, wrapping, selectable; below it *Copy*, *Save* and, with several files, *Save all* |
| Status | Spinner and text while clair works; banner with the error message and *Try again* |

The controls are laid out in the order they are used, and Tab follows the
same order: files, question, ready-made questions, *Think first*, *Ask*,
answer, *Copy*, *Save*, *Save all*.

Models often answer in Markdown. Shown raw, a screen reader would read every
`*` and `#`, so each finished line is turned into plain text: headings and
`**bold**` become bold text, list marks become "•". Copying and saving use the
same plain text.

Saving uses the naming rule of directory mode: `photo.jpg.txt`, then
`photo.jpg-1.txt` and so on, so a later `clair -d` skips the file.

### Keyboard

| Keys | Action |
|---|---|
| Ctrl+Shift+C | Copy the whole answer (Ctrl+C keeps copying a selection) |
| Ctrl+S | Save the answer |
| Ctrl+Shift+S | Save the answers for all files (several files) |
| Ctrl+Page Down / Ctrl+Page Up (also Alt+) | Next / previous file, announced as "File 2 of 5: name, state" |
| Ctrl+R | Ask again with the current question |
| Ctrl+L | Go to the question |
| Ctrl+T / Alt+T | Switch "Think first" on or off for the next question |
| Ctrl++ / Ctrl+- / Ctrl+0 | Larger, smaller, normal answer text |
| Escape / Ctrl+W | Close the window |
| Ctrl+Alt+C (in Nautilus) | Recognise the selected files |

In the file list the shown file follows the keyboard focus: the arrow keys
switch files directly, as Orca reads each row (name and state). Enter moves on
to the answer. "Save all" skips files that are not finished yet and does not
write an answer twice.

### Accessibility

* libadwaita follows the system settings for high contrast, text size, dark
  style and reduced motion.
* Every control has an accessible name; the preview, question and answer are
  labelled.
* Focus starts in the answer so Orca can read it with caret navigation.
  The answer appears in one step when it is complete (see Architecture);
  when clair finishes, a sound plays (`complete`, or `dialog-warning` on an
  error) and the window announces "Answer ready" (GTK
  `Gtk.Accessible.announce`, GTK 4.14+). Errors and saving are announced as
  well.
* Sounds come from the desktop's sound theme through `canberra-gtk-play`
  (which honours the "event sounds" switch), else the theme's file with
  `pw-play` or `paplay`, else the display bell. `sound = false` turns them off.
* Text size of the answer can be changed with the keyboard.

## Configuration

`~/.config/clair/view.toml` (created by `--install` if missing):

```toml
backend = "ollama"                          # or llamacpp, openai, ...
host = "http://ollama.example.org:11434"   # passed as --host
model = "gemma4:e4b"                        # empty: clair's default
prompt = ""                                 # empty: default question per file type
clair = ""                                  # empty: the clair next to clair-view, else PATH
sound = true                                # sound when an answer is ready or failed
live_answer = false                         # true: show the answer while it is written
thinking = true                             # false: passes --no-thinking, much faster;
                                            # "Think first" in the window changes it per question
```

Programs started from Nautilus do not read `~/.bashrc`, so `OLLAMA_HOST` and
API keys set there are missing. The host belongs in `view.toml`; API keys and
every other variable clair reads belong in `~/.config/clair/config.toml`,
which clair itself reads (`--install` runs `clair --init-config` to write it).
`llamacpp` counts as local, like `ollama`: no consent is asked.

Which cloud backends were allowed is kept in
`~/.local/state/clair/view-state.json`.

## Installation

```bash
sudo apt install python3-gi gir1.2-adw-1 python3-nautilus
pipx uninstall clair  # if an older version is installed
pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"
clair-view --install
nautilus -q
```

`clair-view --uninstall` removes the extension, the `.desktop` file, the script
and its shortcut, and keeps the configuration.

## Error cases

| Case | Shown |
|---|---|
| Server not reachable, model missing, key missing | clair's `[ERROR]` line in the banner, *Try again* |
| clair not found | Banner with the pipx command |
| Window closed during a request | The subprocess is stopped |
| Unsupported file in the selection | No menu entry in Nautilus; `clair-view` still tries |
| PyGObject missing, window cannot open | Desktop notification (`notify-send`) when there is no terminal, else stderr |

## Tests

* Unit tests (no GTK): defaults per type and language, config loading, the
  clair command line, result names, consent rules, the Nautilus extension with
  a stand-in `Nautilus` module, `--install`/`--uninstall` into a temporary home.
* Manual / headless: the window under Xvfb with a stand-in `clair`, reading the
  accessibility tree with `pyatspi`, and a real run against Ollama.

## Later (version 2)

* Read the answer aloud with speech-dispatcher (`spd-say`).
* Video options in the window (`--describe-and-combine`, `--video-mode native`).
* API keys in the GNOME keyring (Secret Service) instead of config.toml.
* More interface languages via gettext.

## Open risks

* `python3-nautilus` must be packaged for Ubuntu 26.04 and match its Nautilus
  (extension API 4.0, Nautilus 43 or later). Without it only *Open With* is
  available.
* Version 1 was tested on Debian 13 (GTK 4.18, libadwaita 1.7) under Xvfb with
  Orca's accessibility bus, and the extension against the Nautilus 48 typelib,
  but not in a running Nautilus; Ubuntu 26.04 ships newer versions.
