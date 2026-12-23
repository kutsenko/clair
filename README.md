# CLAIR (AI CLI Tools)

German version: [README.de.md](README.de.md)

CLAIR is a command-line gateway for sending prompts plus attachments (text,
images, MP4 videos, PDFs, DOCX documents, URLs) to several AI backends:
Ollama (local or remote), OpenAI, Hugging Face, xAI (Grok), Google Gemini and
Anthropic Claude.

## Installation

You need Python 3.11 or later. After installation, the command `clair` is
available in every directory, without activating a virtual environment.

### Recommended: pipx

[pipx](https://pipx.pypa.io/) installs clair into its own environment and puts
the command on your `PATH`.

**Linux / macOS** (install pipx with your package manager, e.g.
`sudo apt install pipx` or `brew install pipx`)

```bash
pipx ensurepath
pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"
```

**Windows (PowerShell)**

```powershell
py -m pip install --user pipx
py -m pipx ensurepath
py -m pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"
```

Open a new terminal afterwards so that the changed `PATH` takes effect, then
check the installation with `clair --help`.

From a local checkout, use `pipx install ".[all]"`. To update, run the same
install command again with `--force`. To remove clair, run `pipx uninstall clair`.

### Alternative: virtual environment

In a checkout of this repository. `clair` is then only available while the
environment is active.

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[all]"
```

```powershell
# Windows PowerShell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[all]"
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Optional dependencies

`[all]` in the commands above includes the extras for richer file handling.
Leave it out for a minimal installation. The extras are:

- `pypdf` – used with `--extract-text` to pull PDF text into the prompt.
- `python-docx` – used with `--extract-text` to include DOCX paragraph text.
- `pypdfium2` + `Pillow` – render PDFs into PNG previews for vision-capable
  backends when `--extract-text` is **not** given.
- `Pillow` (alone) – renders DOCX snapshots as images when skipping text extraction.
  It also converts images the models cannot read (AVIF, TIFF, BMP, often saved
  from the web under a `.jpg` name) to JPEG; `pillow-heif` adds HEIC photos
  from phones. The real format is taken from the file content, not the name.
- `opencv-python` – extracts PNG frames from MP4 videos.

Missing extras do not break the CLI. The affected feature logs a warning and
the file is attached in a simpler form.

## Backends and API keys

Select the backend with `-b/--backend`. The default is `ollama`.

| Backend | API key variable | Default host | Default model |
|---------|------------------|--------------|---------------|
| `ollama` | – | `OLLAMA_HOST` or `http://localhost:11434` | `gemma4:e4b` |
| `llamacpp` | `LLAMACPP_API_KEY` (only if the server has a key) | `LLAMACPP_HOST` or `http://localhost:8080` | the model the server serves |
| `openai` | `OPENAI_API_KEY` | `https://api.openai.com` | `gpt-6.2-sol` |
| `huggingface` | `HUGGINGFACE_API_KEY` | `https://router.huggingface.co` | none – pass `-m` |
| `xai` | `XAI_API_KEY` | `https://api.x.ai` | `grok-4.7` |
| `gemini` | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com` | `gemini-4-carbon` |
| `claude` | `ANTHROPIC_API_KEY` | `https://api.anthropic.com` | `claude-opus-5-5` |

Override the model with `-m/--model` and the host with `--host`. For Ollama,
make sure the model exists on the server (`ollama pull gemma4:e4b`), or pick an
available one from `--list-models ollama`.

The Claude backend uses the official `anthropic` Python SDK (native Messages
API). For models that support them, it also turns on server-side refusal
fallbacks: if the model declines a request, the API answers it with a fallback
model.

### llama.cpp

`-b llamacpp` talks to `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp)
through its OpenAI-compatible API. The address may end in `/v1`, as
`llama-server` prints it. The model is the one the server serves; `-m` is not
needed. Pictures need a server started with the model's projector
(`--mmproj`).

Thinking models such as Qwen3 think before they answer, often for thousands
of tokens and minutes, and clair shows only the answer. `--no-thinking` asks
them to answer straight away (also for Ollama): seconds instead of minutes for
describing a picture, but less careful on hard questions. If the server's
token limit ends the thinking before the answer, clair says so.

```bash
clair --list-models llamacpp
clair -b llamacpp -p "Describe the picture" -f photo.jpg --no-thinking
```

### Environment variables and the configuration file

clair reads these variables. Each can also be set in
`~/.config/clair/config.toml`; a variable set in the environment wins.
`clair --init-config` writes the file with every variable (readable only by
you, as it can hold keys).

| Variable | For |
|----------|-----|
| `OLLAMA_HOST` | Ollama server |
| `LLAMACPP_HOST`, `LLAMACPP_API_KEY` | llama.cpp server |
| `OPENAI_API_KEY` | OpenAI |
| `HUGGINGFACE_API_KEY` | Hugging Face |
| `XAI_API_KEY` | xAI |
| `GEMINI_API_KEY` | Gemini |
| `ANTHROPIC_API_KEY` | Claude |

```toml
# ~/.config/clair/config.toml
OLLAMA_HOST = "http://my-ollama-server:11434"
LLAMACPP_HOST = "http://my-llama-server:8080/v1"
OPENAI_API_KEY = "sk-..."
```

Or in the shell:

```bash
# Linux / macOS
export OPENAI_API_KEY="sk-..."
export OLLAMA_HOST="http://my-ollama-server:11434"
```

```powershell
# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
$env:OLLAMA_HOST = "http://my-ollama-server:11434"
```

## Usage

```bash
clair -p "Hello" [-f path/to/file | -d path/to/dir | --url https://example.com] [-o [output.txt]] [-b backend] [-m model]
```

Examples:

```bash
# Simple prompt to the default backend (Ollama)
clair -p "Hello"

# Analyze a file with OpenAI
clair -p "Analyze this" -f path/to/file -b openai

# Describe an image with Claude and stream the answer
clair -p "What is in this picture?" -f photo.png -b claude --stream

# Summarize a web page with Gemini
clair -p "Summarize" --url https://example.com -b gemini

# Review every file in a directory, writing answers to output_dir
clair -p "Review this file" -d path/to/directory -o output_dir

# List the models available on a backend
clair --list-models ollama
clair --list-models claude
```

### Options

| Option | Description |
|--------|-------------|
| `-p, --prompt` | Prompt / user instruction |
| `-f, --file` | Attach a file (repeatable) |
| `--url` | Download a URL and attach its content (repeatable; cannot be combined with `-f`) |
| `-t, --type {image,video,doc}` | Override the content type detected for `--url` |
| `-d, --directory` | Process every file in a directory **recursively**, one request per file; files that already have an answer are skipped |
| `--reprocess` | With `-d`: process files again that already have an answer, into a new numbered file (see below) |
| `-o, --output [FILE]` | Save the response to a file (see below) |
| `-b, --backend` | `ollama`, `llamacpp`, `openai`, `huggingface`, `xai`, `gemini` or `claude` |
| `-m, --model` | Model name (defaults: see table above) |
| `--host` | API host (default depends on the backend) |
| `--list-models BACKEND` | Print the available models and exit (with `--host`, of that server) |
| `--no-thinking` | Ask a thinking model to answer without thinking first (Ollama, llama.cpp) |
| `--init-config` | Write `~/.config/clair/config.toml` with every variable clair reads, then exit |
| `--stream` | Stream the response as it is generated |
| `--extract-text` | Extract PDF/DOCX text locally instead of sending page previews |
| `--max-chars N` | Maximum characters per text file before truncation (default 200000) |
| `--video-max-frames N` | Maximum frames extracted per video (default 8) |
| `--video-width N` | Resize video frames to this width, `0` = off (default 640) |
| `--video-mode {frames,native}` | `frames` (default, except `llamacpp`) extracts still images; `native` (default for `llamacpp`) sends the whole video file (see below) |
| `--describe-and-combine` | Describe each image or video frame in its own request, then combine the notes into one account of the action (see below). Old name: `--frame-by-frame` |
| `-v, --verbose` | More logging (`-v` = INFO, `-vv` = DEBUG) |
| `--debug` | Same as `-vv` |

### Output files

With `-o` and no file name, the response goes to `<first file>.txt`, or to
`response.txt` if nothing is attached. In directory mode (`-d`), each response
is written to `<filename>.txt`. If `-o` points to a directory, the responses
are saved there and the relative paths are kept.

Running `-d` again only processes files without an answer: if `photo.jpg.txt`
exists and is not empty, `photo.jpg` is skipped. Saved answers are never treated
as input. With `--reprocess` every file is processed again; existing answers are
kept and the new ones are saved as `photo.jpg-1.txt`, `photo.jpg-2.txt` and so on.

```bash
clair -p "Describe the picture" -d photos              # new files only
clair -p "Describe the picture" -d photos --reprocess  # all files again
```

Answers are recognised by name: a file called `<other file>.txt` or
`<other file>-N.txt` next to `<other file>` counts as its answer.

### Documents and videos

By default the CLI renders PDF and DOCX files into PNG preview images and sends
those to vision-capable backends. If the preview tools are missing, the document
is attached as binary data with a note on how to enable previews. Use
`--extract-text` to embed the document text instead, using `pypdf` for PDFs and
`python-docx` for DOCX files.

Videos (`.mp4`, `.mov`, `.webm`) are sent as extracted frames by default:
`--video-max-frames` evenly spaced still images, in chronological order. The
prompt tells the model the video's length and the time stamp of each frame,
so it can describe the scene as one continuous sequence.

**`--describe-and-combine`** is for models that accept only one image per
request. It works in two steps:

1. Each image or frame is sent on its own, labelled with its position
   (e.g. *"frame 2 of 4 of video 'clip.mp4' at 1.3 s"*). The first one is
   described briefly; every later one only by **what changed** since the
   previous image, so the notes follow the action instead of describing the
   same scene again.
2. A final, text-only request turns these notes into one answer to your
   prompt. It puts the action first: the setting in at most one sentence, then
   what moves or changes and in which order, without repetitions or a closing
   summary.

Only the combined answer is printed (and written with `-o`). Add `-v` to see
the description of each frame on stderr. With N frames this makes N + 1
requests, so it is slower than the default mode; prefer the default whenever
the model accepts several images at once.

With `--video-mode native`, the whole video file is sent instead, so the model
sees motion and timing and not only a few still images:

| Backend | Native video |
|---------|--------------|
| `gemini` | ✅ as `inline_data` (keep requests under ~20 MB; larger videos trigger a warning) |
| `openai`, `huggingface`, `xai` | sent as an OpenAI-compatible `video_url` part. This works with servers that support it, such as [vLLM](https://docs.vllm.ai/) with Qwen-VL models. The hosted OpenAI, xAI and Hugging Face APIs currently document image input only. |
| `llamacpp` | ✅ as a `video_url` part, **the default** for this backend (llama-server with a vision model; checked with v1.2.0). `--video-mode frames` sends still images instead |
| `ollama`, `claude` | ❌ these APIs accept images only, so clair warns and extracts frames instead |

Example with a Qwen multimodal model served by vLLM:

```bash
export OPENAI_API_KEY=dummy   # vLLM accepts any key
clair -p "What happens in this video?" -f clip.mp4 \
  -b openai --host http://my-vllm-server:8000 -m Qwen/Qwen3-VL-8B-Instruct \
  --video-mode native
```

`--video-mode native` cannot be combined with `--describe-and-combine`.

The old option name `--frame-by-frame` still works but prints a deprecation
warning.

## Desktop window for Linux (clair-view)

`clair-view` shows what clair recognises in a picture, video, PDF or DOCX file
in a window. In the GNOME file manager (Nautilus), right-click the files and
choose **Recognise with Clair**, or press **Ctrl+Alt+C**; they also appear
under *Open With*. A sound and an announcement tell when the answer is ready
(`sound = false` in `view.toml` turns the sound off). The answer appears in one
piece when it is complete, so Orca reads it smoothly (`live_answer = true`
shows it while it is written). It can be copied (Ctrl+Shift+C), saved next to the
file (Ctrl+S, same names as `-d`) or asked again with another question
(Ctrl+R). With several files, the arrow keys in the file list switch files
directly, Ctrl+Page Down / Ctrl+Page Up step through them from anywhere, and
Ctrl+Shift+S saves all answers at once. The window works with the keyboard and
the Orca screen reader, and follows the system language (German or English).

```bash
sudo apt install python3-gi gir1.2-adw-1 python3-nautilus
pipx uninstall clair  # if an older version is installed
pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"
clair-view --install   # menu entry, "Open With", Ctrl+Alt+C, ~/.config/clair/view.toml
nautilus -q            # restart Nautilus
```

Programs started from the file manager do not read `~/.bashrc`. Put the server
address into `~/.config/clair/view.toml` (`host = "http://server:11434"`), or
`OLLAMA_HOST` and the API keys into `~/.config/clair/config.toml` (`--install`
writes both files). `thinking = false` in `view.toml` makes thinking models
answer much sooner; the **Think first** switch (Ctrl+T) in the window turns
thinking back on for the next question, e.g. after a quick first answer. Before files
are sent to a cloud backend for the first time, the window asks.
`clair-view --uninstall` removes the menu entries. Design and decisions:
[docs/clair-view.md](docs/clair-view.md).

## Development

```bash
python -m pip install -e ".[all,dev]"  # in an active virtual environment
python -m pytest           # run the test suite
clair -p "Hello" # smoke test (needs a reachable Ollama server)
```

Format with `black` and lint with `ruff`. See [AGENTS.md](AGENTS.md) for
contribution guidelines.

## License

LGPL v3 – see [LICENSE](LICENSE).
