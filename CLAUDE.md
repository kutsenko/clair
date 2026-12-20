# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**CLAIR (AI CLI Tools)** is a unified command-line gateway for interacting with multiple AI/LLM backends (Ollama, OpenAI, Hugging Face, xAI/Grok, Google Gemini, Anthropic Claude). It enables users to send prompts with attachments (text files, images, videos, PDFs, DOCX documents) to different AI models with intelligent content processing and format handling.

The entire application is contained in a single **~1980-line `clair.py` file** organized into logical sections for maintainability.

## Common Commands

### Installation and Setup

```bash
# Create and activate virtual environment
python3 -m venv .venv      # On Windows: py -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
# Inside the venv always use `python` (Windows venvs have no python3.exe)

# Install dependencies
python -m pip install --upgrade pip
# Editable install: provides the `clair` command, optional extras and pytest
python -m pip install -e ".[all,dev]"
```

### Running the Application

```bash
# Basic usage: send prompt to default backend (Ollama)
clair -p "Hello"

# With file attachment and specific backend
clair -p "Analyze this" -f path/to/file -b openai

# Process entire directory recursively
clair -p "Review all files" -d path/to/directory -o output_dir

# Fetch and process content from URL
clair -p "Summarize" --url https://example.com -b gemini

# List available models for a backend
clair --list-models openai
clair --list-models claude
clair --list-models ollama
```

### Testing

```bash
# Run the smoke test (mandatory before committing)
clair -p "Hello"

# Run all automated tests
pytest

# Run specific test file
pytest tests/unit/test_backend_selection.py

# Run with verbose output
pytest -v

# Run only integration tests
pytest tests/integration/
```

### Code Quality

Format with `black` and lint with `ruff` when possible:

```bash
black clair.py
ruff check clair.py
```

## Architecture Overview

### Core Processing Pipeline

The main execution flow follows this pattern:

```
main() [CLI Entry Point]
  ↓
parse_args() [Parse command-line arguments]
  ↓
process_single(args) [Process single file/prompt]
  ├─ Fetch URLs (if --url provided)
  ├─ Detect content type (text, image, video, PDF, DOCX)
  ├─ Extract content/render previews/extract frames
  ├─ Encode to base64 if needed
  ├─ Build backend-specific payload
  └─ Send request via selected backend
     └─ Output response (stdout or file)
```

For directory processing, `process_directory()` calls `process_single()` for each source file while preserving the relative directory structure. `find_source_files()` leaves out saved answers (`<file>.txt`, `<file>-N.txt`, see `is_result_file()`) and an output directory inside the input directory. Files with a non-empty answer are skipped; `--reprocess` processes them again into the next free `<file>-N.txt`.

### Desktop window (clair-view)

`clair-view` (see `docs/clair-view.md`) runs `clair ... --stream` as a subprocess per file and shows the answer in a GTK 4 / libadwaita window, by default in one step when complete (`_show_whole()` swaps in a new buffer; streaming into the focused view made Orca speak in choppy bits). `--install` writes the Nautilus extension, the `.desktop` file and a Nautilus script with the Ctrl+Alt+C shortcut (`scripts-accels`). `clair_view.py` must stay importable without GTK and without clair's dependencies (it is tested in CI without PyGObject); it restarts itself with `/usr/bin/python3` when PyGObject is missing (pipx venvs). `clair_view_gtk.py` holds the window and is only imported on demand. Keep user-facing strings in `TEXTS` for both `en` and `de`.

### Content Processing Pipeline

The application intelligently handles different file types:

1. **Text Files** (`read_text_file()`):
   - Reads and truncates to configurable length
   - Preserves encoding

2. **Images** (JPEG, PNG, WebP, GIF):
   - Detected via extension and MIME type
   - `prepare_image()` sniffs the real format (`sniff_image_format()`); formats outside `MODEL_IMAGE_FORMATS` (AVIF, HEIC, TIFF, BMP) are converted to JPEG/PNG with Pillow (`pillow-heif` for HEIC), since Ollama answers them with 400
   - Base64-encoded for backend transmission

3. **Videos** (MP4, MOV, WebM), handled by the `add_video()` helper in `process_single()`:
   - **Default (`--video-mode frames`)**: Frame extraction via `extract_video_frames()` (frames with time stamps plus duration; `extract_video_frames_b64()` is a thin wrapper; requires `opencv-python`). `describe_video_frames()` adds a note with duration and frame times to the prompt
   - **`--describe-and-combine`** (old name `--frame-by-frame`, hidden alias with a deprecation warning): `describe_images_one_by_one()` sends each image alone (labelled via `describe_frame()`, stdout suppressed, logged at INFO). The first image uses `FIRST_IMAGE_PROMPT`; later ones use `NEXT_IMAGE_PROMPT` with the previous description and report only changes ("No change" keeps the last real description as reference). One text-only request with `SYNTHESIS_PROMPT` then tells the action without repetition; only that answer is printed
   - **`--video-mode native`**: Whole file base64-encoded into `videos_b64`, sent as Gemini `inline_data` or OpenAI-compatible `video_url` part (for `NATIVE_VIDEO_BACKENDS`; e.g. vLLM with Qwen-VL, llama-server). Without `--video-mode`, `default_video_mode()` picks native for `NATIVE_VIDEO_DEFAULT_BACKENDS` (llamacpp) unless `--describe-and-combine` is given. Ollama and Claude fall back to frames with a warning. Not combinable with `--describe-and-combine`

4. **PDFs**:
   - **Default**: Render to PNG previews via `convert_pdf_blob_to_image_previews()` (requires `pypdfium2` + `Pillow`)
   - **With `--extract-text`**: Extract text via `try_extract_pdf_text()` (requires `pypdf`; falls back to legacy `PyPDF2`)
   - **Fallback**: Attach raw binary with explanation

5. **DOCX Files**:
   - **Default**: Render snapshots to PNG via `convert_docx_blob_to_image_previews()` (requires `Pillow`)
   - **With `--extract-text`**: Extract paragraph text via `try_extract_docx_text()` (requires `python-docx`)
   - **Fallback**: Attach raw binary with explanation

### Backend Implementations

Each backend has consistent `send_<backend>()` and `list_<backend>_models()` functions:

1. **Ollama** (default, local):
   - Endpoint: `http://localhost:11434` (configurable via `OLLAMA_HOST`)
   - `send_with_fallback()`: Tries `/api/chat` then falls back to `/api/generate`
   - Supports streaming via Server-Sent Events (SSE)
   - No API key required

2. **OpenAI**:
   - API Key: `OPENAI_API_KEY` environment variable
   - Endpoint: `https://api.openai.com/v1/chat/completions`
   - Vision-capable models automatically selected

3. **Hugging Face**:
   - API Key: `HUGGINGFACE_API_KEY` environment variable
   - Inference Providers router: `https://router.huggingface.co` (OpenAI-compatible)

4. **llama.cpp** (`llamacpp`, local):
   - Endpoint: `LLAMACPP_HOST` (default `http://localhost:8080`, a trailing `/v1` is accepted); key `LLAMACPP_API_KEY` only if the server has one
   - OpenAI-compatible via `_send_openai_style()`; the model comes from `/v1/models` (`llamacpp_default_model()`)
   - `--no-thinking` sends `chat_template_kwargs: {enable_thinking: false}` (Ollama: `think: false`); `_warn_cut_off()` reports a token limit hit while thinking

5. **xAI (Grok)**:
   - API Key: `XAI_API_KEY` environment variable
   - OpenAI-compatible API format

6. **Google Gemini**:
   - API Key: `GEMINI_API_KEY` environment variable
   - Custom payload format handled by `build_gemini_contents()`
   - Supports pagination for model listing

7. **Anthropic Claude**:
   - API Key: `ANTHROPIC_API_KEY` environment variable
   - Endpoint: `https://api.anthropic.com`, native Messages API via the official `anthropic` SDK (loaded through `_optional_import()`)
   - `build_claude_messages()` converts the shared OpenAI-style payload into Anthropic content blocks (images first)
   - Requests are always streamed internally (`CLAUDE_MAX_TOKENS`); server-side refusal fallbacks are enabled for models in `CLAUDE_FALLBACK_MODELS`
   - Model listing via `client.models.list()`

`send_request()` builds the backend-specific payload (text, images, videos, documents) and dispatches to the `send_<backend>()` function; both the normal and the describe-and-combine path use it. OpenAI, Hugging Face and xAI use `_send_openai_style()` for common request handling; Gemini and Claude have their own payload formats.

Default models per backend live in `DEFAULT_MODELS`; Hugging Face has none and requires `-m`.

### Optional Dependencies

The application gracefully handles missing optional modules via `_optional_import()`:

- **pypdf** (or legacy PyPDF2): PDF text extraction (`--extract-text` mode)
- **python-docx**: DOCX text extraction (`--extract-text` mode)
- **Pillow**: Document/text-to-image rendering
- **pypdfium2**: PDF-to-image rendering (paired with Pillow)
- **opencv-python**: Video frame extraction

Missing dependencies trigger informative warnings; features degrade gracefully.

### Error Handling Strategy

1. **Missing API Keys**: Explicit error messages guide users to set environment variables
2. **Failed Requests**: HTTP errors logged with endpoint and status code
3. **Optional Dependencies**: Warnings logged; fallback to raw binary attachment
4. **Content Type Mismatches**: User override via `-t/--type` flag (image, video, doc)

### Key Design Patterns

1. **Graceful Degradation**: Missing optional dependencies don't break core functionality
2. **Backend Abstraction**: Consistent interface across all AI backends
3. **Content Type Detection**: MIME type inference from file extensions and HTTP headers
4. **Fallback Strategy**: Ollama tries `/api/chat`, falls back to `/api/generate` for broader compatibility
5. **Streaming Support**: Server-Sent Events for real-time response output
6. **Configuration via Environment**: All API keys from environment variables

## File Structure

```
clair/
├── clair.py                        # Main application (~1980 lines)
├── clair_view.py                   # clair-view: config, installer, Nautilus extension (no GTK)
├── clair_view_gtk.py               # clair-view window (GTK 4 / libadwaita, system Python)
├── docs/clair-view.md              # Concept of clair-view
├── pyproject.toml                  # Packaging; entry point `clair = "clair:main"`, reads the requirements files
├── requirements.txt                # Core dependencies
├── requirements-optional.txt       # Extra `all` (previews, extraction, video)
├── requirements-dev.txt            # Extra `dev` (pytest)
├── README.md                       # User documentation (English)
├── README.de.md                    # User documentation (German)
├── AGENTS.md                       # Developer guidelines
├── CLAUDE.md                       # This file
├── LICENSE                         # LGPL v3
├── tests/
│   ├── conftest.py                 # Shared test utilities and mocks
│   ├── unit/                       # Unit tests
│   │   ├── test_backend_selection.py
│   │   ├── test_claude_backend.py
│   │   ├── test_clair_view.py
│   │   ├── test_native_video.py
│   │   ├── test_optional_imports.py
│   │   ├── test_text_extraction_flag.py
│   │   ├── test_describe_and_combine.py
│   │   ├── test_llamacpp_and_config.py
│   │   ├── test_utils.py
│   │   └── test_video_logging.py
│   └── integration/                # Integration tests
│       ├── test_directory_option.py
│       ├── test_output_option.py
│       ├── test_send_with_fallback.py
│       └── test_url_option.py
└── .github/workflows/
    └── ci.yml                      # GitHub Actions CI
```

## Internal Function Organization

The `clair.py` file is organized into these logical sections:

1. **Logging and Tracing**: `setup_logging()`
2. **Optional Dependencies**: `_optional_import()`
3. **CLI Argument Parsing**: `parse_args()`
4. **Content Type Detection**: `is_image()`, `is_video()`, `infer_content_type()`
5. **File Reading**: `read_text_file()`, `to_base64()`
6. **Text Extraction**: `try_extract_pdf_text()`, `try_extract_docx_text()`
7. **Video Processing**: `extract_video_frames_b64()`
8. **Document Preview Rendering**: `render_text_block_to_image_b64()`, `convert_pdf_blob_to_image_previews()`, `convert_docx_blob_to_image_previews()`
9. **Content Building**: `build_user_content()`, `build_gemini_contents()`
10. **HTTP Communication**: `_post_json()`, `_read_nonstream_json_fallback()`
11. **Backend Implementations**: `send_ollama()`, `send_with_fallback()`, `send_openai()`, `send_huggingface()`, `send_xai()`, `send_gemini()`, `send_claude()`
12. **Model Listing**: `list_ollama_models()`, `list_openai_models()`, `list_gemini_models()`, `list_claude_models()` (OpenAI-compatible backends share `list_openai_models()`)
13. **Main Entry Point**: `main()`, `process_directory()`, `process_single()`

## Development Workflow

1. **Before Making Changes**:
   - Ensure you understand which content type or backend your change affects
   - Review the relevant test files in `tests/`

2. **When Adding a New Backend**:
   - Implement `send_<backend>()` function following the pattern of existing backends
   - Add `list_<backend>_models()` for model discovery
   - Add backend option to argument parser
   - Create corresponding tests in `tests/unit/test_backend_selection.py` and optionally in `tests/integration/`
   - Update `README.md` with the new backend and API key environment variable
   - Update `AGENTS.md` if applicable

3. **When Modifying Content Processing**:
   - Changes to text/image/video handling should be in their respective functions
   - Test with small sample files (no sample data is checked in)
   - Ensure graceful degradation for optional dependencies
   - Update both unit and integration tests

4. **Code Style**:
   - Follow PEP 8 conventions
   - Use `black` for formatting and `ruff` for linting
   - Write clear, focused methods with single responsibility
   - Document with English comments and docstrings

5. **Testing Requirements**:
   - Run smoke test: `clair -p "Hello"`
   - Run full test suite: `pytest`
   - Ensure tests pass before committing
   - Add tests for new backends, content types, or features

## Environment Variables

**Backend API Keys:**
- `OPENAI_API_KEY` – OpenAI
- `HUGGINGFACE_API_KEY` – Hugging Face
- `XAI_API_KEY` – xAI/Grok
- `GEMINI_API_KEY` – Google Gemini
- `ANTHROPIC_API_KEY` – Anthropic Claude

**Server addresses:**
- `OLLAMA_HOST` – Ollama endpoint (default: `http://localhost:11434`)
- `LLAMACPP_HOST`, `LLAMACPP_API_KEY` – llama.cpp server (default: `http://localhost:8080`)

All of these can also be set in `~/.config/clair/config.toml` (`load_config_file()`, called first in `main()`; the environment wins). Every variable clair reads must be listed in `ENV_VARIABLES`; `test_every_variable_clair_reads_is_known` checks that. Backend hosts and keys come from `BACKEND_HOSTS`/`BACKEND_KEYS` via `backend_host()`/`backend_api_key()`.

## Testing Infrastructure

**Test Utilities** (`conftest.py`):
- Mock HTTP responses for backends
- Dummy request objects for testing
- Reusable test fixtures

**Unit Tests** cover:
- Backend initialization and API key validation
- Optional dependency handling
- PDF/DOCX text extraction modes
- Video frame processing
- Utility functions

**Integration Tests** cover:
- Directory recursion and output preservation
- File output handling
- URL fetching and content type detection
- Ollama endpoint fallback behavior

## Known Limitations and Edge Cases

1. **Large Files**: Text files are truncated at configurable lengths to avoid overwhelming model context windows
2. **Optional Dependencies**: PDF previews require both `pypdfium2` AND `Pillow`; fallback to text extraction or raw binary
3. **Video Frames**: Frame extraction quality depends on `opencv-python` version and codec support
4. **Streaming**: Supported for Ollama, the OpenAI-compatible backends, Gemini and Claude via `--stream`
5. **URL Content Type**: Auto-detection from HTTP headers; override with `-t/--type` if needed
6. **Directory Mode**: Output filenames derived from input filenames; `.txt` extension added

## Contributing

Before committing:
1. Run the smoke test
2. Run the full test suite
3. Format code with `black` and lint with `ruff`
4. Update documentation if behavior changes
5. Use concise, imperative commit messages
6. In PRs, describe the change and list tests executed
