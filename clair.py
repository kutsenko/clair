#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Send a prompt plus arbitrary files (including MP4) to Ollama.
- Prefers /api/chat; falls back to /api/generate on 404.
- Images -> base64 in the "images" field (for vision models).
- Text files -> appended to the prompt as code blocks.
- PDF/DOCX -> optional text extraction with --extract-text (pypdf / python-docx).
- MP4 -> extracts N frames (PNG, base64) and appends them to "images".

Compatible with Ollama 0.11.10 (REST).
Extended tracing via --verbose/--debug: endpoints, duration, status/body, error path.
"""

import argparse
import base64
import contextlib
import io
import json
import logging
import mimetypes
import os
import re
import sys
import tempfile
import textwrap
import time
from importlib import import_module, util
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests

# --------------------------- Logging / Tracing ---------------------------

LOG = logging.getLogger("clair")


def setup_logging(verbosity: int) -> None:
    """
    verbosity 0 = WARNING, 1 = INFO, 2+ = DEBUG
    """
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG

    handler = logging.StreamHandler(sys.stderr)
    fmt = "[%(levelname)s] %(message)s"
    if level == logging.DEBUG:
        fmt = "[%(levelname)s] %(asctime)s %(name)s: %(message)s"
    handler.setFormatter(logging.Formatter(fmt))

    LOG.setLevel(level)
    LOG.handlers.clear()
    LOG.addHandler(handler)


# ------------------------- Configuration file ---------------------------

# Every environment variable clair reads. Each can also be set in
# ~/.config/clair/config.toml; a variable set in the environment wins.
ENV_VARIABLES = {
    "OLLAMA_HOST": "Ollama server (default http://localhost:11434)",
    "LLAMACPP_HOST": "llama.cpp server, llama-server (default http://localhost:8080)",
    "LLAMACPP_API_KEY": "key of the llama.cpp server, if it was started with one",
    "OPENAI_API_KEY": "OpenAI",
    "HUGGINGFACE_API_KEY": "Hugging Face",
    "XAI_API_KEY": "xAI (Grok)",
    "GEMINI_API_KEY": "Google Gemini",
    "ANTHROPIC_API_KEY": "Anthropic Claude",
}


def config_file_path() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "clair", "config.toml")


def load_config_file(
    path: Optional[str] = None, environ: Optional[dict] = None
) -> List[str]:
    """Put the settings of config.toml into the environment.

    Only names from ENV_VARIABLES are taken, and only where the environment
    does not already have a value. Returns warnings for the caller to log.
    """
    import tomllib

    path = path or config_file_path()
    environ = os.environ if environ is None else environ
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as e:
        return [f"Ignoring {path}: {e}"]
    warnings = []
    secrets = False
    for key, value in data.items():
        if key not in ENV_VARIABLES:
            warnings.append(
                f"{path}: unknown setting '{key}'; known: {', '.join(ENV_VARIABLES)}"
            )
            continue
        if not isinstance(value, str):
            warnings.append(f"{path}: '{key}' must be a string in quotes")
            continue
        value = value.strip()
        if not value:
            continue
        secrets = secrets or key.endswith("_API_KEY")
        if not environ.get(key):
            environ[key] = value
    try:
        mode = os.stat(path).st_mode
    except OSError:
        mode = 0
    if secrets and mode & 0o077:
        warnings.append(
            f"{path} holds API keys and can be read by other users;"
            f" run: chmod 600 {path}"
        )
    return warnings


CONFIG_FILE_TEMPLATE = """\
# Settings for clair, one line per environment variable. A variable that is
# set in the environment wins over the value here. Empty values are ignored.
# Keep this file private (chmod 600): it can hold API keys.

{lines}
"""


def render_config_file(environ: Optional[dict] = None) -> str:
    """config.toml with every known variable, filled from ``environ``."""
    environ = os.environ if environ is None else environ
    lines = []
    for key, description in ENV_VARIABLES.items():
        value = environ.get(key, "").replace("\\", "").replace('"', "")
        # API keys are not copied from the environment unasked.
        if key.endswith("_API_KEY"):
            value = ""
        lines.append(f'# {description}\n{key} = "{value}"')
    return CONFIG_FILE_TEMPLATE.format(lines="\n\n".join(lines))


# ---------------------- Optional parsers for PDF/DOCX --------------------


def _optional_import(module_name: str) -> Optional[Any]:
    if module_name in sys.modules:
        return sys.modules[module_name]
    if util.find_spec(module_name) is None:
        return None
    return import_module(module_name)


def try_extract_pdf_text(path: str) -> str:
    # pypdf is the maintained successor of PyPDF2; keep PyPDF2 as fallback.
    module = _optional_import("pypdf") or _optional_import("PyPDF2")
    if module is None:
        LOG.debug("pypdf not installed – PDF will not be extracted.")
        return ""
    try:
        text = []
        with open(path, "rb") as f:
            reader = module.PdfReader(f)
            for page in reader.pages:
                text.append(page.extract_text() or "")
        out = "\n".join(text).strip()
        LOG.info("Extracted PDF text: %s (%d chars)", os.path.basename(path), len(out))
        return out
    except Exception as e:
        LOG.warning("PDF extraction failed (%s): %s", path, e)
        return ""


def try_extract_docx_text(path: str) -> str:
    module = _optional_import("docx")
    if module is None:
        LOG.debug("python-docx not installed – DOCX will not be extracted.")
        return ""
    try:
        with open(path, "rb") as f:
            blob = f.read()  # ensure closing
        doc = module.Document(io.BytesIO(blob))  # no open file handle
        out = "\n".join(p.text for p in doc.paragraphs).strip()
        LOG.info("Extracted DOCX text: %s (%d chars)", os.path.basename(path), len(out))
        return out
    except Exception as e:
        LOG.warning("DOCX extraction failed (%s): %s", path, e)
        return ""


# -------------------- Video (MP4) -> Frames (base64 PNG) -----------------


def extract_video_frames_b64(
    path: str,
    max_frames: int = 8,
    target_width: Optional[int] = 640,
) -> List[str]:
    """
    Extracts up to max_frames evenly distributed frames and returns them
    as base64-encoded PNG strings. Requires opencv-python.
    """
    frames, _ = extract_video_frames(
        path, max_frames=max_frames, target_width=target_width
    )
    return [b64 for b64, _ in frames]


def extract_video_frames(
    path: str,
    max_frames: int = 8,
    target_width: Optional[int] = 640,
) -> Tuple[List[Tuple[str, Optional[float]]], Optional[float]]:
    """
    Extracts up to max_frames evenly distributed frames.

    Returns ``(frames, duration)``: each frame is a base64-encoded PNG plus its
    position in seconds, and duration is the video length in seconds. Times are
    None when the container reports no frame rate. Requires opencv-python.
    """
    cv2_module = _optional_import("cv2")
    if cv2_module is None:
        LOG.error("opencv-python is required for video frames.")
        return [], None

    LOG.info("Video detected, extracting frames: %s", path)
    cap = cv2_module.VideoCapture(path)
    if not cap.isOpened():
        LOG.error("Could not open video: %s", path)
        return [], None

    try:
        frame_count = int(cap.get(cv2_module.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            LOG.error("No valid frames in: %s", path)
            return [], None
        fps = float(cap.get(getattr(cv2_module, "CAP_PROP_FPS", 5)) or 0)
        duration = frame_count / fps if fps > 0 else None

        num = max(1, min(max_frames, frame_count))
        indices = (
            [int(i * (frame_count - 1) / (num - 1)) for i in range(num)]
            if num > 1
            else [0]
        )

        images_b64: List[Tuple[str, Optional[float]]] = []
        for idx in indices:
            cap.set(cv2_module.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                LOG.debug("Frame %d could not be read.", idx)
                continue

            if target_width and frame.shape[1] > target_width:
                h, w = frame.shape[:2]
                scale = target_width / float(w)
                new_w = target_width
                new_h = int(h * scale)
                frame = cv2_module.resize(
                    frame,
                    (new_w, new_h),
                    interpolation=cv2_module.INTER_AREA,
                )

            ok, buf = cv2_module.imencode(".png", frame)
            if not ok:
                LOG.debug("Frame %d could not be encoded as PNG.", idx)
                continue
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            images_b64.append((b64, idx / fps if fps > 0 else None))

        LOG.info(
            "Extracted %d frames from '%s' (target width: %s)",
            len(images_b64),
            os.path.basename(path),
            f"{target_width}px" if target_width else "original",
        )
        return images_b64, duration
    finally:
        cap.release()
        del cap  # optional


# ------------------------------ Utilities --------------------------------

TEXT_LIKE_EXT = {
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".htm",
    ".css",
    ".js",
    ".ts",
    ".py",
    ".java",
    ".go",
    ".rs",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".ini",
    ".conf",
    ".log",
}

PDF_PREVIEW_MAX_PAGES = 3
DOCX_PREVIEW_MAX_IMAGES = 3
DOCX_PREVIEW_WRAP = 90
DOCX_PREVIEW_LINES_PER_IMAGE = 40


def render_text_block_to_image_b64(lines: Iterable[str]) -> Optional[str]:
    """Render wrapped text lines to a PNG image encoded as base64."""

    image_module = _optional_import("PIL.Image")
    draw_module = _optional_import("PIL.ImageDraw")
    font_module = _optional_import("PIL.ImageFont")

    if not image_module or not draw_module or not font_module:
        LOG.debug("Pillow is required to render text previews.")
        return None

    try:
        font = font_module.load_default()
    except Exception as exc:  # pragma: no cover - extremely unlikely
        LOG.warning("Failed to load Pillow default font: %s", exc)
        return None

    # Calculate approximate canvas size.
    lines_list = list(lines)
    if not lines_list:
        lines_list = [""]

    try:
        sample_bbox = font.getbbox("Mg")
        char_height = sample_bbox[3] - sample_bbox[1]
        char_width = sample_bbox[2] - sample_bbox[0]
    except Exception:  # pragma: no cover - defensive guard
        char_height = 12
        char_width = 7

    max_line_len = max(len(line) for line in lines_list)
    width = max(640, min(2048, 40 + char_width * max_line_len))
    line_height = char_height + 6
    height = max(80, 40 + line_height * len(lines_list))

    image = image_module.new("RGB", (width, height), "white")
    draw = draw_module.Draw(image)

    y = 20
    for line in lines_list:
        draw.text((20, y), line, fill="black", font=font)
        y += line_height

    with io.BytesIO() as buf:
        image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def wrap_text_for_preview(text: str, *, width: int) -> List[str]:
    wrapper = textwrap.TextWrapper(
        width=width,
        replace_whitespace=False,
        drop_whitespace=False,
    )
    lines: List[str] = []
    for paragraph in text.splitlines():
        if not paragraph:
            lines.append("")
            continue
        wrapped = wrapper.wrap(paragraph)
        if wrapped:
            lines.extend(wrapped)
        else:
            lines.append("")
    if not lines:
        lines.append("")
    return lines


def convert_docx_blob_to_image_previews(
    blob: bytes,
    *,
    max_chars: int,
    wrap: int = DOCX_PREVIEW_WRAP,
    max_images: int = DOCX_PREVIEW_MAX_IMAGES,
    lines_per_image: int = DOCX_PREVIEW_LINES_PER_IMAGE,
) -> Tuple[List[str], bool]:
    """
    Render a DOCX document to up to ``max_images`` PNG previews.

    Returns the list of base64 images and a boolean indicating whether the
    preview text had to be truncated due to ``max_chars``.
    """

    docx_module = _optional_import("docx")
    if docx_module is None:
        LOG.debug("python-docx is required for DOCX previews.")
        return [], False

    try:
        document = docx_module.Document(io.BytesIO(blob))
    except Exception as exc:
        LOG.warning("Could not open DOCX for preview: %s", exc)
        return [], False

    text = "\n".join(p.text for p in document.paragraphs).strip()
    if not text:
        return [], False

    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + "\n\n[... truncated for preview ...]"

    wrapped_lines = wrap_text_for_preview(text, width=wrap)
    chunks: List[List[str]] = []
    for idx in range(0, len(wrapped_lines), lines_per_image):
        if len(chunks) >= max_images:
            break
        chunks.append(wrapped_lines[idx : idx + lines_per_image])

    previews: List[str] = []
    for chunk in chunks:
        image_b64 = render_text_block_to_image_b64(chunk)
        if image_b64:
            previews.append(image_b64)

    if not previews:
        LOG.debug("DOCX preview rendering produced no images (Pillow missing?).")

    return previews, truncated


def convert_pdf_blob_to_image_previews(
    blob: bytes,
    *,
    max_pages: int = PDF_PREVIEW_MAX_PAGES,
    dpi: int = 200,
) -> Tuple[List[str], int]:
    """
    Render the first ``max_pages`` of a PDF as PNG previews.

    Returns a tuple of (images, total_pages_in_document).
    """

    pdfium = _optional_import("pypdfium2")
    if pdfium is None:
        LOG.debug("pypdfium2 is required for PDF previews.")
        return [], 0

    try:
        pdf = pdfium.PdfDocument(io.BytesIO(blob))
    except Exception as exc:
        LOG.warning("Could not open PDF for preview: %s", exc)
        return [], 0

    total_pages = len(pdf)
    previews: List[str] = []

    try:
        render_pages = min(total_pages, max_pages)
        for index in range(render_pages):
            page = pdf[index]
            try:
                bitmap = page.render(scale=dpi / 72)
                try:
                    image = bitmap.to_pil()
                except Exception as exc:
                    LOG.warning(
                        "PDF preview rendering requires Pillow (page %d): %s",
                        index + 1,
                        exc,
                    )
                    return [], total_pages
            except Exception as exc:
                LOG.warning("Failed to render PDF page %d: %s", index + 1, exc)
                continue
            finally:
                try:
                    bitmap.close()
                except Exception:
                    pass
                try:
                    page.close()
                except Exception:
                    pass

            with io.BytesIO() as buf:
                image.save(buf, format="PNG")
                previews.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    finally:
        try:
            pdf.close()
        except Exception:
            pass

    if not previews:
        LOG.debug("No PDF preview images were generated.")

    return previews, total_pages


# Default model per backend when -m/--model is not given. Hugging Face has no
# sensible default because available models depend on the chosen provider.
DEFAULT_MODELS = {
    "ollama": "gemma4:e4b",
    "openai": "gpt-6.2-sol",
    "xai": "grok-4.7",
    "gemini": "gemini-4-carbon",
    "claude": "claude-opus-5-5",
}

VIDEO_EXT = {".mp4", ".mov", ".webm"}  # extend as needed: .mkv ...

# Backends whose APIs can take a whole video file (--video-mode native).
# Gemini uses inline_data; the OpenAI-compatible backends send a "video_url"
# content part, which servers such as vLLM (e.g. Qwen-VL models) understand.
# llama.cpp's llama-server takes "video_url" too (checked with v1.2.0).
# Ollama and Claude only accept images, so they always get extracted frames.
NATIVE_VIDEO_BACKENDS = {"gemini", "openai", "huggingface", "xai", "llamacpp"}
# Backends that get --video-mode native unless another mode is asked for.
NATIVE_VIDEO_DEFAULT_BACKENDS = {"llamacpp"}
# Backends that speak the OpenAI Chat Completions API.
OPENAI_STYLE_BACKENDS = ("openai", "huggingface", "xai", "llamacpp")
BACKENDS = ("ollama", "llamacpp", "openai", "huggingface", "xai", "gemini", "claude")

# Gemini rejects inline requests above roughly 20 MB; larger videos need the
# File API, which clair does not use. Base64 adds about a third on top.
GEMINI_INLINE_VIDEO_LIMIT = 20 * 1024 * 1024
IMAGE_MIME_PREFIXES = ("image/",)


def _ensure_image_mime(mime: Optional[str]) -> str:
    if mime and mime.startswith("image/"):
        return mime
    return "image/png"


def is_image(path: str) -> bool:
    mime, _ = mimetypes.guess_type(path)
    return bool(mime and mime.startswith(IMAGE_MIME_PREFIXES))


def is_video(path: str) -> bool:
    _, ext = os.path.splitext(path)
    return ext.lower() in VIDEO_EXT


def infer_content_type(header: str) -> str:
    header = header.split(";")[0].strip().lower()
    if header.startswith("image/"):
        return "image"
    if header.startswith("video/"):
        return "video"
    return "doc"


def read_text_file(
    path: str, encoding: str = "utf-8", max_chars: int = 200_000
) -> Tuple[str, bool]:
    try:
        with open(path, "r", encoding=encoding, errors="replace") as f:
            data = f.read()
        truncated = False
        if len(data) > max_chars:
            data = data[:max_chars] + "\n\n[... truncated ...]"
            truncated = True
        LOG.info(
            "Read text file: %s (%d chars%s)",
            os.path.basename(path),
            len(data),
            ", truncated" if truncated else "",
        )
        return data, truncated
    except Exception as e:
        LOG.warning("Failed to read as text (%s): %s", path, e)
        return f"[ERROR reading as text: {e}]", False


def to_base64(path: str) -> str:
    with open(path, "rb") as f:
        blob = f.read()
    LOG.debug("File base64-encoded: %s (%d bytes)", os.path.basename(path), len(blob))
    return base64.b64encode(blob).decode("ascii")


# Formats that Ollama and the cloud APIs read. Everything else (AVIF, HEIC,
# TIFF, BMP, ...) is converted first, whatever the file name says.
MODEL_IMAGE_FORMATS = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "gif": "image/gif",
    "webp": "image/webp",
}


def sniff_image_format(blob: bytes) -> Optional[str]:
    """Image format from the first bytes, or None if unknown."""
    if blob.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if blob[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "webp"
    if blob[4:8] == b"ftyp":
        brand = blob[8:12]
        if brand in (b"avif", b"avis"):
            return "avif"
        if brand in (b"heic", b"heix", b"heim", b"heis", b"hevc", b"mif1", b"msf1"):
            return "heic"
    if blob[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if blob[:2] == b"BM":
        return "bmp"
    return None


def _convert_image_blob(blob: bytes) -> Optional[Tuple[bytes, str]]:
    """Re-encode an image as JPEG (or PNG with transparency), or None."""
    image_mod = _optional_import("PIL") and _optional_import("PIL.Image")
    if image_mod is None:
        return None
    heif = _optional_import("pillow_heif")
    if heif is not None:
        try:
            heif.register_heif_opener()
        except Exception as e:  # pragma: no cover - depends on the wheel
            LOG.debug("pillow_heif not usable: %s", e)
    try:
        with image_mod.open(io.BytesIO(blob)) as img:
            img.load()
            ops = _optional_import("PIL.ImageOps")  # PIL is loaded here
            if ops is not None:
                img = ops.exif_transpose(img)
            out = io.BytesIO()
            if img.mode in ("RGBA", "LA") or "transparency" in img.info:
                img.convert("RGBA").save(out, format="PNG")
                return out.getvalue(), "image/png"
            img.convert("RGB").save(out, format="JPEG", quality=90)
            return out.getvalue(), "image/jpeg"
    except Exception as e:
        LOG.debug("Pillow could not convert the image: %s", e)
        return None


def prepare_image(blob: bytes, mime: Optional[str], name: str) -> Tuple[str, str]:
    """Base64 and MIME type of an image in a format the models can read.

    The file name is not trusted: pictures saved from the web are often AVIF
    or WebP named .jpg, photos from phones HEIC. Ollama rejects such files
    with "400 Bad Request: Failed to load image".
    """
    fmt = sniff_image_format(blob)
    if fmt in MODEL_IMAGE_FORMATS:
        return base64.b64encode(blob).decode("ascii"), MODEL_IMAGE_FORMATS[fmt]
    converted = _convert_image_blob(blob)
    if converted is not None:
        data, new_mime = converted
        LOG.info("Converted %s (%s) to %s", name, (fmt or "unknown").upper(), new_mime)
        return base64.b64encode(data).decode("ascii"), new_mime
    hint = (
        " Install pillow-heif for HEIC photos (pipx inject clair pillow-heif)."
        if fmt == "heic"
        else " Install Pillow to convert it."
    )
    LOG.warning(
        "%s is a %s image, which models usually cannot read, and it could not"
        " be converted.%s",
        name,
        (fmt or "unknown").upper(),
        hint,
    )
    return base64.b64encode(blob).decode("ascii"), _ensure_image_mime(mime)


def build_user_content(
    prompt: str, text_attachments: List[Tuple[str, str]], video_notes: List[str]
) -> str:
    parts = [prompt]
    if text_attachments:
        parts.append("\n\n---\n### Attachments (Text)")
        for fname, txt in text_attachments:
            parts.append(f"\n**{fname}**:\n```\n{txt}\n```")
    if video_notes:
        parts.append("\n\n---\n### Video Notes")
        for note in video_notes:
            parts.append(f"- {note}")
    return "\n".join(parts)


def build_gemini_contents(
    text: str,
    images: List[Tuple[str, str]],
    videos: Optional[List[Tuple[str, str]]] = None,
) -> List[dict]:
    parts: List[dict] = []
    if text:
        parts.append({"text": text})
    for b64, mime in images:
        parts.append(
            {"inline_data": {"mime_type": _ensure_image_mime(mime), "data": b64}}
        )
    for b64, mime in videos or []:
        parts.append({"inline_data": {"mime_type": mime, "data": b64}})
    return [{"role": "user", "parts": parts or [{"text": ""}]}]


def video_mime(name: str) -> str:
    """Return the video MIME type for a file name (default video/mp4)."""
    mime, _ = mimetypes.guess_type(name)
    return mime if mime and mime.startswith("video/") else "video/mp4"


def default_video_mode(args) -> str:
    """The video mode when --video-mode is not given."""
    if args.backend in NATIVE_VIDEO_DEFAULT_BACKENDS and not getattr(
        args, "describe_and_combine", False
    ):
        return "native"
    return "frames"


def use_native_video(args) -> bool:
    """Whether videos are sent as whole files instead of extracted frames."""
    return (
        getattr(args, "video_mode", "frames") == "native"
        and args.backend in NATIVE_VIDEO_BACKENDS
    )


# ------------------------- HTTP + Endpoint-Fallback -----------------------


def _post_json(
    url: str, payload: dict, *, stream: bool = False, timeout: int = 1200
) -> requests.Response:
    LOG.debug("POST %s | stream=%s | timeout=%s", url, stream, timeout)
    LOG.debug("Payload keys: %s", list(payload.keys()))
    start = time.monotonic()
    resp = requests.post(url, json=payload, stream=stream, timeout=timeout)
    dur = time.monotonic() - start
    LOG.info("Response %s in %.3fs from %s", resp.status_code, dur, url)
    if resp.status_code >= 400:
        # Body (max 2k) for diagnostics
        try:
            body = resp.text
            if len(body) > 2048:
                body = body[:2048] + "\n...[truncated]..."
        except Exception:
            body = "<Body not readable>"
        LOG.warning("Error body (%s):\n---\n%s\n---", url, body)
    return resp


def _server_error_detail(resp: requests.Response) -> str:
    """The reason a server gives for an error, e.g. Ollama's {"error": "..."}."""
    try:
        text = resp.text
    except Exception:
        return ""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error", data.get("message"))
        if isinstance(error, dict):
            error = error.get("message")
        if isinstance(error, str) and error.strip():
            return error.strip()
    text = " ".join(text.split())
    if text.startswith("<"):  # HTML error pages say nothing useful
        return ""
    return text[:300]


def _raise_for_status(resp: requests.Response) -> None:
    """Like resp.raise_for_status(), but keeps the server's reason."""
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        detail = _server_error_detail(resp)
        if not detail:
            raise
        raise requests.HTTPError(f"{exc}: {detail}", response=resp) from exc


def _read_nonstream_json_fallback(resp: requests.Response) -> dict:
    """
    Robust against misconfigured streaming servers: tries resp.json() first,
    then falls back to NDJSON/line parsing (uses the last valid JSON block).
    """
    try:
        return resp.json()
    except ValueError:
        chunks = [ln for ln in resp.text.splitlines() if ln.strip()]
        for ln in reversed(chunks):
            try:
                return json.loads(ln)
            except Exception:
                continue
        raise


def send_with_fallback(
    base_url: str,
    payload_chat: dict,
    images_present: bool,
    user_content: str,
    stream: bool,
) -> str:
    """
    Tries /api/chat first. On 404:
      - if "model not found" -> clear message
      - otherwise fall back to /api/generate (prompt + images)
    Outputs the model response to stdout (streaming or final block) and
    returns it as a string.
    """
    base_url = base_url.rstrip("/")
    chat_url = base_url + "/api/chat"
    gen_url = base_url + "/api/generate"

    # 1) /api/chat
    try:
        if stream:
            buffer: List[str] = []
            with _post_json(chat_url, payload_chat, stream=True) as r:
                if r.status_code == 404:
                    body = r.text.lower()
                    if "model" in body and "not found" in body:
                        model = payload_chat.get("model", "<unknown>")
                        LOG.error(
                            "Model '%s' not found. Please run: ollama pull %s",
                            model,
                            model,
                        )
                        print(
                            f"[ERROR] Model '{model}' not found. Please run 'ollama pull {model}'.",
                            file=sys.stderr,
                        )
                        return ""
                    LOG.info(
                        "Endpoint /api/chat not available – falling back to /api/generate."
                    )
                else:
                    _raise_for_status(r)
                    LOG.info("Streaming from /api/chat started ...")
                    # Event streams and NDJSON are UTF-8; without a charset in the
                    # Content-Type, requests would decode them as Latin-1.
                    r.encoding = "utf-8"
                    for line in r.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                        except Exception:
                            print(line)
                            continue
                        if "message" in ev and "content" in ev["message"]:
                            chunk = ev["message"]["content"]
                            print(chunk, end="", flush=True)
                            buffer.append(chunk)
                        if ev.get("done"):
                            print()
                            return "".join(buffer)
        else:
            with _post_json(chat_url, payload_chat, timeout=600) as r:
                if r.status_code == 404:
                    body = r.text.lower()
                    if "model" in body and "not found" in body:
                        model = payload_chat.get("model", "<unknown>")
                        LOG.error(
                            "Model '%s' not found. Please run: ollama pull %s",
                            model,
                            model,
                        )
                        print(
                            f"[ERROR] Model '{model}' not found. Please run 'ollama pull {model}'.",
                            file=sys.stderr,
                        )
                        return ""
                    LOG.info(
                        "Endpoint /api/chat not available – falling back to /api/generate."
                    )
                else:
                    _raise_for_status(r)
                    data = _read_nonstream_json_fallback(r)
                    content = data.get("message", {}).get("content", "")
                    print(content)
                    return content
    except requests.RequestException as e:
        LOG.warning("/api/chat failed (%s). Trying fallback.", e)

    # 2) /api/generate (Fallback)
    payload_generate = {
        "model": payload_chat.get("model"),
        "prompt": user_content,
        "stream": True if stream else False,  # <<< IMPORTANT
    }
    if "think" in payload_chat:
        payload_generate["think"] = payload_chat["think"]
    if images_present:
        imgs = payload_chat["messages"][0].get("images", [])
        if imgs:
            payload_generate["images"] = imgs
    documents = payload_chat["messages"][0].get("documents")
    if documents:
        payload_generate["documents"] = documents

    try:
        if stream:
            buffer: List[str] = []
            with _post_json(gen_url, payload_generate, stream=True) as r:
                _raise_for_status(r)
                LOG.info("Streaming from /api/generate started ...")
                # Event streams and NDJSON are UTF-8; without a charset in the
                # Content-Type, requests would decode them as Latin-1.
                r.encoding = "utf-8"
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        print(line)
                        continue
                    if "response" in ev:
                        chunk = ev["response"]
                        print(chunk, end="", flush=True)
                        buffer.append(chunk)
                    if ev.get("done"):
                        print()
                        return "".join(buffer)
        else:
            with _post_json(gen_url, payload_generate, timeout=600) as r:
                _raise_for_status(r)
                data = _read_nonstream_json_fallback(r)
                content = data.get("response", "")
                print(content)
                return content
    except requests.RequestException as e:
        LOG.error("Fallback /api/generate failed: %s", e)
        print(
            f"[ERROR] Request to Ollama failed (fallback /api/generate): {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    return ""


# ------------------------------- Gemini ----------------------------------


def _extract_gemini_text(payload: dict) -> str:
    chunks: List[str] = []
    for candidate in payload.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if text:
                chunks.append(text)
    return "".join(chunks)


def send_gemini(
    base_url: str, payload: dict, *, model: str, api_key: str, stream: bool
) -> str:
    endpoint = "streamGenerateContent" if stream else "generateContent"
    url = base_url.rstrip("/") + f"/v1beta/models/{model}:{endpoint}?key={api_key}"
    headers = {"Content-Type": "application/json"}
    try:
        if stream:
            buffer: List[str] = []
            with requests.post(
                url, headers=headers, json=payload, stream=True, timeout=600
            ) as r:
                _raise_for_status(r)
                LOG.info("Streaming from Gemini started ...")
                # Event streams and NDJSON are UTF-8; without a charset in the
                # Content-Type, requests would decode them as Latin-1.
                r.encoding = "utf-8"
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if line.startswith("data: "):
                        line = line[len("data: ") :]
                    try:
                        event = json.loads(line)
                    except Exception:
                        print(line)
                        continue
                    chunk = _extract_gemini_text(event)
                    if chunk:
                        print(chunk, end="", flush=True)
                        buffer.append(chunk)
            if buffer:
                print()
            return "".join(buffer)
        else:
            with requests.post(url, headers=headers, json=payload, timeout=600) as r:
                _raise_for_status(r)
                data = r.json()
                content = _extract_gemini_text(data)
                print(content)
                return content
    except requests.RequestException as e:
        LOG.error("Request to Gemini failed: %s", e)
        print(f"[ERROR] Request to Gemini failed: {e}", file=sys.stderr)
        sys.exit(1)

    return ""


# ------------------------------- OpenAI ----------------------------------


def _openai_base(base_url: str) -> str:
    """Server address without a trailing "/v1", which clair adds itself.

    llama.cpp and vLLM print their address as http://host:8080/v1.
    """
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base


def _auth_headers(api_key: Optional[str]) -> dict:
    # A local llama.cpp server may have no key.
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _openai_headers(api_key: Optional[str]) -> dict:
    return {**_auth_headers(api_key), "Content-Type": "application/json"}


def _warn_cut_off(provider: str, finish_reason: Optional[str], answer: str) -> None:
    if finish_reason != "length":
        return
    if answer.strip():
        message = f"{provider} stopped at its token limit; the answer is cut off."
    else:
        message = (
            f"{provider} stopped at its token limit before answering; a thinking"
            " model may have used it all for thinking. Try --no-thinking."
        )
    LOG.warning(message)


def _send_openai_style(
    base_url: str, payload: dict, api_key: Optional[str], stream: bool, provider: str
) -> str:
    """Send payload to an OpenAI-compatible Chat Completions API."""
    url = _openai_base(base_url) + "/v1/chat/completions"
    headers = _openai_headers(api_key)

    try:
        if stream:
            buffer: List[str] = []
            with requests.post(
                url, headers=headers, json=payload, stream=True, timeout=600
            ) as r:
                _raise_for_status(r)
                LOG.info("Streaming from %s started ...", provider)
                finish_reason = None
                # Event streams and NDJSON are UTF-8; without a charset in the
                # Content-Type, requests would decode them as Latin-1.
                r.encoding = "utf-8"
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if line.startswith("data: "):
                        line = line[len("data: ") :]
                    if line.strip() == "[DONE]":
                        break
                    try:
                        ev = json.loads(line)
                    except Exception:
                        print(line)
                        continue
                    choice = (ev.get("choices") or [{}])[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    # Thinking arrives as "reasoning_content" and is not shown.
                    chunk = (choice.get("delta") or {}).get("content") or ""
                    if chunk:
                        print(chunk, end="", flush=True)
                        buffer.append(chunk)
            print()
            answer = "".join(buffer)
            _warn_cut_off(provider, finish_reason, answer)
            return answer
        else:
            with requests.post(url, headers=headers, json=payload, timeout=600) as r:
                _raise_for_status(r)
                data = r.json()
                choice = (data.get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content") or ""
                print(content)
                _warn_cut_off(provider, choice.get("finish_reason"), content)
                return content
    except requests.RequestException as e:
        LOG.error("Request to %s failed: %s", provider, e)
        print(f"[ERROR] Request to {provider} failed: {e}", file=sys.stderr)
        sys.exit(1)

    return ""


def send_openai(base_url: str, payload: dict, api_key: str, stream: bool) -> str:
    """Send payload to OpenAI's Chat Completions API."""
    return _send_openai_style(base_url, payload, api_key, stream, "OpenAI")


def send_huggingface(base_url: str, payload: dict, api_key: str, stream: bool) -> str:
    """Send payload to Hugging Face's Chat Completions API."""
    return _send_openai_style(base_url, payload, api_key, stream, "Hugging Face")


def send_xai(base_url: str, payload: dict, api_key: str, stream: bool) -> str:
    """Send payload to xAI's Grok Chat Completions API."""
    return _send_openai_style(base_url, payload, api_key, stream, "xAI")


def send_llamacpp(
    base_url: str, payload: dict, api_key: Optional[str], stream: bool
) -> str:
    """Send payload to a llama.cpp server (llama-server, OpenAI-compatible)."""
    return _send_openai_style(base_url, payload, api_key, stream, "llama.cpp")


def llamacpp_default_model(base_url: str, api_key: Optional[str]) -> str:
    """The model a llama.cpp server serves, from /v1/models.

    llama-server serves one model and accepts any name for it; asking keeps
    the name right for servers that route between several models.
    """
    url = _openai_base(base_url) + "/v1/models"
    try:
        resp = requests.get(url, headers=_auth_headers(api_key), timeout=30)
        _raise_for_status(resp)
        for item in resp.json().get("data", []):
            if item.get("id"):
                return item["id"]
    except (requests.RequestException, ValueError) as e:
        LOG.info("Could not ask %s for its model: %s", url, e)
    return "default"


# ------------------------------- Claude ----------------------------------

# Output budget per request; requests are always streamed internally, so a
# large value does not risk HTTP timeouts.
CLAUDE_MAX_TOKENS = 64000

# Models that accept server-side refusal fallbacks (beta). On a policy decline
# the API re-runs the request on a suitable fallback model in the same call.
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
CLAUDE_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}


def _load_anthropic_sdk() -> Any:
    """Return the anthropic SDK module or exit with an install hint."""
    sdk = _optional_import("anthropic")
    if sdk is None:
        LOG.error("The 'anthropic' package is required for backend 'claude'.")
        print(
            "[ERROR] The 'anthropic' package is required for backend 'claude'."
            " Install it with 'pip install anthropic'.",
            file=sys.stderr,
        )
        sys.exit(1)
    return sdk


def build_claude_messages(payload: dict) -> List[dict]:
    """Convert an OpenAI-style chat payload into Anthropic Messages API format.

    Text parts become ``text`` blocks; ``image_url`` parts with data URLs become
    base64 ``image`` blocks (other URLs become ``url`` image sources). Images are
    placed before the text, which Claude handles best.
    """
    messages: List[dict] = []
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, str):
            parts: List[dict] = [{"type": "text", "text": content}]
        else:
            parts = list(content or [])
        images: List[dict] = []
        texts: List[dict] = []
        for part in parts:
            if part.get("type") == "text":
                texts.append({"type": "text", "text": part.get("text", "")})
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                if url.startswith("data:") and ";base64," in url:
                    header, data = url.split(",", 1)
                    media_type = header[len("data:") :].split(";", 1)[0]
                    source = {"type": "base64", "media_type": media_type, "data": data}
                else:
                    source = {"type": "url", "url": url}
                images.append({"type": "image", "source": source})
        messages.append({"role": msg.get("role", "user"), "content": images + texts})
    return messages


def send_claude(base_url: str, payload: dict, api_key: str, stream: bool) -> str:
    """Send payload to Anthropic's Messages API via the official SDK."""
    sdk = _load_anthropic_sdk()
    model = payload.get("model")
    client = sdk.Anthropic(api_key=api_key, base_url=base_url)
    params: dict = {
        "model": model,
        "max_tokens": CLAUDE_MAX_TOKENS,
        "messages": build_claude_messages(payload),
    }
    if model in CLAUDE_FALLBACK_MODELS:
        messages_api = client.beta.messages
        params["betas"] = [CLAUDE_FALLBACK_BETA]
        params["fallbacks"] = "default"
    else:
        messages_api = client.messages

    try:
        with messages_api.stream(**params) as response_stream:
            if stream:
                for chunk in response_stream.text_stream:
                    print(chunk, end="", flush=True)
            message = response_stream.get_final_message()
    except sdk.AuthenticationError as e:
        _claude_fail("Authentication failed – check ANTHROPIC_API_KEY", e)
    except sdk.NotFoundError as e:
        _claude_fail(f"Model '{model}' not found", e)
    except sdk.RateLimitError as e:
        _claude_fail("Rate limit exceeded – try again later", e)
    except sdk.APIStatusError as e:
        _claude_fail(f"Request failed with HTTP {e.status_code}", e)
    except sdk.APIConnectionError as e:
        _claude_fail("Connection to the Anthropic API failed", e)

    text = "".join(
        getattr(block, "text", "")
        for block in message.content
        if getattr(block, "type", None) == "text"
    )
    if not stream:
        print(text)
    if message.stop_reason == "refusal":
        LOG.warning("Claude declined the request (stop_reason=refusal).")
        print("[WARN] Claude declined the request.", file=sys.stderr)
    elif message.stop_reason == "max_tokens":
        LOG.warning("Claude response truncated at max_tokens=%d.", CLAUDE_MAX_TOKENS)
        print("[WARN] Claude response was truncated (max_tokens).", file=sys.stderr)
    return text


def _claude_fail(reason: str, error: Exception) -> None:
    LOG.error("Request to Claude failed: %s: %s", reason, error)
    print(f"[ERROR] Request to Claude failed: {reason}: {error}", file=sys.stderr)
    sys.exit(1)


def list_openai_models(
    base_url: str, api_key: Optional[str], provider: str = "OpenAI"
) -> None:
    """Fetch and print available model IDs from an OpenAI-compatible API."""
    url = _openai_base(base_url) + "/v1/models"
    try:
        resp = requests.get(url, headers=_auth_headers(api_key), timeout=60)
        _raise_for_status(resp)
        data = resp.json()
        for item in data.get("data", []):
            model_id = item.get("id")
            if model_id:
                print(model_id)
    except requests.RequestException as e:
        LOG.error("Request to %s models endpoint failed: %s", provider, e)
        print(
            f"[ERROR] Request to {provider} models endpoint failed: {e}",
            file=sys.stderr,
        )
        sys.exit(1)


def list_ollama_models(base_url: str) -> None:
    """Fetch and print models available on an Ollama server."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        resp = requests.get(url, timeout=60)
        _raise_for_status(resp)
        data = resp.json()
        for item in data.get("models", []):
            name = item.get("name")
            if name:
                print(name)
    except requests.RequestException as e:
        LOG.error("Request to Ollama tags endpoint failed: %s", e)
        print(f"[ERROR] Request to Ollama tags endpoint failed: {e}", file=sys.stderr)
        sys.exit(1)


def list_gemini_models(base_url: str, api_key: str) -> None:
    """Fetch and print available models from the Gemini API."""
    url = base_url.rstrip("/") + "/v1beta/models"
    params = {"key": api_key}
    try:
        while True:
            resp = requests.get(url, params=params, timeout=60)
            _raise_for_status(resp)
            data = resp.json()
            for item in data.get("models", []):
                model_name = item.get("name")
                if model_name:
                    print(model_name)
            token = data.get("nextPageToken")
            if not token:
                break
            params["pageToken"] = token
    except requests.RequestException as e:
        LOG.error("Request to Gemini models endpoint failed: %s", e)
        print(f"[ERROR] Request to Gemini models endpoint failed: {e}", file=sys.stderr)
        sys.exit(1)


def list_claude_models(base_url: str, api_key: str) -> None:
    """Fetch and print available models from the Anthropic API via the SDK."""
    sdk = _load_anthropic_sdk()
    client = sdk.Anthropic(api_key=api_key, base_url=base_url)
    try:
        for model in client.models.list():
            print(model.id)
    except (sdk.APIStatusError, sdk.APIConnectionError) as e:
        LOG.error("Request to Claude models endpoint failed: %s", e)
        print(f"[ERROR] Request to Claude models endpoint failed: {e}", file=sys.stderr)
        sys.exit(1)


def describe_frame(
    video_name: str, number: int, total: int, seconds: Optional[float]
) -> str:
    """Label one extracted frame, e.g. "frame 2 of 4 of 'a.mp4' at 1.3 s"."""
    label = f"frame {number} of {total} of video '{video_name}'"
    return f"{label} at {seconds:.1f} s" if seconds is not None else label


def describe_video_frames(
    name: str,
    frames: List[Tuple[str, Optional[float]]],
    duration: Optional[float],
) -> str:
    """Tell the model which frames of a video it gets, in which order and when."""
    length = f" ({duration:.1f} s long)" if duration is not None else ""
    times = [seconds for _, seconds in frames]
    if all(t is not None for t in times):
        when = ", taken at " + ", ".join(f"{t:.1f} s" for t in times)
    else:
        when = ""
    return (
        f"Video '{name}'{length}: {len(frames)} frames are attached as images in"
        f" chronological order{when}. Treat them as one continuous scene: describe"
        " the action and what changes over time, mention the unchanging"
        " setting only once, and do not repeat yourself or end with a summary."
    )


def send_request(
    args,
    text: str,
    images: List[Tuple[str, str]],
    videos: Optional[List[Tuple[str, str]]] = None,
    documents: Optional[List[dict]] = None,
    *,
    stream: Optional[bool] = None,
) -> str:
    """Build the backend-specific payload for one prompt and send it.

    The send functions print the answer to stdout and return it.
    """
    stream = args.stream if stream is None else stream
    videos = videos or []
    if args.backend == "gemini":
        payload = {
            "contents": build_gemini_contents(
                text,
                [(b64, _ensure_image_mime(mime)) for b64, mime in images],
                videos,
            )
        }
        return send_gemini(
            args.host, payload, model=args.model, api_key=args.api_key, stream=stream
        )

    if args.backend in OPENAI_STYLE_BACKENDS or args.backend == "claude":
        content_parts: List[dict] = [{"type": "text", "text": text}]
        for b64, mime in images:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{_ensure_image_mime(mime)};base64,{b64}"
                    },
                }
            )
        for b64, mime in videos:
            content_parts.append(
                {"type": "video_url", "video_url": {"url": f"data:{mime};base64,{b64}"}}
            )
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": content_parts}],
            "stream": bool(stream),
        }
        if getattr(args, "no_thinking", False) and args.backend == "llamacpp":
            # Qwen3-style chat templates of llama-server read this switch.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        sender = {
            "openai": send_openai,
            "huggingface": send_huggingface,
            "xai": send_xai,
            "llamacpp": send_llamacpp,
            "claude": send_claude,
        }[args.backend]
        return sender(args.host, payload, api_key=args.api_key, stream=stream)

    # Ollama: /api/chat with images as a list of base64 strings.
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": text}],
        "stream": bool(stream),
    }
    if getattr(args, "no_thinking", False):
        payload["think"] = False
    if images:
        payload["messages"][0]["images"] = [b64 for b64, _ in images]
        LOG.info("Images in payload: %d (including possible video frames)", len(images))
    if documents:
        payload["messages"][0]["documents"] = documents
    return send_with_fallback(
        args.host,
        payload,
        images_present=bool(images),
        user_content=text,
        stream=stream,
    )


# Step 1 of --describe-and-combine, first image: a short inventory of the scene.
FIRST_IMAGE_PROMPT = (
    "You are looking at one still image: {label} (image {index} of {total}).\n"
    "Write brief notes on what it shows: first the setting in one short"
    " sentence, then the people or objects that matter for the task below,"
    " with their position in the picture, what they look like and what they"
    " are doing. Keep it under 80 words. Describe only this image; do not"
    " guess what happens before or after it.\n\n"
    "Task: {task}"
)

# Step 1, every later image: only what differs from the image before it, so
# the static setting is not described again and again.
NEXT_IMAGE_PROMPT = (
    "You are looking at one still image: {label} (image {index} of {total}).\n"
    "This is how the previous image ({previous_label}) was described:\n"
    "{previous}\n\n"
    "Compare this image with that description and note only what is different"
    " now: what moved and where to, what appeared or disappeared, what changed"
    " in appearance, what someone is doing now. Do not repeat anything that is"
    " unchanged. If nothing relevant changed, answer exactly: No change."
    " Keep it under 50 words.\n\n"
    "Task: {task}"
)

# Step 2: turn the notes into one account of the action.
SYNTHESIS_PROMPT = (
    "Notes on {total} images, in chronological order (for video frames with"
    " time stamps). The first note describes the scene; each later note lists"
    " only what changed since the previous image.\n\n"
    "{observations}\n\n"
    "Fulfil the request below by telling what happens as one continuous"
    " account. Introduce the setting in at most one sentence, then put the"
    " action at the centre: what moves or changes, how, and in which order."
    " Mention every unchanging detail at most once. Do not go through the"
    " images one by one, do not repeat yourself, do not end with a summary of"
    " what you already said, and do not mention the notes or the images."
    " Be concise unless the request asks for detail.\n\n"
    "Request:\n{task}"
)


def describe_images_one_by_one(
    args,
    user_content: str,
    images: List[Tuple[str, str]],
    labels: List[str],
    documents: Optional[List[dict]] = None,
) -> str:
    """Describe each image in its own request, then combine the notes.

    For models that accept only one image per request. The first image is
    described briefly; each later one only by what changed since the image
    before it, so the notes follow the action instead of repeating the scene.
    The notes are logged at INFO level (-v); a final text-only request turns
    them into one answer, which is the only thing printed.
    """
    total = len(images)
    LOG.info("Describe-and-combine: describing %d images one at a time", total)
    observations: List[str] = []
    previous = previous_label = ""
    for index, (image, label) in enumerate(zip(images, labels), start=1):
        if index == 1:
            prompt = FIRST_IMAGE_PROMPT.format(
                label=label, index=index, total=total, task=args.prompt or ""
            )
        else:
            prompt = NEXT_IMAGE_PROMPT.format(
                label=label,
                index=index,
                total=total,
                previous_label=previous_label,
                previous=previous,
                task=args.prompt or "",
            )
        with contextlib.redirect_stdout(io.StringIO()):
            description = send_request(args, prompt, [image], stream=False).strip()
        LOG.info("Image %d/%d (%s): %s", index, total, label, description)
        observations.append(f"{index}. {label}: {description}")
        # Chain on the last image that actually changed something, so a run
        # of "No change" still compares against a real description.
        if description.rstrip(".").lower() != "no change":
            previous, previous_label = description, label

    synthesis = SYNTHESIS_PROMPT.format(
        total=total, observations="\n".join(observations), task=user_content
    )
    LOG.info("Describe-and-combine: combining %d notes", total)
    return send_request(args, synthesis, [], documents=documents)


def process_single(args) -> None:
    images_b64: List[Tuple[str, str]] = []
    # Human-readable names for entries of images_b64, by index (file name,
    # or video frame with its time stamp). Unlabelled entries get "image N".
    image_labels: Dict[int, str] = {}
    videos_b64: List[Tuple[str, str]] = []
    text_attachments: List[Tuple[str, str]] = []
    video_notes: List[str] = []
    document_attachments: List[dict] = []

    def add_video(path: str, name: str) -> None:
        """Attach a video natively or as extracted frames, per --video-mode."""
        if use_native_video(args):
            with open(path, "rb") as fh:
                blob = fh.read()
            if args.backend == "gemini" and len(blob) > GEMINI_INLINE_VIDEO_LIMIT:
                LOG.warning(
                    "Video '%s' is %d bytes; Gemini may reject inline videos above"
                    " ~20 MB.",
                    name,
                    len(blob),
                )
            videos_b64.append(
                (base64.b64encode(blob).decode("ascii"), video_mime(name))
            )
            LOG.info("Attached video natively: %s (%d bytes)", name, len(blob))
            return
        frames, duration = extract_video_frames(
            path,
            max_frames=max(1, args.video_max_frames),
            target_width=args.video_width if args.video_width > 0 else None,
        )
        if frames:
            for number, (frame, seconds) in enumerate(frames, start=1):
                image_labels[len(images_b64)] = describe_frame(
                    name, number, len(frames), seconds
                )
                images_b64.append((frame, "image/png"))
            video_notes.append(describe_video_frames(name, frames, duration))
        else:
            video_notes.append(
                f"Video '{name}' could not be processed "
                f"(maybe run 'pip install opencv-python')."
            )

    def record_document_attachment(
        name: str, data: bytes, mime_type: Optional[str]
    ) -> None:
        """Render previews for binary documents and fall back to attachments."""

        mime = mime_type or "application/octet-stream"

        if mime == "application/pdf":
            previews, total_pages = convert_pdf_blob_to_image_previews(data)
            if previews:
                plural = "s" if len(previews) != 1 else ""
                total_display = total_pages or len(previews)
                note = (
                    f"[PDF preview ready: {name} | {len(previews)} image{plural}"
                    f" | {len(data)} bytes | first {len(previews)} of {total_display} pages"
                    " | use --extract-text for local parsing]"
                )
                text_attachments.append((name, note))
                for image_b64 in previews:
                    images_b64.append((image_b64, "image/png"))
                LOG.info(
                    "Rendered %d preview image(s) for PDF '%s'.",
                    len(previews),
                    name,
                )
                return
            placeholder = (
                f"[PDF preview unavailable: {name} | {len(data)} bytes | install"
                " 'pypdfium2'+'Pillow' or use --extract-text]"
            )
        elif (
            mime
            == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ):
            previews, truncated = convert_docx_blob_to_image_previews(
                data, max_chars=args.max_chars
            )
            if previews:
                plural = "s" if len(previews) != 1 else ""
                suffix = " (truncated)" if truncated else ""
                note = (
                    f"[DOCX preview ready: {name} | {len(previews)} image{plural}"
                    f" | {len(data)} bytes{suffix} | use --extract-text for text mode]"
                )
                text_attachments.append((name, note))
                for image_b64 in previews:
                    images_b64.append((image_b64, "image/png"))
                LOG.info(
                    "Rendered %d preview image(s) for DOCX '%s'.",
                    len(previews),
                    name,
                )
                return
            placeholder = (
                f"[DOCX preview unavailable: {name} | {len(data)} bytes | install"
                " 'python-docx'+'Pillow' or use --extract-text]"
            )
        else:
            placeholder = (
                f"[Document attached: {name} | MIME: {mime} | {len(data)} bytes]"
            )

        document_attachments.append(
            {
                "name": name,
                "data": base64.b64encode(data).decode("ascii"),
                "mime_type": mime,
            }
        )
        text_attachments.append((name, placeholder))
        LOG.info(
            "Stored binary attachment for '%s' (mime=%s, %d bytes)",
            name,
            mime,
            len(data),
        )

    # --- Gather URLs ---
    for url in args.urls:
        try:
            resp = requests.get(url, timeout=60)
            _raise_for_status(resp)
            header_ct = resp.headers.get("Content-Type", "")
            ctype = args.type or infer_content_type(header_ct)
            name = os.path.basename(urlparse(url).path) or url

            if ctype == "image":
                mime = header_ct.split(";")[0].strip().lower()
                if not mime.startswith("image/"):
                    mime = None
                image_labels[len(images_b64)] = f"image '{name}'"
                images_b64.append(prepare_image(resp.content, mime, name))
                LOG.info("Fetched image URL: %s (%d bytes)", url, len(resp.content))
                continue

            if ctype == "video":
                suffix = os.path.splitext(name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                    tmp.write(resp.content)
                    tmp.flush()
                    add_video(tmp.name, name if "." in name else name + suffix)
                LOG.info("Fetched video URL: %s (%d bytes)", url, len(resp.content))
                continue

            # default: treat as doc/text
            header_main = header_ct.split(";")[0].lower()
            if not header_main:
                _, guess_ext = os.path.splitext(name)
                if guess_ext.lower() == ".pdf":
                    header_main = "application/pdf"
                elif guess_ext.lower() == ".docx":
                    header_main = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if header_main == "application/pdf":
                if args.extract_text:
                    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
                        tmp.write(resp.content)
                        tmp.flush()
                        extracted = try_extract_pdf_text(tmp.name)
                    content = extracted or resp.text
                else:
                    record_document_attachment(name, resp.content, header_main)
                    continue
            elif (
                header_main
                == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            ):
                if args.extract_text:
                    with tempfile.NamedTemporaryFile(suffix=".docx") as tmp:
                        tmp.write(resp.content)
                        tmp.flush()
                        extracted = try_extract_docx_text(tmp.name)
                    content = extracted or resp.text
                else:
                    record_document_attachment(name, resp.content, header_main)
                    continue
            else:
                content = resp.text

            truncated = False
            if len(content) > args.max_chars:
                content = content[: args.max_chars] + "\n\n[... truncated ...]"
                truncated = True
            text_attachments.append((name, content))
            LOG.info(
                "Fetched URL: %s (%d chars%s)",
                url,
                len(content),
                ", truncated" if truncated else "",
            )
        except Exception as e:
            LOG.warning("Failed to fetch URL %s: %s", url, e)

    # --- Gather files ---
    for path in args.files:
        if not os.path.isfile(path):
            LOG.warning("File not found: %s", path)
            continue

        if is_image(path):
            try:
                mime, _ = mimetypes.guess_type(path)
                name = os.path.basename(path)
                image_labels[len(images_b64)] = f"image '{name}'"
                with open(path, "rb") as fh:
                    images_b64.append(prepare_image(fh.read(), mime, name))
                LOG.info("Added image: %s", path)
            except Exception as e:
                LOG.error("Could not read image (%s): %s", path, e)
            continue

        if is_video(path):
            add_video(path, os.path.basename(path))
            continue

        _, ext = os.path.splitext(path)
        ext = ext.lower()

        if ext in TEXT_LIKE_EXT:
            content, _ = read_text_file(path, max_chars=args.max_chars)
            text_attachments.append((os.path.basename(path), content))
            continue

        if ext == ".pdf":
            if args.extract_text:
                extracted = try_extract_pdf_text(path)
                if extracted:
                    if len(extracted) > args.max_chars:
                        extracted = (
                            extracted[: args.max_chars] + "\n\n[... truncated ...]"
                        )
                    text_attachments.append((os.path.basename(path), extracted))
                    continue
            else:
                try:
                    with open(path, "rb") as fh:
                        blob = fh.read()
                    record_document_attachment(
                        os.path.basename(path), blob, "application/pdf"
                    )
                    continue
                except Exception as e:
                    LOG.warning("Failed to read PDF as binary (%s): %s", path, e)

        if ext == ".docx":
            if args.extract_text:
                extracted = try_extract_docx_text(path)
                if extracted:
                    if len(extracted) > args.max_chars:
                        extracted = (
                            extracted[: args.max_chars] + "\n\n[... truncated ...]"
                        )
                    text_attachments.append((os.path.basename(path), extracted))
                    continue
            else:
                try:
                    with open(path, "rb") as fh:
                        blob = fh.read()
                    record_document_attachment(
                        os.path.basename(path),
                        blob,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                    continue
                except Exception as e:
                    LOG.warning("Failed to read DOCX as binary (%s): %s", path, e)

        # Fallback: try as text (may be binary)
        content, _ = read_text_file(path, max_chars=args.max_chars)
        text_attachments.append((os.path.basename(path), content))

    user_content = build_user_content(args.prompt, text_attachments, video_notes)

    if args.describe_and_combine and images_b64:
        labels = [image_labels.get(i, f"image {i + 1}") for i in range(len(images_b64))]
        response = describe_images_one_by_one(
            args, user_content, images_b64, labels, document_attachments
        )
    else:
        response = send_request(
            args, user_content, images_b64, videos_b64, document_attachments
        )

    if args.output:
        if args.output is True:
            if args.files:
                filename = args.files[0] + ".txt"
            else:
                filename = "response.txt"
        else:
            filename = args.output
        try:
            with open(filename, "w", encoding="utf-8") as fh:
                fh.write(response)
            LOG.info("Saved response to %s", filename)
        except Exception as e:
            LOG.error("Could not write output file %s: %s", filename, e)


# ------------------------------ Directory mode ------------------------------


def is_result_file(name: str, siblings: Set[str]) -> bool:
    """Tell whether ``name`` is a saved answer for another file next to it.

    Answers are called ``<source>.txt`` or ``<source>-N.txt``. Answers to
    answers (``<source>.txt.txt``), as written by older versions, count too.
    """
    if not name.endswith(".txt"):
        return False
    stem = name[: -len(".txt")]
    return any(
        source in siblings or is_result_file(source, siblings)
        for source in (stem, re.sub(r"-\d+$", "", stem))
    )


def has_result(path: str) -> bool:
    """An empty file does not count: failed requests may leave one behind."""
    return os.path.isfile(path) and os.path.getsize(path) > 0


def next_result_path(base: str) -> str:
    """Return the first of ``<base>.txt``, ``<base>-1.txt``, ... without an answer."""
    path = base + ".txt"
    number = 0
    while has_result(path):
        number += 1
        path = f"{base}-{number}.txt"
    return path


def find_source_files(directory: str, out_dir: Optional[str]) -> List[str]:
    """List the files below ``directory``, without saved answers.

    ``out_dir`` is left out when it lies inside ``directory``.
    """
    sources: List[str] = []
    for dirpath, dirnames, filenames in os.walk(directory):
        if out_dir:
            dirnames[:] = [
                d
                for d in dirnames
                if os.path.realpath(os.path.join(dirpath, d))
                != os.path.realpath(out_dir)
            ]
        siblings = set(filenames)
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            if is_result_file(name, siblings):
                LOG.info("Ignoring saved answer: %s", path)
            else:
                sources.append(path)
    return sources


def process_directory(args) -> None:
    """Process each source file on its own and save the answer per file.

    Files that already have an answer are skipped, or, with --reprocess,
    processed again into a new numbered file.
    """
    out_dir = args.output if isinstance(args.output, str) else None
    skipped = 0
    for path in find_source_files(args.directory, out_dir):
        base = path
        if out_dir:
            base = os.path.join(out_dir, os.path.relpath(path, args.directory))
        if not args.reprocess and has_result(base + ".txt"):
            LOG.info("Skipping %s: %s.txt already exists", path, base)
            skipped += 1
            continue
        if out_dir:
            os.makedirs(os.path.dirname(base), exist_ok=True)
        sub_args = argparse.Namespace(**vars(args))
        sub_args.directory = None
        sub_args.files = [path]
        sub_args.output = next_result_path(base)
        process_single(sub_args)
    if skipped:
        print(
            f"[INFO] Skipped {skipped} file(s) that already have an answer;"
            " use --reprocess to process them again.",
            file=sys.stderr,
        )


# Where each backend lives and which variable holds its key.
BACKEND_LABELS = {
    "ollama": "Ollama",
    "llamacpp": "llama.cpp",
    "openai": "OpenAI",
    "huggingface": "Hugging Face",
    "xai": "xAI",
    "gemini": "Gemini",
    "claude": "Claude",
}
BACKEND_HOSTS = {  # backend: (variable for the address, default address)
    "ollama": ("OLLAMA_HOST", "http://localhost:11434"),
    "llamacpp": ("LLAMACPP_HOST", "http://localhost:8080"),
    "openai": (None, "https://api.openai.com"),
    "huggingface": (None, "https://router.huggingface.co"),
    "xai": (None, "https://api.x.ai"),
    "gemini": (None, "https://generativelanguage.googleapis.com"),
    "claude": (None, "https://api.anthropic.com"),
}
BACKEND_KEYS = {  # backend: (variable for the key, whether it is required)
    "llamacpp": ("LLAMACPP_API_KEY", False),
    "openai": ("OPENAI_API_KEY", True),
    "huggingface": ("HUGGINGFACE_API_KEY", True),
    "xai": ("XAI_API_KEY", True),
    "gemini": ("GEMINI_API_KEY", True),
    "claude": ("ANTHROPIC_API_KEY", True),
}


def backend_host(backend: str, host: Optional[str]) -> str:
    """--host if given, else the backend's variable, else its default."""
    if host:
        return host
    variable, default = BACKEND_HOSTS[backend]
    return (os.environ.get(variable) if variable else None) or default


def backend_api_key(backend: str, purpose: str) -> Optional[str]:
    """The backend's API key; exits if a required one is missing."""
    if backend not in BACKEND_KEYS:
        return None
    variable, required = BACKEND_KEYS[backend]
    api_key = os.environ.get(variable) or None
    if api_key is None and required:
        message = (
            f"{variable} environment variable is required {purpose}"
            f" (or set it in {config_file_path()})."
        )
        LOG.error(message)
        print(f"[ERROR] {message}", file=sys.stderr)
        sys.exit(1)
    return api_key


def init_config_file(path: Optional[str] = None) -> int:
    """Write config.toml with every known variable unless it exists."""
    path = path or config_file_path()
    if os.path.exists(path):
        print(f"Kept {path}")
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(render_config_file())
    print(f"Wrote {path}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        prog="clair",
        description="Send a prompt plus files (including MP4) to AI backends.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=(
            "Model name. Defaults per backend: "
            + ", ".join(f"{b}={m}" for b, m in DEFAULT_MODELS.items())
            + "; required for huggingface."
        ),
    )
    parser.add_argument("-p", "--prompt", help="Prompt/user instruction")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-f",
        "--file",
        action="append",
        dest="files",
        default=[],
        help="File path (repeatable)",
    )
    group.add_argument(
        "--url",
        action="append",
        dest="urls",
        default=[],
        help="Fetch URL and include response text (repeatable)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help=(
            "Ask a thinking model to answer without thinking first (Ollama:"
            ' "think": false; llama.cpp: enable_thinking=false). Much faster;'
            " a model that cannot think may refuse it."
        ),
    )
    parser.add_argument(
        "--init-config",
        action="store_true",
        help=(
            "Write ~/.config/clair/config.toml with every environment variable"
            " clair reads, if it does not exist, and exit"
        ),
    )
    parser.add_argument(
        "--list-models",
        metavar="BACKEND",
        choices=BACKENDS,
        help="List available models for the specified backend and exit",
    )
    parser.add_argument(
        "-d",
        "--directory",
        help=(
            "Process all files in DIRECTORY individually; files that already"
            " have an answer ('<file>.txt') are skipped"
        ),
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help=(
            "With -d: also process files that already have an answer and save"
            " the new one as '<file>-1.txt', '<file>-2.txt', ..."
        ),
    )
    parser.add_argument(
        "--host", default=None, help="API host (default: depends on backend)"
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=BACKENDS,
        default="ollama",
        help="API backend to use",
    )
    parser.add_argument(
        "-t",
        "--type",
        choices=["image", "video", "doc"],
        dest="type",
        help="Override content type for fetched URLs",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=200_000,
        help="Max chars per text file (before truncation)",
    )
    parser.add_argument(
        "--extract-text",
        action="store_true",
        help="Use local text extraction tools for PDF/DOCX",
    )
    parser.add_argument(
        "--stream", action="store_true", help="Stream response as server-sent events"
    )
    parser.add_argument(
        "--video-max-frames", type=int, default=8, help="Max extracted frames per video"
    )
    parser.add_argument(
        "--video-width", type=int, default=640, help="Width to resize frames (0=off)"
    )
    parser.add_argument(
        "--video-mode",
        choices=["frames", "native"],
        default=None,
        help=(
            "How videos are sent: 'frames' extracts still images (default);"
            " 'native' sends the whole file to backends that accept video"
            " (gemini, llamacpp, and OpenAI-compatible servers such as vLLM;"
            " default for llamacpp)"
        ),
    )
    parser.add_argument(
        "--describe-and-combine",
        action="store_true",
        help=(
            "For models that accept only one image per request: describe each"
            " image/video frame in its own request (later ones only by what"
            " changed), then combine the notes into one account of the action"
            " (per-image notes with -v)"
        ),
    )
    # Old name of --describe-and-combine, kept so existing scripts keep working.
    parser.add_argument(
        "--frame-by-frame",
        action="store_true",
        dest="frame_by_frame_legacy",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "-o",
        "--output",
        nargs="?",
        const=True,
        default=False,
        metavar="FILE",
        help="Save response to a file. Optional filename; defaults to '<first file>.txt'",
    )

    # Tracing / verbosity
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="More output (once = INFO, twice = DEBUG)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Alias for very verbose logging (DEBUG)"
    )

    args = parser.parse_args()
    if args.debug:
        args.verbose = max(args.verbose, 2)
    setup_logging(args.verbose)
    for warning in load_config_file():
        LOG.warning(warning)

    if args.frame_by_frame_legacy:
        print(
            "[WARN] --frame-by-frame is deprecated; use --describe-and-combine.",
            file=sys.stderr,
        )
        args.describe_and_combine = True

    if args.init_config:
        sys.exit(init_config_file())

    if args.list_models:
        backend = args.list_models
        host = backend_host(backend, args.host)
        api_key = backend_api_key(backend, "to list models")
        if backend == "ollama":
            list_ollama_models(host)
        elif backend in OPENAI_STYLE_BACKENDS:
            list_openai_models(host, api_key, BACKEND_LABELS[backend])
        elif backend == "gemini":
            list_gemini_models(host, api_key)
        elif backend == "claude":
            list_claude_models(host, api_key)
        return

    if not args.prompt:
        parser.error("the following arguments are required: -p/--prompt")

    if args.reprocess and not args.directory:
        parser.error("--reprocess requires -d/--directory")

    args.host = backend_host(args.backend, args.host)
    args.api_key = backend_api_key(args.backend, f"for backend '{args.backend}'")

    if args.video_mode is None:
        args.video_mode = default_video_mode(args)
    if args.video_mode == "native":
        if args.describe_and_combine:
            LOG.error(
                "--video-mode native cannot be combined with --describe-and-combine."
            )
            print(
                "[ERROR] --video-mode native cannot be combined with --describe-and-combine.",
                file=sys.stderr,
            )
            sys.exit(1)
        if args.backend not in NATIVE_VIDEO_BACKENDS:
            LOG.warning(
                "Backend '%s' does not accept video files; extracting frames instead.",
                args.backend,
            )
            print(
                f"[WARN] Backend '{args.backend}' does not accept video files;"
                " extracting frames instead.",
                file=sys.stderr,
            )

    if not args.model and args.backend == "llamacpp":
        args.model = llamacpp_default_model(args.host, args.api_key)
    if not args.model:
        args.model = DEFAULT_MODELS.get(args.backend)
        if not args.model:
            LOG.error("No default model for backend '%s'.", args.backend)
            print(
                f"[ERROR] Backend '{args.backend}' has no default model;"
                " pass one with -m/--model.",
                file=sys.stderr,
            )
            sys.exit(1)

    LOG.info(
        "Starting clair | model=%s | host=%s | files=%d | urls=%d | stream=%s | backend=%s",
        args.model,
        args.host,
        len(args.files),
        len(args.urls),
        args.stream,
        args.backend,
    )

    if args.directory:
        if not os.path.isdir(args.directory):
            LOG.error("Directory not found: %s", args.directory)
            return

        process_directory(args)
        return

    process_single(args)


if __name__ == "__main__":
    main()
