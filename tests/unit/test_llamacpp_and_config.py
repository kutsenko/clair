"""llama.cpp backend and ~/.config/clair/config.toml."""

import io
import json
import os
import stat
import sys

import pytest

import clair
from clair import (
    ENV_VARIABLES,
    init_config_file,
    load_config_file,
    main,
    render_config_file,
)


def set_argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["prog", *args])


def write(path, text, mode=0o600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(path, mode)


class StreamResponse:
    """Server-sent events like llama-server sends them: no charset given."""

    def __init__(self, events, status=200):
        self.status_code = status
        self.encoding = "ISO-8859-1"
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n"
        self._raw = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=False):
        for raw in io.BytesIO(self._raw).read().split(b"\n"):
            yield raw.decode(self.encoding) if decode_unicode else raw


class JsonResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


# ------------------------------------------------------------ config.toml


def test_every_variable_clair_reads_is_known():
    source = open(clair.__file__, encoding="utf-8").read()
    import re

    read = set(re.findall(r'os\.environ\.get\("([A-Z_]+)"', source))
    read |= {v for v, _ in clair.BACKEND_HOSTS.values() if v}
    read |= {v for v, _ in clair.BACKEND_KEYS.values()}
    read -= {"XDG_CONFIG_HOME"}
    assert read <= set(ENV_VARIABLES)


def test_config_file_fills_missing_variables(tmp_path):
    path = str(tmp_path / "config.toml")
    write(
        path,
        'OLLAMA_HOST = "http://h:1"\nOPENAI_API_KEY = "from-file"\nXAI_API_KEY = ""\n',
    )
    environ = {"OPENAI_API_KEY": "from-env"}
    assert load_config_file(path, environ) == []
    assert environ == {"OLLAMA_HOST": "http://h:1", "OPENAI_API_KEY": "from-env"}


def test_config_file_reports_problems(tmp_path):
    path = str(tmp_path / "config.toml")
    write(path, 'OLAMA_HOST = "x"\nOLLAMA_HOST = 5\n')
    warnings = load_config_file(path, {})
    assert "unknown setting 'OLAMA_HOST'" in warnings[0]
    assert "'OLLAMA_HOST' must be a string" in warnings[1]

    write(path, "not toml [")
    assert load_config_file(path, {})[0].startswith("Ignoring")


def test_config_file_with_keys_must_be_private(tmp_path):
    path = str(tmp_path / "config.toml")
    write(path, 'GEMINI_API_KEY = "k"\n', mode=0o644)
    assert "chmod 600" in load_config_file(path, {})[0]
    write(path, 'OLLAMA_HOST = "http://h:1"\n', mode=0o644)
    assert load_config_file(path, {}) == []


def test_config_file_is_used_by_main(monkeypatch, capsys):
    write(clair.config_file_path(), 'OLLAMA_HOST = "http://from-config:11434"\n')
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    seen = []

    def fake_get(url, timeout=None):
        seen.append(url)
        return JsonResponse({"models": [{"name": "m1"}]})

    monkeypatch.setattr("clair.requests.get", fake_get)
    set_argv(monkeypatch, "--list-models", "ollama")
    main()
    assert seen == ["http://from-config:11434/api/tags"]


def test_init_config_lists_every_variable(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_HOST", "http://h:1")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    path = str(tmp_path / "clair" / "config.toml")
    assert init_config_file(path) == 0
    text = open(path, encoding="utf-8").read()
    for name in ENV_VARIABLES:
        assert f"\n{name} = " in text
    assert 'OLLAMA_HOST = "http://h:1"' in text
    assert "secret" not in text  # keys are not copied unasked
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert load_config_file(path, {}) == []

    assert init_config_file(path) == 0  # an existing file is kept
    assert "Kept" in capsys.readouterr().out


def test_render_config_file_is_valid_toml():
    import tomllib

    data = tomllib.loads(render_config_file({"OLLAMA_HOST": 'a"b'}))
    assert data["OLLAMA_HOST"] == "ab"


# ------------------------------------------------------------- llama.cpp


def test_llamacpp_lists_models_from_its_host(monkeypatch, capsys):
    monkeypatch.setenv("LLAMACPP_HOST", "http://box:8080/v1")
    monkeypatch.setenv("LLAMACPP_API_KEY", "k")
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append((url, headers))
        return JsonResponse({"data": [{"id": "qwen"}]})

    monkeypatch.setattr("clair.requests.get", fake_get)
    set_argv(monkeypatch, "--list-models", "llamacpp")
    main()
    assert calls == [("http://box:8080/v1/models", {"Authorization": "Bearer k"})]
    assert "qwen" in capsys.readouterr().out


def test_list_models_follows_host(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    calls = []
    monkeypatch.setattr(
        "clair.requests.get",
        lambda url, headers=None, timeout=None: calls.append(url)
        or JsonResponse({"data": []}),
    )
    set_argv(monkeypatch, "--list-models", "openai", "--host", "http://vllm:8000")
    main()
    assert calls == ["http://vllm:8000/v1/models"]


def test_llamacpp_without_key_sends_no_authorization(monkeypatch, capsys):
    monkeypatch.delenv("LLAMACPP_API_KEY", raising=False)
    monkeypatch.delenv("LLAMACPP_HOST", raising=False)
    monkeypatch.setattr(
        "clair.requests.get",
        lambda url, headers=None, timeout=None: JsonResponse(
            {"data": [{"id": "served"}]}
        ),
    )
    posts = []

    def fake_post(url, headers=None, json=None, stream=False, timeout=None):
        posts.append((url, headers, json))
        return StreamResponse(
            [
                {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
                {"choices": [{"delta": {"content": "Grüße"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    monkeypatch.setattr("clair.requests.post", fake_post)
    set_argv(monkeypatch, "-b", "llamacpp", "-p", "hi", "--stream", "--no-thinking")
    main()
    url, headers, payload = posts[0]
    assert url == "http://localhost:8080/v1/chat/completions"
    assert "Authorization" not in headers
    assert payload["model"] == "served"
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    # UTF-8 although the response names no charset; thinking is not printed.
    assert capsys.readouterr().out.strip() == "Grüße"


def test_cut_off_while_thinking_is_reported(monkeypatch, capsys):
    monkeypatch.setenv("LLAMACPP_HOST", "http://box:8080")
    monkeypatch.setattr(
        "clair.requests.post",
        lambda *a, **k: StreamResponse(
            [
                {
                    "choices": [
                        {"delta": {"reasoning_content": "x"}, "finish_reason": "length"}
                    ]
                }
            ]
        ),
    )
    set_argv(monkeypatch, "-b", "llamacpp", "-m", "m", "-p", "hi", "--stream")
    main()
    assert "--no-thinking" in capsys.readouterr().err


def test_ollama_no_thinking(monkeypatch):
    posts = []

    class Ok:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "ok"}}

        text = '{"message": {"content": "ok"}}'

    def fake_post(url, json=None, stream=False, timeout=None):
        posts.append(json)
        return Ok()

    monkeypatch.setattr("clair.requests.post", fake_post)
    set_argv(monkeypatch, "-p", "hi", "--no-thinking")
    main()
    assert posts[0]["think"] is False


@pytest.mark.parametrize("backend", ["llamacpp", "ollama"])
def test_local_backends_need_no_key(monkeypatch, backend):
    assert clair.backend_api_key(backend, "for a test") is None
