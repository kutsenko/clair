import sys

import pytest

import clair
from tests.conftest import make_fake_anthropic

PNG_B64 = "iVBORw0KGgo="


def _payload(model="claude-opus-5-5", with_image=True):
    content = [{"type": "text", "text": "Describe"}]
    if with_image:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{PNG_B64}"},
            }
        )
    return {"model": model, "messages": [{"role": "user", "content": content}]}


def test_build_claude_messages_converts_images_first():
    messages = clair.build_claude_messages(_payload())
    assert messages == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": PNG_B64,
                    },
                },
                {"type": "text", "text": "Describe"},
            ],
        }
    ]


def test_build_claude_messages_plain_string_and_url():
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://x/a.png"}}
                ],
            },
            {"role": "user", "content": "hi"},
        ]
    }
    messages = clair.build_claude_messages(payload)
    assert messages[0]["content"][0]["source"] == {
        "type": "url",
        "url": "https://x/a.png",
    }
    assert messages[1]["content"] == [{"type": "text", "text": "hi"}]


def test_send_claude_uses_fallbacks_for_supported_model(monkeypatch, capsys):
    fake = make_fake_anthropic()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    out = clair.send_claude("https://api.anthropic.com", _payload(), "key", False)
    assert out == "Hello world"
    assert capsys.readouterr().out == "Hello world\n"
    endpoint, params = fake.stream_calls[0]
    assert endpoint == "beta"
    assert params["betas"] == [clair.CLAUDE_FALLBACK_BETA]
    assert params["fallbacks"] == "default"
    assert params["model"] == "claude-opus-5-5"
    assert params["max_tokens"] == clair.CLAUDE_MAX_TOKENS
    assert fake.clients[0].kwargs == {
        "api_key": "key",
        "base_url": "https://api.anthropic.com",
    }


def test_send_claude_plain_endpoint_for_other_models(monkeypatch):
    fake = make_fake_anthropic()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    clair.send_claude("https://h", _payload(model="claude-haiku-5-5"), "k", False)
    endpoint, params = fake.stream_calls[0]
    assert endpoint == "messages"
    assert "fallbacks" not in params and "betas" not in params


def test_send_claude_streams_chunks(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "anthropic", make_fake_anthropic())
    clair.send_claude("https://h", _payload(), "k", True)
    assert capsys.readouterr().out == "Hello world"


def test_send_claude_warns_on_refusal(monkeypatch, capsys):
    fake = make_fake_anthropic(stop_reason="refusal")
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    clair.send_claude("https://h", _payload(), "k", False)
    assert "declined" in capsys.readouterr().err


def test_send_claude_auth_error_exits(monkeypatch, capsys):
    fake = make_fake_anthropic(
        raise_error=lambda sdk: sdk.AuthenticationError("bad key", 401)
    )
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    with pytest.raises(SystemExit) as exc:
        clair.send_claude("https://h", _payload(), "k", False)
    assert exc.value.code == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_send_claude_without_sdk_exits(monkeypatch, capsys):
    monkeypatch.setattr(clair, "_optional_import", lambda name: None)
    with pytest.raises(SystemExit) as exc:
        clair.send_claude("https://h", _payload(), "k", False)
    assert exc.value.code == 1
    assert "pip install anthropic" in capsys.readouterr().err


def test_claude_backend_end_to_end(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "token")
    fake = make_fake_anthropic()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setattr(sys, "argv", ["prog", "-p", "hi", "-b", "claude"])
    clair.main()
    _, params = fake.stream_calls[0]
    assert params["model"] == clair.DEFAULT_MODELS["claude"]
    assert params["messages"][0]["content"][-1]["text"].startswith("hi")
    assert "Hello world" in capsys.readouterr().out


def test_huggingface_requires_explicit_model(monkeypatch, capsys):
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "token")
    monkeypatch.setattr(sys, "argv", ["prog", "-p", "hi", "-b", "huggingface"])
    with pytest.raises(SystemExit) as exc:
        clair.main()
    assert exc.value.code == 1
    assert "-m/--model" in capsys.readouterr().err


def test_explicit_model_overrides_default(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "token")
    fake = make_fake_anthropic()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setattr(
        sys, "argv", ["prog", "-p", "hi", "-b", "claude", "-m", "claude-sonnet-5-5"]
    )
    clair.main()
    assert fake.stream_calls[0][1]["model"] == "claude-sonnet-5-5"
