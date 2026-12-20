import sys
import types
from pathlib import Path

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class DummyResponse:
    def __init__(
        self,
        status_code=200,
        text="",
        json_data=None,
        lines=None,
        content=None,
        headers=None,
    ):
        self.status_code = status_code
        self.text = text
        self._json = json_data or {}
        self._lines = lines or []
        self.content = content if content is not None else text.encode("utf-8")
        self.headers = headers or {}

    def json(self):
        return self._json

    def iter_lines(self, decode_unicode=False):
        return iter(self._lines)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP error {self.status_code}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def dummy_post(url, json=None, stream=False, timeout=None):
    return DummyResponse()


def dummy_get(url, timeout=None):
    return DummyResponse()


class RequestException(OSError):
    pass


class HTTPError(RequestException):
    def __init__(self, *args, response=None):
        super().__init__(*args)
        self.response = response


requests_stub = types.SimpleNamespace(
    post=dummy_post,
    get=dummy_get,
    Response=DummyResponse,
    RequestException=RequestException,
    HTTPError=HTTPError,
)
sys.modules.setdefault("requests", requests_stub)


def make_fake_anthropic(
    text_chunks=("Hello", " world"),
    stop_reason="end_turn",
    raise_error=None,
    model_ids=("claude-opus-5-5",),
):
    """Build a stand-in for the ``anthropic`` SDK module.

    Records every client and every ``stream()`` call so tests can assert on
    the request parameters without network access.
    """

    class APIConnectionError(Exception):
        pass

    class APIStatusError(Exception):
        def __init__(self, message, status_code=500):
            super().__init__(message)
            self.status_code = status_code

    class AuthenticationError(APIStatusError):
        pass

    class NotFoundError(APIStatusError):
        pass

    class RateLimitError(APIStatusError):
        pass

    fake = types.ModuleType("anthropic")
    fake.clients = []
    fake.stream_calls = []

    class _Stream:
        def __init__(self):
            self.text_stream = iter(text_chunks)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            block = types.SimpleNamespace(type="text", text="".join(text_chunks))
            return types.SimpleNamespace(content=[block], stop_reason=stop_reason)

    class _Messages:
        def __init__(self, endpoint):
            self.endpoint = endpoint

        def stream(self, **params):
            fake.stream_calls.append((self.endpoint, params))
            if raise_error is not None:
                raise raise_error(fake)
            return _Stream()

    class _Models:
        def list(self):
            return [types.SimpleNamespace(id=m) for m in model_ids]

    class Anthropic:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.messages = _Messages("messages")
            self.beta = types.SimpleNamespace(messages=_Messages("beta"))
            self.models = _Models()
            fake.clients.append(self)

    fake.Anthropic = Anthropic
    fake.APIConnectionError = APIConnectionError
    fake.APIStatusError = APIStatusError
    fake.AuthenticationError = AuthenticationError
    fake.NotFoundError = NotFoundError
    fake.RateLimitError = RateLimitError
    return fake


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _private_config_home(tmp_path, monkeypatch):
    """Keep the developer's ~/.config/clair/config.toml out of the tests."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
