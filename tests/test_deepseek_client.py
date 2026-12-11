"""Tests for the DeepSeek fallback client.

The HTTP layer is faked at ``urllib.request.urlopen``, as in
``test_llama_client.py``, so the request shape, every failure branch and the
strict shared parser are exercised without a network call or a key.
"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

import config
import deepseek_client
import llama_client


# ── helpers ──────────────────────────────────────────────────────────────────


class FakeResponse:
    def __init__(self, body) -> None:
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:
        return False

    def read(self) -> bytes:
        return self.body


def http_error(code: int, detail: bytes = b"no") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        config.DEEPSEEK_CHAT_URL, code, "cloud said no", None, io.BytesIO(detail)
    )


def chat_reply(content, *, model: str = "deepseek-flash") -> dict:
    return {
        "model": model,
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 7,
            # DeepSeek reports the cache hit at the top level.
            "prompt_cache_hit_tokens": 128,
        },
    }


def capture(monkeypatch, body) -> dict:
    seen: dict = {}

    def fake_urlopen(request, timeout=None):
        seen["request"] = request
        seen["timeout"] = timeout
        return body if isinstance(body, BaseException) else FakeResponse(body)

    def fake_dispatch(request, timeout=None):
        if isinstance(body, BaseException):
            raise body
        return fake_urlopen(request, timeout=timeout)

    monkeypatch.setattr(deepseek_client.urllib.request, "urlopen", fake_dispatch)
    return seen


@pytest.fixture(autouse=True)
def no_ambient_key(tmp_path, monkeypatch):
    """No test may use the operator's real key or key file."""
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "")
    monkeypatch.setattr(config, "DEEPSEEK_KEY_FILE", tmp_path / "deepseek.key")


# ── the request shape ────────────────────────────────────────────────────────


def test_one_request_carries_the_prompt_and_disables_thinking(monkeypatch):
    seen = capture(monkeypatch, chat_reply("positive|0.33|high"))

    record = deepseek_client.score("An article", model="deepseek-flash", key="sk-test")

    request = seen["request"]
    assert request.full_url == "https://api.deepseek.com/chat/completions"
    assert request.get_header("Authorization") == "Bearer sk-test"
    assert request.get_header("Content-type") == "application/json"
    assert seen["timeout"] == config.DEEPSEEK_TIMEOUT_SECONDS
    body = json.loads(request.data)
    assert body["model"] == "deepseek-flash"
    assert body["messages"] == [
        {"role": "system", "content": llama_client.SYSTEM_PROMPT},
        {"role": "user", "content": "An article"},
    ]
    assert body["thinking"] == {"type": "disabled"}
    assert body["max_tokens"] == config.DEEPSEEK_MAX_TOKENS
    assert body["temperature"] == 0.0
    assert body["stream"] is False
    assert record == {
        "label": "positive",
        "score": 0.33,
        "confidence": "high",
        "reply": "positive|0.33|high",
        "elapsed_ms": record["elapsed_ms"],
        "model": "deepseek-flash",
        "prompt_tokens": 200,
        "completion_tokens": 7,
        "cached_tokens": 128,
    }


def test_score_article_maps_onto_the_workers_scale(monkeypatch):
    capture(monkeypatch, chat_reply("negative|-0.5|low"))

    record = deepseek_client.score_article(
        {"title": "Bad news", "vendor_summary": "The company warned."},
        model="deepseek-flash",
        api_key="sk-test",
    )

    assert record["score"] == 3.2
    assert record["raw"] == -0.5
    assert record["label"] == "negative"
    assert record["confidence"] == "low"
    assert record["model"] == "deepseek-flash"


def test_openai_nested_cache_usage_is_accepted(monkeypatch):
    body = chat_reply("neutral|0.0|medium")
    body["usage"] = {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 6},
    }
    capture(monkeypatch, body)

    assert deepseek_client.score("x", model="deepseek-flash", key="sk")["cached_tokens"] == 6


# ── failures: abort the pass or fail one article ────────────────────────────


@pytest.mark.parametrize("code", [401, 402, 403, 404, 408, 429, 500, 503])
def test_an_unusable_service_is_a_pass_abort(monkeypatch, code):
    capture(monkeypatch, http_error(code, b'{"error":"not today"}'))

    with pytest.raises(deepseek_client.DeepSeekDown, match=f"HTTP {code}"):
        deepseek_client.score("x", model="deepseek-flash", key="sk")


def test_a_bad_request_fails_only_that_article(monkeypatch):
    capture(monkeypatch, http_error(400, b'{"error":"bad model"}'))

    with pytest.raises(deepseek_client.DeepSeekError) as caught:
        deepseek_client.score("x", model="deepseek-flash", key="sk")
    assert not isinstance(caught.value, deepseek_client.DeepSeekDown)


def test_a_network_error_is_a_pass_abort(monkeypatch):
    capture(monkeypatch, urllib.error.URLError("connection refused"))

    with pytest.raises(deepseek_client.DeepSeekDown, match="not answering"):
        deepseek_client.score("x", model="deepseek-flash", key="sk")


def test_deepseekdown_is_also_llamadown_so_the_worker_already_handles_it():
    assert issubclass(deepseek_client.DeepSeekDown, llama_client.LlamaDown)
    assert issubclass(deepseek_client.DeepSeekDown, deepseek_client.DeepSeekError)


@pytest.mark.parametrize(
    "body, message",
    [
        (b"not json", "not JSON"),
        ({"choices": []}, "no choices"),
        ({"choices": [{"message": {}}]}, "no content"),
        (
            {"choices": [{"message": {"content": None, "reasoning_content": "hmm"}}]},
            "reasoned instead",
        ),
        ({"choices": [{"message": {"content": "positive|0.4|high|extra"}}]}, "not a reading"),
        ({"choices": [{"message": {"content": "up|0.4|high"}}]}, "not a reading"),
        ({"choices": [{"message": {"content": 42}}]}, "not text"),
        ([], "not an object"),
    ],
)
def test_every_malformed_reply_is_refused(monkeypatch, body, message):
    capture(monkeypatch, body)

    with pytest.raises(deepseek_client.DeepSeekError, match=message):
        deepseek_client.score("x", model="deepseek-flash", key="sk")


def test_no_model_and_no_key_fail_before_the_network(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("a request was sent")

    monkeypatch.setattr(deepseek_client.urllib.request, "urlopen", explode)

    with pytest.raises(deepseek_client.DeepSeekError, match="no model name"):
        deepseek_client.score("x", model="", key="sk")
    with pytest.raises(deepseek_client.DeepSeekDown, match="no API key"):
        deepseek_client.score("x", model="deepseek-flash")


# ── the key and readiness ───────────────────────────────────────────────────


def test_the_environment_key_wins_and_the_file_is_the_fallback(tmp_path, monkeypatch):
    key_file = tmp_path / "deepseek.key"
    monkeypatch.setattr(config, "DEEPSEEK_KEY_FILE", key_file)
    assert deepseek_client.api_key() == ""

    key_file.write_text("\ufeff\n  sk-from-file  \nsecond line\n", encoding="utf-8")
    assert deepseek_client.api_key() == "sk-from-file"

    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-from-environment")
    assert deepseek_client.api_key() == "sk-from-environment"


def test_readiness_names_the_model_without_leaking_the_key(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_KEY_FILE", tmp_path / "missing.key")

    ready, detail = deepseek_client.readiness()
    assert not ready
    assert "no key" in detail
    assert "missing.key" in detail

    (tmp_path / "missing.key").write_text("sk-secret\n", encoding="utf-8")
    ready, detail = deepseek_client.readiness()
    assert ready
    assert "deepseek-flash" in detail
    assert "sk-secret" not in detail


def test_readiness_honours_the_switch_and_an_empty_model(tmp_path, monkeypatch):
    (tmp_path / "deepseek.key").write_text("sk-secret\n", encoding="utf-8")
    monkeypatch.setattr(config, "DEEPSEEK_KEY_FILE", tmp_path / "deepseek.key")

    monkeypatch.setattr(config, "DEEPSEEK_FALLBACK_ENABLED", False)
    ready, detail = deepseek_client.readiness()
    assert not ready and "SENTIMENT_DEEPSEEK_FALLBACK" in detail

    monkeypatch.setattr(config, "DEEPSEEK_FALLBACK_ENABLED", True)
    monkeypatch.setattr(config, "DEEPSEEK_MODEL", "")
    ready, detail = deepseek_client.readiness()
    assert not ready and "model name" in detail
