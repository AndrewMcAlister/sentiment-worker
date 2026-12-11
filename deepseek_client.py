"""DeepSeek's cloud API, used when the local llama.cpp server is unreachable.

This is the fallback, not a second opinion.  The worker always asks the local
model first; only a local server that is down (or that dies mid-file) sends a
file here.  A whole file is read by one engine, so its score never mixes a
local reading with a cloud one.

The API is OpenAI-compatible (``POST /chat/completions``).  Three details are
deliberate:

* ``thinking: {"type": "disabled"}`` - DeepSeek's reasoning models otherwise
  spend the generation budget on ``reasoning_content`` and return null
  ``content``, exactly the failure ``enable_thinking: false`` prevents locally;
* the same fixed system prompt, strict ``LABEL|SCORE|CONFIDENCE`` parser and
  ``-1..+1`` to ``1-10`` map as :mod:`llama_client`, imported rather than
  copied so the two engines cannot drift apart;
* the error classes derive from the llama client's, so the worker's existing
  rule - an unreachable server aborts the pass, a bad reply fails one article -
  applies to the cloud unchanged.  :class:`DeepSeekDown` is both a
  :class:`~llama_client.LlamaDown` and a :class:`DeepSeekError`.

The key is read from ``DEEPSEEK_API_KEY`` at service start, or from
``config.DEEPSEEK_KEY_FILE`` (the first non-empty line).  A LocalSystem service
cannot read the interactive user's Credential Manager, which is why the file
is the supported alternative.  The key is never written to a log or a
sentiment file.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

import config
import llama_client


class DeepSeekError(llama_client.LlamaError):
    """DeepSeek answered with nothing this worker can record."""


class DeepSeekDown(DeepSeekError, llama_client.LlamaDown):
    """DeepSeek is unreachable, unauthorised, out of credit or throttling.

    It is deliberately also a :class:`~llama_client.LlamaDown`: every request in
    the pass will fail the same way, so the worker should abort and leave the
    file marked rather than count each article as a bad article.
    """


def api_key() -> str:
    """The configured key: ``DEEPSEEK_API_KEY`` first, then the key file.

    The file is read on every call rather than cached, so a service started
    before the key was installed picks it up without a restart.  The read is
    bounded to one small file and happens only when the fallback is used.
    """
    from_environment = (config.DEEPSEEK_API_KEY or "").strip()
    if from_environment:
        return from_environment
    try:
        text = config.DEEPSEEK_KEY_FILE.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return ""
    for line in text.splitlines():
        candidate = line.strip()
        if candidate:
            return candidate
    return ""


def readiness() -> Tuple[bool, str]:
    """``(can_fall_back, detail)`` without making a network call.

    Used by ``--check`` and by the worker's log line.  The detail never contains
    the key, only where it was expected or which model would answer.
    """
    if not config.DEEPSEEK_FALLBACK_ENABLED:
        return False, "disabled by SENTIMENT_DEEPSEEK_FALLBACK"
    if not config.DEEPSEEK_MODEL:
        return False, "no model name is configured"
    if not api_key():
        return False, (
            "no key: set DEEPSEEK_API_KEY or write one to " f"{config.DEEPSEEK_KEY_FILE}"
        )
    return True, f"{config.DEEPSEEK_MODEL} at {config.DEEPSEEK_CHAT_URL}"


def _unavailable(code: int) -> bool:
    """Whether an HTTP status means "do not try the next article"."""
    # 401/402/403/404 are configuration or account problems, not one bad
    # article: aborting leaves the files queued until an operator fixes it.
    return code >= 500 or code in {401, 402, 403, 404, 408, 429}


def score(
    article: str,
    *,
    model: str,
    timeout: Optional[float] = None,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """One article, one chat-completions request, no retry.

    Raises :class:`DeepSeekDown` when the service is not usable and
    :class:`DeepSeekError` when it answered but produced no reading.
    """
    if not model:
        raise DeepSeekError("no model name was resolved for the request")
    credential = (key if key is not None else api_key()).strip()
    if not credential:
        raise DeepSeekDown(
            "DeepSeek has no API key: set DEEPSEEK_API_KEY or write one to "
            f"{config.DEEPSEEK_KEY_FILE}"
        )
    seconds = config.DEEPSEEK_TIMEOUT_SECONDS if timeout is None else timeout
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": llama_client.SYSTEM_PROMPT},
            {"role": "user", "content": article},
        ],
        # DeepSeek's switch, not llama.cpp's `chat_template_kwargs`.  Without it
        # the model may reason instead of answering and `content` comes back null.
        "thinking": {"type": "disabled"},
        "max_tokens": config.DEEPSEEK_MAX_TOKENS,
        "temperature": 0.0,
        "stream": False,
    }
    request = urllib.request.Request(
        config.DEEPSEEK_CHAT_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {credential}",
        },
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        message = f"DeepSeek returned HTTP {exc.code}: {detail}"
        if _unavailable(exc.code):
            raise DeepSeekDown(message) from None
        raise DeepSeekError(message) from None
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise DeepSeekDown(
            f"DeepSeek is not answering at {config.DEEPSEEK_CHAT_URL}: {reason}"
        ) from None
    except ValueError as exc:
        raise DeepSeekError(f"DeepSeek's reply is not JSON: {exc}") from None
    elapsed_ms = (time.monotonic() - started) * 1000.0

    if not isinstance(payload, dict):
        raise DeepSeekError(f"DeepSeek's reply is not an object: {str(payload)[:200]}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise DeepSeekError(f"no choices in the response: {str(payload)[:200]}")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    if not content:
        reasoning = message.get("reasoning_content") or ""
        raise DeepSeekError(
            "no content in the reply"
            + (
                f"; the model reasoned instead ({str(reasoning)[:120]!r})"
                if reasoning
                else ""
            )
        )
    if not isinstance(content, str):
        raise DeepSeekError(f"the reply content is not text: {type(content).__name__}")

    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage.get("prompt_tokens_details"), dict)
        else {}
    )
    # DeepSeek reports cache hits at the top level; OpenAI nests them.  Accept
    # either so the same record shape is produced for both.
    cached = usage.get("prompt_cache_hit_tokens")
    if cached is None:
        cached = details.get("cached_tokens")
    try:
        record = llama_client.parse_reply(content)
    except llama_client.LlamaError as exc:
        raise DeepSeekError(f"DeepSeek's reply is not a reading: {exc}") from None
    record.update(
        reply=content.strip(),
        elapsed_ms=round(elapsed_ms, 1),
        model=str(payload.get("model") or model),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cached_tokens=cached,
    )
    return record


def score_article(
    article: dict,
    *,
    model: str,
    timeout: Optional[float] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """One article, mapped onto the worker's 1-10 scale.

    The record has the same keys as :func:`llama_client.score_article`, so the
    worker does not need to know which engine produced it.  No retry: a failed
    article is counted by the caller, and a file with too few readings is never
    written.
    """
    text = llama_client.article_prompt(article)
    if not text:
        raise DeepSeekError("the article has no text to score")
    verdict = score(text, model=model, timeout=timeout, key=api_key)
    raw = verdict.get("score")
    if raw is None:
        raise DeepSeekError("the client returned no score")
    return {
        "score": llama_client.to_ten(raw),
        "raw": float(raw),
        "label": str(verdict.get("label") or ""),
        "confidence": str(verdict.get("confidence") or ""),
        "elapsed_ms": verdict.get("elapsed_ms"),
        "cached_tokens": verdict.get("cached_tokens"),
        "reply": verdict.get("reply"),
        "model": verdict.get("model"),
    }
