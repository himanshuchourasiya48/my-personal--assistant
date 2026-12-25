"""Optional streaming chat providers. API keys are read from the process environment."""

import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

Provider = str
TokenCallback = Callable[[str], None]


class OnlineAIError(RuntimeError):
    """A provider request failed without exposing credentials in the error text."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        status_code: int | None = None,
        quota_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.quota_exhausted = quota_exhausted


def api_key_for(provider: Provider) -> str | None:
    env_name = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(provider)
    if env_name is None:
        raise ValueError(f"Unsupported online provider: {provider}")
    return os.environ.get(env_name) or None


def stream_reply(
    messages: list[dict],
    provider: Provider,
    cancel_event: threading.Event | None = None,
    on_token: TokenCallback | None = None,
) -> tuple[str, bool]:
    """Stream a chat completion from OpenAI or Gemini; never persist provider keys."""
    api_key = api_key_for(provider)
    if not api_key:
        env_name = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
        raise OnlineAIError(f"Set {env_name} in the environment to use {provider}.")

    if provider == "openai":
        request = _openai_request(messages, api_key)
        return _read_openai_stream(request, cancel_event, on_token)
    if provider == "gemini":
        request = _gemini_request(messages, api_key)
        return _read_gemini_stream(request, cancel_event, on_token)
    raise ValueError(f"Unsupported online provider: {provider}")


def stream_reply_with_fallback(
    messages: list[dict],
    provider: Provider,
    cancel_event: threading.Event | None = None,
    on_token: TokenCallback | None = None,
    on_fallback: Callable[[str, str], None] | None = None,
) -> tuple[str, bool]:
    """Use the alternate configured provider only for a quota/rate-limit failure."""
    fallback_provider = {"openai": "gemini", "gemini": "openai"}.get(provider)
    has_streamed = False

    def _track_token(token: str) -> None:
        nonlocal has_streamed
        has_streamed = True
        if on_token is not None:
            on_token(token)

    try:
        return stream_reply(
            messages,
            provider,
            cancel_event,
            _track_token,
        )
    except OnlineAIError as primary_error:
        if (
            not primary_error.quota_exhausted
            or fallback_provider is None
            or not api_key_for(fallback_provider)
            or (cancel_event is not None and cancel_event.is_set())
        ):
            raise
        if has_streamed:
            raise OnlineAIError(
                f"{provider} ran out of quota after starting a reply; "
                "the partial reply was not mixed with a fallback response.",
                provider=provider,
                status_code=primary_error.status_code,
                quota_exhausted=True,
            ) from primary_error
        if on_fallback is not None:
            on_fallback(provider, fallback_provider)
        try:
            return stream_reply(
                messages,
                fallback_provider,
                cancel_event,
                on_token,
            )
        except OnlineAIError as fallback_error:
            raise OnlineAIError(
                f"{provider} is quota-limited and fallback {fallback_provider} failed: "
                f"{fallback_error}",
                provider=fallback_provider,
                status_code=fallback_error.status_code,
                quota_exhausted=fallback_error.quota_exhausted,
            ) from fallback_error


def _openai_request(messages: list[dict], api_key: str) -> urllib.request.Request:
    payload = json.dumps({
        "model": "gpt-4o-mini",
        "messages": messages,
        "stream": True,
    }).encode("utf-8")
    return urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )


def _gemini_request(messages: list[dict], api_key: str) -> urllib.request.Request:
    system_parts = []
    contents = []
    for message in messages:
        role = message.get("role")
        text = str(message.get("content", ""))
        if role == "system":
            system_parts.append(text)
        elif role in {"user", "assistant"}:
            contents.append({
                "role": "model" if role == "assistant" else "user",
                "parts": [{"text": text}],
            })

    body = {"contents": contents}
    if system_parts:
        body["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:streamGenerateContent?alt=sse&key="
        + urllib.parse.quote(api_key, safe="")
    )
    return urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )


def _openai_content(data: dict) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    return str((choices[0].get("delta") or {}).get("content") or "")


def _gemini_content(data: dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(str(part.get("text", "")) for part in parts)


def _read_stream(
    request: urllib.request.Request,
    content_for: Callable[[dict], str],
    cancel_event: threading.Event | None,
    on_token: TokenCallback | None,
    provider: str,
) -> tuple[str, bool]:
    chunks: list[str] = []
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            for raw_line in response:
                if cancel_event is not None and cancel_event.is_set():
                    return "".join(chunks), True
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    raise OnlineAIError(
                        f"{provider} returned malformed streaming data.",
                        provider=provider,
                    ) from None
                if not isinstance(data, dict):
                    raise OnlineAIError(
                        f"{provider} returned an invalid streaming response.",
                        provider=provider,
                    )
                error = data.get("error")
                if isinstance(error, dict):
                    code = error.get("code")
                    try:
                        status_code = int(code) if code is not None else None
                    except (TypeError, ValueError):
                        status_code = None
                    detail = str(error.get("message") or error.get("status") or "unknown provider error")
                    raise OnlineAIError(
                        f"{provider} stream returned an error: {detail}",
                        provider=provider,
                        status_code=status_code,
                        quota_exhausted=_is_quota_error(status_code, detail, str(error.get("status", ""))),
                    )
                token = content_for(data)
                if token:
                    chunks.append(token)
                    if on_token is not None:
                        on_token(token)
        return "".join(chunks), False
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise OnlineAIError(
            f"{provider} returned HTTP {err.code}: {detail}",
            provider=provider,
            status_code=err.code,
            quota_exhausted=_is_quota_error(err.code, detail),
        ) from None
    except urllib.error.URLError as err:
        raise OnlineAIError(f"Could not connect to {provider}: {err.reason}") from None


def _is_quota_error(status_code: int | None, *details: str) -> bool:
    if status_code == 429:
        return True
    description = " ".join(details).casefold().replace("_", " ")
    quota_markers = (
        "quota",
        "resource exhausted",
        "rate limit",
        "too many requests",
        "billing limit",
        "limit: 0",
    )
    return (
        status_code in {None, 400, 403}
        and any(marker in description for marker in quota_markers)
    )


def _read_openai_stream(
    request: urllib.request.Request,
    cancel_event: threading.Event | None,
    on_token: TokenCallback | None,
) -> tuple[str, bool]:
    return _read_stream(request, _openai_content, cancel_event, on_token, "OpenAI")


def _read_gemini_stream(
    request: urllib.request.Request,
    cancel_event: threading.Event | None,
    on_token: TokenCallback | None,
) -> tuple[str, bool]:
    return _read_stream(request, _gemini_content, cancel_event, on_token, "Gemini")
