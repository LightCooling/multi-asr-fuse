#!/usr/bin/env python3
"""Small native Ollama client with readiness polling, streaming chat, and retry handling."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    """Base class for Ollama failures."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "",
        stage: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.stage = stage
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "message": str(self),
            "kind": self.kind,
            "stage": self.stage,
            "details": self.details,
        }


class OllamaRetryableError(OllamaError):
    """Temporary Ollama failure that should be retried later."""


class OllamaPermanentError(OllamaError):
    """Permanent Ollama failure that should not be retried automatically."""


@dataclass(frozen=True)
class OllamaClientConfig:
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    model: str = ""
    request_timeout_sec: float = 60.0
    ready_timeout_sec: float = 180.0
    retry_count: int = 3
    retry_delay_sec: float = 5.0


@dataclass(frozen=True)
class OllamaChatResponse:
    model: str
    content: str
    thinking: str
    raw_response: dict[str, Any]
    elapsed_sec: float
    attempts: int
    transport_errors: list[dict[str, Any]]
    done: bool
    done_reason: str
    eval_count: int | None
    prompt_eval_count: int | None
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_duration_ns: int | None
    eval_duration_ns: int | None
    stream_aborted: bool = False
    stream_abort_reason: str = ""


def normalize_base_url(base_url: str | None) -> str:
    if not base_url:
        return DEFAULT_OLLAMA_BASE_URL
    return base_url.rstrip("/")


class OllamaClient:
    def __init__(self, config: OllamaClientConfig) -> None:
        self.config = OllamaClientConfig(
            base_url=normalize_base_url(config.base_url),
            model=config.model.strip(),
            request_timeout_sec=config.request_timeout_sec,
            ready_timeout_sec=config.ready_timeout_sec,
            retry_count=max(1, int(config.retry_count)),
            retry_delay_sec=max(0.0, float(config.retry_delay_sec)),
        )

    def _build_request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
    ) -> urllib.request.Request:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        return urllib.request.Request(
            f"{self.config.base_url}{path}",
            data=body,
            headers=headers,
            method=method,
        )

    def _open_request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
    ):
        request = self._build_request(method, path, payload=payload)
        try:
            return urllib.request.urlopen(
                request,
                timeout=timeout_sec or self.config.request_timeout_sec,
            )
        except urllib.error.HTTPError as exc:
            response_body = exc.read().decode("utf-8", errors="replace").strip()
            details = f"HTTP {exc.code}"
            if response_body:
                details += f": {response_body}"
            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise OllamaPermanentError(
                    details,
                    kind=f"http_{exc.code}",
                    stage="request",
                    details={
                        "http_status": exc.code,
                        "method": method,
                        "path": path,
                        "response_body": response_body[:4000],
                    },
                ) from exc
            raise OllamaRetryableError(
                details,
                kind=f"http_{exc.code}",
                stage="request",
                details={
                    "http_status": exc.code,
                    "method": method,
                    "path": path,
                    "response_body": response_body[:4000],
                },
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            if isinstance(exc, (socket.timeout, TimeoutError)):
                kind = "request_timeout"
            elif isinstance(exc, urllib.error.URLError) and isinstance(
                getattr(exc, "reason", None),
                TimeoutError,
            ):
                kind = "request_timeout"
            else:
                kind = "network_error"
            raise OllamaRetryableError(
                f"{type(exc).__name__}: {exc}",
                kind=kind,
                stage="request",
                details={
                    "method": method,
                    "path": path,
                    "reason": repr(getattr(exc, "reason", exc)),
                },
            ) from exc

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        with self._open_request(method, path, payload=payload, timeout_sec=timeout_sec) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
        if not raw_body.strip():
            return {}
        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise OllamaPermanentError(
                f"Ollama returned non-JSON response for {path}: {raw_body[:400]}"
            ) from exc
        if not isinstance(parsed, dict):
            raise OllamaPermanentError(
                f"Ollama returned unexpected payload type for {path}: {type(parsed).__name__}"
            )
        return parsed

    def wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.config.ready_timeout_sec
        last_error = "unknown readiness failure"
        last_error_payload: dict[str, Any] = {"message": last_error}
        while time.monotonic() < deadline:
            try:
                self._request("GET", "/api/tags", timeout_sec=5.0)
                return
            except OllamaPermanentError as exc:
                last_error = str(exc)
                last_error_payload = exc.to_dict()
            except OllamaRetryableError as exc:
                last_error = str(exc)
                last_error_payload = exc.to_dict()
            time.sleep(1.0)
        raise OllamaRetryableError(
            "Timed out waiting for Ollama readiness "
            f"after {self.config.ready_timeout_sec:.1f}s. Last error: {last_error}",
            kind="readiness_timeout",
            stage="readiness",
            details={
                "ready_timeout_sec": self.config.ready_timeout_sec,
                "last_error": last_error_payload,
            },
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        format: str | dict[str, Any] | None = None,
        keep_alive: str | None = None,
        options: dict[str, Any] | None = None,
        think: bool | str | None = None,
        stream_observer: Callable[[str, str, str, str], str | None] | None = None,
    ) -> OllamaChatResponse:
        if not self.config.model:
            raise OllamaPermanentError("Ollama model is not configured.")

        started_at = time.perf_counter()
        last_error: Exception | None = None
        transport_errors: list[dict[str, Any]] = []
        self.wait_until_ready()
        for attempt in range(1, self.config.retry_count + 1):
            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "stream": True,
                "options": {"temperature": 0, **(options or {})},
            }
            if format is not None:
                payload["format"] = format
            if keep_alive is not None:
                payload["keep_alive"] = keep_alive
            if think is not None:
                payload["think"] = think

            try:
                with self._open_request("POST", "/api/chat", payload=payload) as response_stream:
                    content = ""
                    thinking = ""
                    final_chunk: dict[str, Any] | None = None
                    stream_aborted = False
                    stream_abort_reason = ""
                    chunk_count = 0

                    while True:
                        raw_line = response_stream.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise OllamaPermanentError(
                                f"Ollama returned non-JSON stream chunk for /api/chat: {line[:400]}"
                            ) from exc
                        if not isinstance(chunk, dict):
                            raise OllamaPermanentError(
                                "Ollama returned unexpected stream chunk type for /api/chat: "
                                f"{type(chunk).__name__}"
                            )
                        chunk_count += 1

                        message = chunk.get("message", {})
                        if message is None:
                            message = {}
                        if not isinstance(message, dict):
                            raise OllamaPermanentError(
                                "Ollama chat stream chunk does not contain a message object."
                            )
                        content_delta = message.get("content", "")
                        thinking_delta = message.get("thinking", "")
                        if content_delta is None:
                            content_delta = ""
                        if thinking_delta is None:
                            thinking_delta = ""
                        if not isinstance(content_delta, str):
                            raise OllamaPermanentError(
                                "Ollama chat stream chunk does not contain string message content."
                            )
                        if not isinstance(thinking_delta, str):
                            raise OllamaPermanentError(
                                "Ollama chat stream chunk does not contain string message thinking."
                            )

                        if content_delta:
                            content += content_delta
                        if thinking_delta:
                            thinking += thinking_delta

                        if stream_observer is not None:
                            abort_reason = stream_observer(
                                content_delta,
                                thinking_delta,
                                content,
                                thinking,
                            )
                            if abort_reason:
                                stream_aborted = True
                                stream_abort_reason = str(abort_reason)
                                break

                        if bool(chunk.get("done", False)):
                            final_chunk = chunk
                            break

                    elapsed_sec = round(time.perf_counter() - started_at, 3)

                    if stream_aborted:
                        raw_response = {
                            "model": self.config.model,
                            "message": {
                                "role": "assistant",
                                "content": content.strip(),
                                "thinking": thinking.strip(),
                            },
                            "done": False,
                            "done_reason": "stream_abort",
                            "stream_aborted": True,
                            "stream_abort_reason": stream_abort_reason,
                        }
                        return OllamaChatResponse(
                            model=self.config.model,
                            content=content.strip(),
                            thinking=thinking.strip(),
                            raw_response=raw_response,
                            elapsed_sec=elapsed_sec,
                            attempts=attempt,
                            transport_errors=list(transport_errors),
                            done=False,
                            done_reason="stream_abort",
                            eval_count=None,
                            prompt_eval_count=None,
                            total_duration_ns=None,
                            load_duration_ns=None,
                            prompt_eval_duration_ns=None,
                            eval_duration_ns=None,
                            stream_aborted=True,
                            stream_abort_reason=stream_abort_reason,
                        )

                    if final_chunk is None:
                        raise OllamaRetryableError(
                            "Ollama stream ended before a final done chunk was received.",
                            kind="stream_incomplete",
                            stage="request",
                            details={
                                "method": "POST",
                                "path": "/api/chat",
                                "chunk_count": chunk_count,
                            },
                        )

                    raw_response = dict(final_chunk)
                    raw_response["message"] = {
                        "role": "assistant",
                        "content": content.strip(),
                        "thinking": thinking.strip(),
                    }
                    return OllamaChatResponse(
                        model=str(final_chunk.get("model", self.config.model)),
                        content=content.strip(),
                        thinking=thinking.strip(),
                        raw_response=raw_response,
                        elapsed_sec=elapsed_sec,
                        attempts=attempt,
                        transport_errors=list(transport_errors),
                        done=bool(final_chunk.get("done", False)),
                        done_reason=str(final_chunk.get("done_reason", "") or ""),
                        eval_count=final_chunk.get("eval_count"),
                        prompt_eval_count=final_chunk.get("prompt_eval_count"),
                        total_duration_ns=final_chunk.get("total_duration"),
                        load_duration_ns=final_chunk.get("load_duration"),
                        prompt_eval_duration_ns=final_chunk.get("prompt_eval_duration"),
                        eval_duration_ns=final_chunk.get("eval_duration"),
                        stream_aborted=False,
                        stream_abort_reason="",
                    )
            except OllamaPermanentError:
                raise
            except OllamaRetryableError as exc:
                last_error = exc
                transport_errors.append(exc.to_dict())
                if attempt >= self.config.retry_count:
                    break
                time.sleep(self.config.retry_delay_sec)
                self.wait_until_ready()

        last_error_payload: dict[str, Any] = {"message": str(last_error or "")}
        if isinstance(last_error, OllamaError):
            last_error_payload = last_error.to_dict()
        raise OllamaRetryableError(
            "Ollama chat failed after "
            f"{self.config.retry_count} attempt(s): {last_error}",
            kind="chat_retries_exhausted",
            stage="chat",
            details={
                "retry_count": self.config.retry_count,
                "retry_delay_sec": self.config.retry_delay_sec,
                "attempt_errors": transport_errors,
                "last_error": last_error_payload,
            },
        )

    def unload_model(self) -> dict[str, Any]:
        if not self.config.model:
            return {}
        self.wait_until_ready()
        return self._request(
            "POST",
            "/api/generate",
            payload={
                "model": self.config.model,
                "keep_alive": 0,
                "stream": False,
            },
            timeout_sec=max(5.0, min(self.config.request_timeout_sec, 30.0)),
        )
