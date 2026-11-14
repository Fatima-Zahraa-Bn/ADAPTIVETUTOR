"""LLM provider abstraction.

Providers only turn a prompt into text. They never touch learner state, the
domain graph or the policy. Two providers ship with the prototype:

* :class:`~adaptive_tutor.llm.ollama_client.OllamaProvider` - local inference (default);
* :class:`MockProvider` - deterministic, offline stand-in used by tests, the demo
  when Ollama is absent, and pipeline checks. **It is not a language model**: it
  returns the reference text supplied by the caller (or scripted outputs), so any
  "result" obtained with it measures the pipeline, not LLM quality.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Literal, Protocol

from pydantic import BaseModel, Field


class LLMError(RuntimeError):
    """Base class for provider failures."""


class LLMUnavailableError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMRequest(BaseModel):
    system: str
    user: str
    purpose: Literal["tutoring", "analysis", "baseline"] = "tutoring"
    temperature: float = 0.1
    seed: int | None = 42
    max_tokens: int = 400
    json_mode: bool = True
    # Reference data that only the MockProvider reads (real providers ignore it).
    mock_reference: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    latency_s: float
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, request: LLMRequest) -> LLMResponse: ...

    def is_available(self) -> bool: ...


class MockProvider:
    """Deterministic offline provider.

    Modes
    -----
    ``reference`` (default) - echo ``request.mock_reference`` as JSON (the caller
    supplies a reference answer, e.g. the deterministic template);
    ``malformed`` - return invalid JSON; ``timeout`` / ``unavailable`` - raise;
    ``scripted`` - return the given strings in order (cycling).
    """

    name = "mock"

    def __init__(self, mode: str = "reference", script: list[str] | None = None,
                 transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None, model: str = "mock-1") -> None:
        self.mode = mode
        self.script = script or []
        self.transform = transform
        self.model = model
        self.calls: list[LLMRequest] = []

    def is_available(self) -> bool:
        return self.mode != "unavailable"

    def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        self.calls.append(request)
        if self.mode == "timeout":
            raise LLMTimeoutError("mock timeout")
        if self.mode == "unavailable":
            raise LLMUnavailableError("mock provider unavailable")
        if self.mode == "malformed":
            text = '{"message": "unterminated'
        elif self.mode == "scripted":
            text = self.script[(len(self.calls) - 1) % len(self.script)] if self.script else ""
        else:
            ref = dict(request.mock_reference)
            if self.transform:
                ref = self.transform(ref)
            text = json.dumps(ref) if ref else json.dumps({"intent": "unclear", "equation": None})
        return LLMResponse(text=text, provider=self.name, model=self.model, latency_s=time.perf_counter() - start)


def create_provider(provider: str, model: str, base_url: str, timeout_s: float) -> LLMProvider:
    if provider == "mock":
        return MockProvider()
    if provider == "ollama":
        from adaptive_tutor.llm.ollama_client import OllamaProvider

        return OllamaProvider(model=model, base_url=base_url, timeout_s=timeout_s)
    raise ValueError(f"unknown LLM provider {provider!r}")
