"""Ollama client (local, free inference) using only the standard library.

API: POST {base_url}/api/chat with ``format: "json"`` for structured output,
low temperature and a fixed seed for reproducibility.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request

from adaptive_tutor.llm.provider import LLMRequest, LLMResponse, LLMTimeoutError, LLMUnavailableError


class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout_s: float = 60.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 - local URL from config
                return json.loads(resp.read().decode("utf-8"))
        except (socket.timeout, TimeoutError) as exc:
            raise LLMTimeoutError(f"Ollama timed out after {self.timeout_s}s") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise LLMTimeoutError(f"Ollama timed out after {self.timeout_s}s") from exc
            raise LLMUnavailableError(f"Ollama not reachable at {self.base_url}: {exc.reason}") from exc
        except (ConnectionError, json.JSONDecodeError) as exc:
            raise LLMUnavailableError(f"Ollama error: {exc}") from exc

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(self.base_url + "/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=3) as resp:  # noqa: S310
                tags = json.loads(resp.read().decode("utf-8"))
            names = {m.get("name", "") for m in tags.get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except Exception:  # noqa: BLE001 - any failure means "not available"
            return False

    def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        options: dict = {"temperature": request.temperature, "num_predict": request.max_tokens}
        if request.seed is not None:
            options["seed"] = request.seed
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": request.system}, {"role": "user", "content": request.user}],
            "stream": False,
            "options": options,
        }
        if request.json_mode:
            payload["format"] = "json"
        data = self._post("/api/chat", payload)
        text = data.get("message", {}).get("content", "")
        return LLMResponse(text=text, provider=self.name, model=self.model, latency_s=time.perf_counter() - start,
                           raw={k: data.get(k) for k in ("eval_count", "prompt_eval_count", "total_duration")})
