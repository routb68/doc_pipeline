"""Hosted vision-capable multimodal API backend.

Provider is a configuration choice (``anthropic`` or ``openai``) rather than a code change, so
that multiple hosted models can be compared against the same manifest via
eval/compare_backends.py. Both providers are forced to temperature=0.0 and share the exact
prompt defined in prompt.py. API keys are read from environment variables only -- never
hardcoded -- and the client is constructed lazily so that importing this module never requires
network access or a configured key.

Unlike the local GPU backend (see local_backend.py), a hosted API call is I/O-bound, not
compute-bound: the lever for throughput is concurrent requests, not batching into one call.
`classify_batch` fires up to `max_concurrency` requests at once via a thread pool, which is safe
here specifically because each request is independent and stateless (no shared mutable client
state is written to). ``max_tokens`` is capped at 128 for the same reason as the local backend:
the mandated response is a short, single-line JSON object.
"""

from __future__ import annotations

import base64
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal, Optional

import cv2
import numpy as np

from docquality.llm_backends.base import LLMOutputError, parse_llm_json
from docquality.llm_backends.prompt import PROMPT_TEMPLATE
from docquality.schema import LLMResult

Provider = Literal["anthropic", "openai"]

_DEFAULT_MODELS = {
    "anthropic": "claude-3-5-haiku-latest",
    "openai": "gpt-4o-mini",
}
_DEFAULT_MAX_TOKENS = 128
_DEFAULT_MAX_CONCURRENCY = 8


def _encode_png(image: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("failed to encode image as PNG for the hosted API request")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


class ApiBackend:
    def __init__(
        self,
        provider: Provider = "anthropic",
        model: Optional[str] = None,
        max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
    ) -> None:
        if provider not in _DEFAULT_MODELS:
            raise ValueError(f"unknown provider: {provider!r} (expected 'anthropic' or 'openai')")
        self.provider: Provider = provider
        self.name = f"api:{provider}"
        self._model = model or _DEFAULT_MODELS[provider]
        self._max_concurrency = max_concurrency
        self._client = None  # constructed lazily on first classify() call

    def _ensure_client(self):
        if self._client is not None:
            return self._client

        if self.provider == "anthropic":
            import anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set; required for the api:anthropic backend"
                )
            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            import openai

            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set; required for the api:openai backend")
            self._client = openai.OpenAI(api_key=api_key)

        return self._client

    def classify(self, image: np.ndarray) -> LLMResult:
        client = self._ensure_client()
        image_b64 = _encode_png(image)

        if self.provider == "anthropic":
            response = client.messages.create(
                model=self._model,
                max_tokens=_DEFAULT_MAX_TOKENS,
                temperature=0.0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": image_b64,
                                },
                            },
                            {"type": "text", "text": PROMPT_TEMPLATE},
                        ],
                    }
                ],
            )
            raw_text = response.content[0].text
        else:
            response = client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                max_tokens=_DEFAULT_MAX_TOKENS,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT_TEMPLATE},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
            )
            raw_text = response.choices[0].message.content

        return parse_llm_json(raw_text)

    def classify_batch(self, images: List[np.ndarray]) -> List[Optional[LLMResult]]:
        """Classifies a batch of images via concurrent requests (bounded by `max_concurrency`).

        `eval/run_validation.py` prefers this over looping `classify()` whenever a backend
        exposes it. Order is preserved: result[i] corresponds to images[i]. A ``None`` entry
        means that specific request raised `LLMOutputError` (isolated per-item via the inner
        try/except -- `ThreadPoolExecutor.map` would otherwise re-raise the first worker's
        exception when the result list is materialized, discarding every other image's result).
        """

        def _classify_or_none(image: np.ndarray) -> Optional[LLMResult]:
            try:
                return self.classify(image)
            except LLMOutputError:
                return None

        with ThreadPoolExecutor(max_workers=self._max_concurrency) as executor:
            return list(executor.map(_classify_or_none, images))
