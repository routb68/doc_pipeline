"""Local `Gemma 4 E2B` (google/gemma-4-E2B-it) Vision-LLM backend.

A third independently-sourced small VLM benchmarked against the specification's named reference
model (Qwen2-VL-2B-Instruct) and the second comparison model (SmolVLM-Instruct). Confirmed
directly from the model card and by direct execution rather than assumed:

- Uses `AutoModelForMultimodalLM`/`AutoProcessor` (native `transformers`, not
  `trust_remote_code`), loaded with the model card's own recommended `dtype="auto",
  device_map="auto"`.
- Supports a native "thinking" (reasoning) mode, enabled via an `enable_thinking` flag on
  `apply_chat_template`. It is disabled here (`enable_thinking=False`): this task only needs a
  short, direct JSON answer, and thinking mode would spend tokens (and latency) on a reasoning
  trace this task doesn't use, working against the "minimize inference cost" principle applied
  throughout this project.
- `apply_chat_template(..., tokenize=True, return_dict=True, return_tensors="pt")` performs
  templating, tokenization, and image processing in a single call (unlike Qwen2-VL/SmolVLM,
  which require a separate `processor(text=..., images=...)` step after templating) and supports
  batched multi-conversation input (a list of message-lists, with `padding=True`) the same way.
- The raw decode must be parsed with `processor.parse_response(...)`, which returns
  `{"role": "assistant", "content": "..."}` -- the model's own response-formatting helper that
  strips the reasoning trace (if any) from the final answer. The `content` field is what gets
  passed to this project's own `parse_llm_json`, since it still wraps the JSON object in markdown
  code fences (```json ... ```) that the shared JSON-extraction regex already tolerates.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PIL import Image

from docquality.llm_backends.base import LLMOutputError, parse_llm_json
from docquality.llm_backends.prompt import PROMPT_TEMPLATE
from docquality.schema import LLMResult

_DEFAULT_MODEL_ID = "google/gemma-4-E2B-it"
_DEFAULT_MAX_NEW_TOKENS = 200

_CHAT_MESSAGE_TEMPLATE = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT_TEMPLATE},
        ],
    }
]


class GemmaBackend:
    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL_ID,
        max_new_tokens: int = _DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        self.model_id = model_id
        self.name = f"local:{model_id}"
        self._max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            self.model_id, dtype="auto", device_map="auto"
        )
        self._model.eval()

    def classify(self, image: np.ndarray) -> LLMResult:
        result = self.classify_batch([image])[0]
        if result is None:
            raise LLMOutputError("LLM output failed schema validation")
        return result

    def classify_batch(self, images: List[np.ndarray]) -> List[Optional[LLMResult]]:
        """Batches multiple conversations (one image each) into a single `generate()` call, the
        same lever used for Qwen2-VL in `local_backend.py`.
        """
        self._ensure_loaded()
        import torch

        pil_images = [Image.fromarray(image[:, :, ::-1]) for image in images]  # BGR -> RGB
        messages_batch = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": PROMPT_TEMPLATE},
                    ],
                }
            ]
            for pil_image in pil_images
        ]

        inputs = self._processor.apply_chat_template(
            messages_batch,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
            padding=True,
        ).to(self._model.device)

        input_length = inputs["input_ids"].shape[-1]
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens, do_sample=False
            )

        results: List[Optional[LLMResult]] = []
        for output in outputs:
            raw_text = self._processor.decode(output[input_length:], skip_special_tokens=False)
            parsed_response = self._processor.parse_response(raw_text)
            try:
                results.append(parse_llm_json(parsed_response["content"]))
            except LLMOutputError:
                results.append(None)
        return results
