"""Local ``transformers``-based Vision-LLM backend.

Model choice is a configuration decision (``model_id``), not a code change: the specification's
reference model (Qwen2-VL-2B-Instruct) and any other checkpoint in the same model family (e.g.
Qwen2-VL-7B-Instruct) can be run through this same interface for eval/compare_backends.py. Model
weights are loaded lazily on first use so that importing this module never triggers a
multi-gigabyte download.

Performance/cost levers applied here (see README.md's "Performance & Cost Optimization" section
for the full reasoning and measurements):

1. **True batched GPU generation** (`classify_batch`) -- a single `model.generate()` call over
   N images amortizes the fixed per-call overhead (attention setup, kernel launch, KV-cache
   allocation) across the whole batch, instead of paying that overhead N times. `classify()`
   remains a thin single-image wrapper for callers (e.g. the decision hierarchy) that only ever
   have one image in hand.
2. **Bounded vision-token resolution** (`min_pixels`/`max_pixels`) -- Qwen2-VL's compute cost
   scales with the number of vision tokens, which scales with input resolution. A full-resolution
   phone photo produces far more tokens than this quality-classification task needs; capping
   resolution is one of the largest available speedups for this model family.
3. **Reduced `max_new_tokens`** -- the mandated output is a short, single-line JSON object;
   generation cost scales with output length, so the default cap was lowered from a generic 256
   to 128 (comfortably above the ~40-60 tokens a real response needs, well below the point where
   a longer cap would only be paying for unused headroom).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PIL import Image

from docquality.llm_backends.base import LLMOutputError, parse_llm_json
from docquality.llm_backends.prompt import PROMPT_TEMPLATE
from docquality.schema import LLMResult

_DEFAULT_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
_DEFAULT_MAX_NEW_TOKENS = 128
# 28x28 is Qwen2-VL's vision-patch unit; these bounds keep resolution (and therefore vision-token
# count, and therefore compute) in a range appropriate for reading a single document page rather
# than a full-detail photo.
_DEFAULT_MIN_PIXELS = 256 * 28 * 28
_DEFAULT_MAX_PIXELS = 1024 * 28 * 28


class LocalBackend:
    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        max_new_tokens: int = _DEFAULT_MAX_NEW_TOKENS,
        min_pixels: int = _DEFAULT_MIN_PIXELS,
        max_pixels: int = _DEFAULT_MAX_PIXELS,
    ) -> None:
        self.model_id = model_id
        self.name = f"local:{model_id}"
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._min_pixels = min_pixels
        self._max_pixels = max_pixels
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoProcessor.from_pretrained(
            self.model_id, min_pixels=self._min_pixels, max_pixels=self._max_pixels
        )
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            # `sdpa` (PyTorch's built-in scaled-dot-product-attention kernel) is faster than the
            # eager fallback and, unlike flash-attention-2, needs no extra compiled dependency.
            attn_implementation="sdpa",
        ).to(device)
        self._model.eval()
        self._device = device

    def classify(self, image: np.ndarray) -> LLMResult:
        result = self.classify_batch([image])[0]
        if result is None:
            raise LLMOutputError("LLM output failed schema validation")
        return result

    def classify_batch(self, images: List[np.ndarray]) -> List[Optional[LLMResult]]:
        """Classifies a batch of images in a single forward/generate call.

        `eval/run_validation.py` calls this instead of `classify()` in a loop whenever a backend
        exposes it, since a single batched `generate()` call is substantially cheaper than N
        single-image calls on a GPU (the fixed per-call overhead is paid once, not N times).

        A ``None`` entry means that specific image's output failed JSON-schema validation --
        parse failures are isolated per-item so one malformed response does not discard the rest
        of an otherwise-valid batch.
        """
        self._ensure_loaded()
        import torch
        from qwen_vl_utils import process_vision_info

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

        texts = [
            self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            for messages in messages_batch
        ]
        image_inputs, video_inputs = process_vision_info(messages_batch)
        inputs = self._processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens, do_sample=False
            )

        input_length = inputs["input_ids"].shape[1]
        generated_ids_trimmed = generated_ids[:, input_length:]
        raw_texts = self._processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        results: List[Optional[LLMResult]] = []
        for raw_text in raw_texts:
            try:
                results.append(parse_llm_json(raw_text))
            except LLMOutputError:
                results.append(None)
        return results
