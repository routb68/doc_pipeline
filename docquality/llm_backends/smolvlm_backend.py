"""Local `SmolVLM-Instruct` (HuggingFaceTB/SmolVLM-Instruct) Vision-LLM backend.

Added as a second "similar lightweight VLM" benchmark point against the specification's named
reference model (Qwen2-VL-2B-Instruct): SmolVLM-Instruct is ~2B parameters (Idefics3
architecture, built on SmolLM2-1.7B + a SigLIP vision encoder), the same size class, a ~4.5GB
download -- chosen deliberately over larger alternatives, since Qwen2-VL-7B-Instruct's weights
alone are ~16.6GB and would leave little headroom on a 16GB-VRAM GPU.

Confirmed directly from the model card rather than assumed: unlike Qwen2-VL's message format,
where the image is embedded inline in the message content (`{"type": "image", "image": pil_img}`),
SmolVLM/Idefics3's chat template only marks *where* an image goes (`{"type": "image"}`); the
actual image objects are passed separately via the processor's `images=` argument. Uses
`AutoModelForImageTextToText`/`AutoProcessor`, both natively part of `transformers`. (The model
card's own usage snippet names the older `AutoModelForVision2Seq`, which this installed
`transformers` release has renamed to `AutoModelForImageTextToText` -- confirmed by inspecting the
installed package rather than assumed, since the snippet alone would otherwise raise
`ImportError`.)
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PIL import Image

from docquality.llm_backends.base import LLMOutputError, parse_llm_json
from docquality.llm_backends.prompt import PROMPT_TEMPLATE
from docquality.schema import LLMResult

_DEFAULT_MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"
_DEFAULT_MAX_NEW_TOKENS = 128

_CHAT_MESSAGE = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT_TEMPLATE},
        ],
    }
]


class SmolVLMBackend:
    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        max_new_tokens: int = _DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        self.model_id = model_id
        self.name = f"local:{model_id}"
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa" if device == "cuda" else "eager",
        ).to(device)
        self._model.eval()
        self._device = device

    def classify(self, image: np.ndarray) -> LLMResult:
        result = self.classify_batch([image])[0]
        if result is None:
            raise LLMOutputError("LLM output failed schema validation")
        return result

    def classify_batch(self, images: List[np.ndarray]) -> List[Optional[LLMResult]]:
        """Batches multiple conversations (one image each) into a single `generate()` call, the
        same lever used in `local_backend.py` for Qwen2-VL: one conversation's prompt per image,
        padded together, so per-call overhead is amortized across the whole batch.
        """
        self._ensure_loaded()
        import torch

        pil_images = [Image.fromarray(image[:, :, ::-1]) for image in images]  # BGR -> RGB
        prompt = self._processor.apply_chat_template(_CHAT_MESSAGE, add_generation_prompt=True)
        texts = [prompt] * len(pil_images)
        # One single-element image list per conversation -- this backend only ever asks about
        # one image per prompt, unlike SmolVLM's multi-image-per-prompt capability shown in its
        # own model card example.
        image_lists = [[pil_image] for pil_image in pil_images]

        inputs = self._processor(
            text=texts, images=image_lists, padding=True, return_tensors="pt"
        ).to(self._device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens, do_sample=False
            )

        input_length = inputs["input_ids"].shape[1]
        generated_ids_trimmed = generated_ids[:, input_length:]
        raw_texts = self._processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)

        results: List[Optional[LLMResult]] = []
        for raw_text in raw_texts:
            try:
                results.append(parse_llm_json(raw_text))
            except LLMOutputError:
                results.append(None)
        return results
