"""The Vision-LLM prompt framework, shared verbatim by every backend.

Kept in one place so that the mock, hosted-API, and local backends are guaranteed to be
evaluated against the exact same instruction -- backend comparison would be meaningless if the
prompt itself varied between them.
"""

PROMPT_TEMPLATE = """
Analyse this image upload. The input is expected to be a
white-background document layout.

Classify the image into exactly one of these categories:
  1. Clear and Readable
  2. Content of the document got cut
  3. Unclear and readable
  4. Random image

Strict Condition: If the image does not show a text document
(e.g. landscape, object, crop, or environment photo), classify
it as '4. Random image' with absolute certainty.

Output strictly in JSON matching this schema:
{
  "class_prediction": integer,
  "confidence_score": float,
  "justification": "string"
}
"""
