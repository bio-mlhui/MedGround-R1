"""Shared prompt, answer parsing and pixel-space IoU for medical grounding."""

import re

QUESTION_TEMPLATE = (
    "{Question} First output the thinking process in <think> </think> tags and then output the final "
    "answer in <answer> </answer> tags. In the <think> section, generate a step-by-step reasoning process. "
    "If you identify a region of interest, append its bounding box in the format [x1, y1, x2, y2]. "
    "Output the final answer in JSON format."
)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
BOX = re.compile(r"\[\s*(\d{1,9})\s*,\s*(\d{1,9})\s*,\s*(\d{1,9})\s*,\s*(\d{1,9})\s*\]")


def completion_text(completion):
    """Accept TRL chat completions and decoded text."""
    if isinstance(completion, list):
        completion = completion[0] if completion else ""
    if isinstance(completion, dict):
        completion = completion.get("content")
    return completion if isinstance(completion, str) else ""


def extract_box(completion):
    """Read only the final answer. Intermediate boxes can appear inside <think>."""
    answer = ANSWER.search(completion_text(completion))
    match = answer and BOX.search(answer[1])
    if match:
        x1, y1, x2, y2 = map(int, match.groups())
        if x1 < x2 and y1 < y2:
            return x1, y1, x2, y2
    return None


def iou(box, target):
    if box is None:
        return 0.0
    x1, y1, x2, y2 = box
    a, b, c, d = target
    width = max(0, min(x2, c) - max(x1, a))
    height = max(0, min(y2, d) - max(y1, b))
    intersection = width * height
    union = (x2 - x1) * (y2 - y1) + (c - a) * (d - b) - intersection
    return intersection / union if union > 0 else 0.0
