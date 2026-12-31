"""Settings read from environment variables (see env.example)."""
from __future__ import annotations

import os


def _flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _number(name: str, default: float, cast=float):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return cast(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


CONF = _number("VIZOLEARN_CONF", 0.40)
IMGSZ = _number("VIZOLEARN_IMGSZ", 640, int)
FRAME_MAX_WIDTH = _number("VIZOLEARN_FRAME_MAX_WIDTH", 960, int)
ENABLE_VISION = _flag("VIZOLEARN_ENABLE_VISION")
ENABLE_LLM = _flag("VIZOLEARN_ENABLE_LLM")
VISION_MODEL = os.getenv("VIZOLEARN_VISION_MODEL") or "Salesforce/blip-image-captioning-base"
LLM_MODEL = os.getenv("VIZOLEARN_LLM_MODEL") or "Qwen/Qwen2.5-0.5B-Instruct"
