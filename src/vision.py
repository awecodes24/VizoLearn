from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from src import config


@lru_cache(maxsize=1)
def _load_blip():
    processor = BlipProcessor.from_pretrained(config.VISION_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(config.VISION_MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return processor, model, device


def describe_image(crop_bgr: np.ndarray) -> str:
    if crop_bgr is None or crop_bgr.size == 0:
        return "No usable object crop was available."
    if not config.ENABLE_VISION:
        return "No visual description (image model turned off)."
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    processor, model, device = _load_blip()
    inputs = processor(images=pil, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=40, num_beams=3)
    return processor.decode(output[0], skip_special_tokens=True).strip()
