from __future__ import annotations

from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import config
from src.prompts import followup_messages, lesson_messages


@lru_cache(maxsize=1)
def _load_qwen():
    tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        config.LLM_MODEL,
        dtype="auto",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    return tokenizer, model


def _generate(messages: list[dict[str, str]], max_new_tokens: int = 320) -> str:
    if not config.ENABLE_LLM:
        return "The language model is turned off (VIZOLEARN_ENABLE_LLM=0)."
    tokenizer, model = _load_qwen()
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        # Greedy decoding keeps answers repeatable for the same input.
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def explain_object(object_name: str, visual_context: str) -> str:
    return _generate(lesson_messages(object_name, visual_context))


def answer_question(
    object_name: str,
    visual_context: str,
    history: list[dict[str, str]],
    question: str,
    lesson: str = "",
) -> str:
    messages = followup_messages(object_name, visual_context, lesson, history, question)
    return _generate(messages, max_new_tokens=220)
