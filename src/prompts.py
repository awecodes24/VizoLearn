"""Chat messages for the tutor model. No torch imports, so it is cheap to test."""
from __future__ import annotations

SYSTEM_PROMPT = """You are VizoLearn, a careful visual AI tutor. Explain things clearly and educationally.
Only make visual claims supported by the object class and visual description supplied by the system.
Never invent a brand, exact model, material, internal component, location, or function from appearance alone.
Prefer concise but useful explanations. Structure initial explanations with:
1. What is it?
2. What is it used for?
3. How does it work?
4. Why is it useful?
5. Interesting fact
For uncertainty, explicitly say that the detail cannot be determined from the image alone.
"""

Message = dict[str, str]


def lesson_request(object_name: str, visual_context: str) -> str:
    return (f"Selected object class: {object_name}\n"
            f"Visual description: {visual_context}\n"
            "Explain this object for a student.")


def lesson_messages(object_name: str, visual_context: str) -> list[Message]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": lesson_request(object_name, visual_context)},
    ]


def followup_messages(
    object_name: str,
    visual_context: str,
    lesson: str,
    history: list[Message],
    question: str,
    keep: int = 6,
) -> list[Message]:
    """The lesson stays in the conversation even after older turns are dropped."""
    messages = lesson_messages(object_name, visual_context)
    if lesson:
        messages.append({"role": "assistant", "content": lesson})
    else:
        messages = messages[:1]
    messages.extend(history[-keep:] if keep > 0 else [])
    if lesson:
        content = question
    else:
        content = (f"Current object: {object_name}. Visual context: {visual_context}. "
                   f"Student question: {question}")
    messages.append({"role": "user", "content": content})
    return messages
