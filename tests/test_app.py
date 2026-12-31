"""Runs app.py with the camera off and the two models replaced by stubs."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
CUP = {"box": (0, 0, 20, 20), "name": "cup", "confidence": 0.9, "track_id": 1, "class_id": 41}


@pytest.fixture
def tutor(monkeypatch):
    calls = []
    vision = types.ModuleType("src.vision")
    vision.describe_image = lambda crop: "a red cup"
    explain = types.ModuleType("src.explain")
    explain.explain_object = lambda name, context: f"Lesson about {name}: <b>bold</b>"

    def answer_question(name, context, history, question, lesson=""):
        calls.append({"history": history, "question": question, "lesson": lesson})
        if question == "break":
            raise RuntimeError("model crashed")
        return f"answer {len(calls)}"

    explain.answer_question = answer_question
    monkeypatch.setitem(sys.modules, "src.vision", vision)
    monkeypatch.setitem(sys.modules, "src.explain", explain)

    app = AppTest.from_file(APP, default_timeout=90)
    app.session_state["selected_detection"] = dict(CUP)
    app.session_state["selected_crop"] = np.zeros((20, 20, 3), dtype=np.uint8)
    app.session_state["pending_explain"] = True
    app.run()
    assert not app.exception
    return app, calls


def ask(app, question):
    app.text_input[0].input(question)
    next(b for b in app.button if b.label == "Ask").click().run()
    assert not app.exception


def test_a_picked_object_gets_a_lesson(tutor):
    app, _ = tutor
    assert app.session_state["explanation"].startswith("Lesson about cup")
    assert app.session_state["pending_explain"] is False


def test_model_text_is_never_rendered_as_html(tutor):
    app, _ = tutor
    lesson = next(m for m in app.markdown if "Lesson about cup" in m.value)
    assert lesson.allow_html is False


def test_the_same_question_can_be_asked_twice(tutor):
    app, calls = tutor
    ask(app, "tell me more")
    ask(app, "tell me more")
    assert [c["question"] for c in calls] == ["tell me more", "tell me more"]
    assert calls[1]["lesson"].startswith("Lesson about cup")
    assert len(calls[1]["history"]) == 2


def test_a_failed_answer_is_reported_and_not_saved(tutor):
    app, _ = tutor
    ask(app, "break")
    assert "model crashed" in app.error[0].value
    assert app.session_state["chat_history"] == []


def test_quick_question_adds_a_card(tutor):
    app, _ = tutor
    next(b for b in app.button if b.label == "Fun fact").click().run()
    assert [m["role"] for m in app.session_state["chat_history"]] == ["user", "assistant"]
