import numpy as np
import pytest

from src import config
from src.frames import BOX_COLOUR, SELECTED_COLOUR, annotate, limit_width
from src.metrics import percentile, summarize
from src.prompts import followup_messages, lesson_messages
from src.voice_ui import speech_text

TURNS = [{"role": r, "content": f"{r}{i}"} for i in range(8) for r in ("user", "assistant")]


def test_followup_contains_the_lesson_the_student_read():
    messages = followup_messages("cup", "a red cup", "THE LESSON", [], "explain point 2")
    assert messages[2] == {"role": "assistant", "content": "THE LESSON"}
    assert messages[-1] == {"role": "user", "content": "explain point 2"}


def test_followup_keeps_the_lesson_when_old_turns_are_dropped():
    messages = followup_messages("cup", "a red cup", "THE LESSON", TURNS, "why?", keep=6)
    assert [m["content"] for m in messages[:3]][-1] == "THE LESSON"
    assert messages[3:-1] == TURNS[-6:]


def test_question_without_a_lesson_still_names_the_object():
    messages = followup_messages("cup", "a red cup", "", [], "why?")
    assert len(messages) == 2
    assert "Current object: cup" in messages[-1]["content"]


def test_lesson_prompt_has_system_and_object():
    system, user = lesson_messages("cup", "a red cup")
    assert system["role"] == "system" and "a red cup" in user["content"]


def test_speech_text_drops_markdown_symbols():
    assert speech_text("## Title\n**Bold** and `code`\n> quoted") == "Title Bold and code quoted"


def test_speech_text_keeps_ordinary_punctuation():
    assert speech_text("2 > 1, isn't it? snake_case") == "2 > 1, isn't it? snake_case"


def test_wide_frames_are_reduced_to_even_dimensions():
    small = limit_width(np.zeros((1080, 1920, 3), np.uint8), 960)
    assert small.shape[:2] == (540, 960)
    assert limit_width(np.zeros((1001, 1999, 3), np.uint8), 961).shape[0] % 2 == 0


def test_narrow_frames_are_left_alone():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert limit_width(frame, 960) is frame


def test_followed_object_is_drawn_in_its_own_colour():
    detections = [
        {"box": (10, 40, 60, 90), "name": "cup", "confidence": 0.9, "track_id": 1},
        {"box": (100, 40, 150, 90), "name": "cup", "confidence": 0.8, "track_id": 2},
    ]
    frame = annotate(np.zeros((120, 200, 3), np.uint8), detections, selected_id=2)
    assert tuple(int(v) for v in frame[90, 30]) == BOX_COLOUR
    assert tuple(int(v) for v in frame[90, 125]) == SELECTED_COLOUR


def test_percentile_and_summary():
    assert percentile([5, 1, 4, 2, 3], 95) == 5
    assert summarize([10.0, 20.0, 30.0]) == {"runs": 3, "mean": 20.0, "median": 20.0, "p95": 30.0}
    with pytest.raises(ValueError):
        percentile([], 50)


def test_flags_and_numbers_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("VIZOLEARN_X", "off")
    assert config._flag("VIZOLEARN_X") is False
    monkeypatch.setenv("VIZOLEARN_X", "")
    assert config._flag("VIZOLEARN_X") is True
    monkeypatch.setenv("VIZOLEARN_X", "0.25")
    assert config._number("VIZOLEARN_X", 0.4) == 0.25
    monkeypatch.setenv("VIZOLEARN_X", "lots")
    with pytest.raises(ValueError, match="VIZOLEARN_X"):
        config._number("VIZOLEARN_X", 0.4)
