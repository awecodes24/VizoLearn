from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from src import config
from src.crop import crop_detection
from src.detector import ObjectDetector
from src.explain import answer_question, explain_object
from src.frames import annotate, limit_width
from src.selection import Selection, hit_test, to_frame_point
from src.vision import describe_image
from src.voice_ui import answer_voice_controls

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "yolo11n.pt"

QUICK_QUESTIONS = {
    "How does it work?": "How does this object work? Explain it simply with an everyday example.",
    "What is it for?": "What is this object mainly used for, and when would a person use it?",
    "Fun fact": "Tell me one accurate, interesting fun fact about this object.",
    "Teach me something surprising":
        "Teach me one surprising but reliable thing about this object that a student would remember.",
}

st.set_page_config(
    page_title="VizoLearn",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
:root {
  --vz-bg: #f6f8fc;
  --vz-card: #ffffff;
  --vz-border: #e4e9f2;
  --vz-text: #142033;
  --vz-muted: #667085;
  --vz-primary: #5b5ce2;
}
.stApp { background: var(--vz-bg); }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }

.vz-brand { text-align: center; margin-bottom: 0.25rem; }
.vz-brand h1 { font-size: 2.45rem; line-height: 1.1; margin: 0; color: var(--vz-text); font-weight: 800; letter-spacing: -0.03em; }
.vz-brand p { margin: 0.45rem 0 0; color: var(--vz-muted); font-size: 1.03rem; }

.vz-section, .vz-tutor {
  background: var(--vz-card);
  border: 1px solid var(--vz-border);
  border-radius: 22px;
  padding: 1.5rem;
  box-shadow: 0 10px 30px rgba(20,32,51,.05);
  margin-top: 1.1rem;
}
.vz-section-title { font-size: 1.32rem; font-weight: 750; color: var(--vz-text); margin: 0; }
.vz-section-subtitle { margin: 0.4rem 0 0; color: var(--vz-muted); font-size: .94rem; }

.vz-camera-note { text-align:center; color:var(--vz-muted); font-size:.88rem; margin-top:.6rem; }
.vz-small-heading { margin-top:.65rem; font-weight:800; color:var(--vz-text); font-size:.9rem; }

[class*="st-key-vz-card"], .st-key-vz-selected { background: var(--vz-card); border-radius: 18px; }
.st-key-vz-selected img { max-height: 420px; object-fit: contain; }
.vz-selected-card {
  border: 1px solid #d9defe;
  background: linear-gradient(135deg, #f8f8ff, #f2f7ff);
  border-radius: 18px;
  padding: 1.2rem;
}
.vz-selected-name { font-size: 1.55rem; font-weight: 800; color: var(--vz-text); }
.vz-selected-meta { color: var(--vz-muted); font-size: .9rem; margin-top: .2rem; }

.vz-tutor-title { font-size: 1.5rem; font-weight: 800; color:var(--vz-text); }
.vz-tutor-caption { color:var(--vz-muted); margin-top:.2rem; }
.vz-lesson-label { font-size:.86rem; font-weight:800; color:var(--vz-primary); }
.vz-answer-user { color:var(--vz-primary); font-weight:750; font-size:.86rem; }
.vz-answer-tutor { color:var(--vz-text); font-weight:750; font-size:.86rem; }
.vz-follow-label { color:var(--vz-text); font-weight:750; font-size:.9rem; margin-top:.5rem; }

.vz-empty {
  text-align:center;
  padding: 1.6rem 1rem;
  margin-top: 1rem;
  color:var(--vz-muted);
  border:1px dashed #cfd6e4;
  border-radius:16px;
  background:#fbfcff;
}

.stButton > button { border-radius: 12px !important; min-height: 42px !important; font-weight: 700 !important; }
</style>

<div class="vz-brand">
  <h1>VizoLearn</h1>
  <p>Point and learn</p>
</div>
""",
    unsafe_allow_html=True,
)


class VizoVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.detector = ObjectDetector(str(MODEL_PATH))
        self.selection = Selection()
        self.latest_frame: np.ndarray | None = None  # with boxes, for the preview
        # Clean frame: crops come from this, so box labels never reach BLIP.
        self.latest_clean_frame: np.ndarray | None = None
        self.latest_detections: list[dict[str, Any]] = []
        self.detect_ms = 0.0
        self.lock = threading.Lock()
        self.last_error: str | None = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = limit_width(frame.to_ndarray(format="bgr24"), config.FRAME_MAX_WIDTH)
        try:
            started = time.perf_counter()
            detections = self.detector.detect(image)
            elapsed = (time.perf_counter() - started) * 1000
            annotated = annotate(image.copy(), detections, self.selection.track_id)
            with self.lock:
                self.latest_frame = annotated
                self.latest_clean_frame = image
                self.latest_detections = detections
                # Smoothed so the figure on screen is readable.
                self.detect_ms = elapsed if not self.detect_ms else 0.9 * self.detect_ms + 0.1 * elapsed
                self.last_error = None
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        except Exception as exc:
            with self.lock:
                self.latest_frame = image
                self.latest_clean_frame = image
                self.latest_detections = []
                self.last_error = str(exc)
            return av.VideoFrame.from_ndarray(image, format="bgr24")

    def snapshot(self):
        with self.lock:
            return (
                None if self.latest_frame is None else self.latest_frame.copy(),
                None if self.latest_clean_frame is None else self.latest_clean_frame.copy(),
                [dict(d) for d in self.latest_detections],
                self.last_error,
                self.detect_ms,
            )


# -----------------------------------------------------------------------------
# State and actions
# -----------------------------------------------------------------------------
def init_state() -> None:
    defaults = {
        "camera_on": False,
        "selected_detection": None,
        "selected_crop": None,
        "visual_context": "",
        "explanation": "",
        "explanation_id": "",
        "chat_history": [],
        "last_click_signature": None,
        "shown_snapshot": None,
        "picked": False,
        "pending_explain": False,
        "timing": "",
        "error": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def empty(message: str) -> None:
    st.markdown(f"<div class='vz-empty'>{message}</div>", unsafe_allow_html=True)


def select_detection(detection: dict[str, Any], clean_frame: np.ndarray | None) -> None:
    """Remember the chosen object and a clean crop of it for the AI pipeline."""
    crop = None if clean_frame is None else crop_detection(clean_frame, detection, padding=12)
    st.session_state.selected_detection = detection
    st.session_state.selected_crop = crop
    st.session_state.visual_context = ""
    st.session_state.explanation = ""
    st.session_state.chat_history = []
    st.session_state.timing = ""
    st.session_state.error = ""
    st.session_state.pending_explain = crop is not None and st.session_state.get("auto_explain", True)


def pick(detection: dict[str, Any], clean_frame: np.ndarray | None) -> None:
    """Button callback: runs even if the object has moved on by the next frame."""
    select_detection(detection, clean_frame)
    st.session_state.picked = True


def refresh_crop(processor: VizoVideoProcessor | None) -> None:
    """Use a newer crop of the selected object if it is still being tracked."""
    if processor is None:
        return
    _, clean_frame, detections, _, _ = processor.snapshot()
    processor.selection.select(st.session_state.selected_detection)
    current = processor.selection.current(detections)
    if current is not None and clean_frame is not None:
        st.session_state.selected_detection = current
        st.session_state.selected_crop = crop_detection(clean_frame, current, padding=12)


def explain_selected() -> None:
    selected = st.session_state.selected_detection
    with st.spinner("Looking at the object and writing the lesson…"):
        try:
            started = time.perf_counter()
            context = describe_image(st.session_state.selected_crop)
            described = time.perf_counter()
            lesson = explain_object(selected["name"], context)
            finished = time.perf_counter()
        except Exception as exc:
            st.session_state.error = f"AI analysis failed: {exc}"
        else:
            # Saved inside the spinner: a rerun request cannot drop a finished lesson.
            st.session_state.error = ""
            st.session_state.visual_context = context
            st.session_state.explanation = lesson
            st.session_state.explanation_id = new_id()
            st.session_state.chat_history = []
            st.session_state.timing = (
                f"Described in {described - started:.1f} s, explained in {finished - described:.1f} s."
            )
        st.session_state.pending_explain = False
    st.rerun()


def ask(question: str) -> None:
    """Answer a quick or follow-up question and add it to the lesson."""
    selected = st.session_state.selected_detection
    crop = st.session_state.selected_crop
    if selected is None:
        return
    with st.spinner("Thinking…"):
        try:
            if not st.session_state.visual_context and crop is not None:
                st.session_state.visual_context = describe_image(crop)
            answer = answer_question(
                selected["name"],
                st.session_state.visual_context,
                [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat_history],
                question,
                lesson=st.session_state.explanation,
            )
        except Exception as exc:
            st.session_state.error = f"I couldn't answer that right now: {exc}"
        else:
            st.session_state.error = ""
            if not st.session_state.explanation:
                st.session_state.explanation = answer
                st.session_state.explanation_id = new_id()
                st.session_state.pending_explain = False
            else:
                st.session_state.chat_history += [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer, "id": new_id()},
                ]
    st.rerun()


@st.fragment(run_every="0.8s")
def live_view(ctx) -> None:
    """Clickable preview and object buttons, refreshed without rerunning the page."""
    if st.session_state.picked:
        st.session_state.picked = False
        st.rerun()  # the whole page, so the selection appears below

    processor = ctx.video_processor if ctx.state.playing else None
    if processor is None:
        empty("Allow camera access to start the detector.")
        return

    selected = st.session_state.selected_detection
    processor.selection.select(selected)
    frame, clean_frame, detections, error, detect_ms = processor.snapshot()
    if error:
        st.warning(f"Frame-processing issue: {error}")
    if frame is None:
        empty("Preparing the camera…")
        return

    click = streamlit_image_coordinates(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        key="vizolearn-click-target",
        width="stretch",
        cursor="crosshair",
        image_format="JPEG",
        jpeg_quality=80,
    )
    shown = st.session_state.shown_snapshot
    st.session_state.shown_snapshot = (clean_frame, detections)
    if click:
        signature = (click["x"], click["y"], click.get("unix_time"))
        if signature != st.session_state.last_click_signature:
            st.session_state.last_click_signature = signature
            # Test against the frame that was on screen when the user clicked.
            seen_frame, seen = shown or (clean_frame, detections)
            x, y = to_frame_point(click, seen_frame.shape[1], seen_frame.shape[0])
            matched = hit_test(seen, x, y)
            if matched is not None:
                select_detection(matched, seen_frame)
                st.rerun()
            st.toast("Click inside a box to select that object.")

    if detections:
        st.markdown("<div class='vz-small-heading'>Detected right now</div>", unsafe_allow_html=True)
        # Ordered and keyed by track ID, so a button stays put while its object is in view.
        ordered = sorted(detections, key=lambda d: (d["track_id"] is None, d["track_id"] or 0))
        columns = st.columns(4)
        for i, detection in enumerate(ordered):
            track = detection["track_id"]
            columns[i % 4].button(
                f"🎯 {detection['name']}" + ("" if track is None else f" #{track}"),
                key=f"pick-new-{i}" if track is None else f"pick-{track}",
                on_click=pick,
                args=(detection, clean_frame),
                width="stretch",
            )
    else:
        st.info("Nothing detected yet. Move the camera a little or get closer.")

    note = f"{len(detections)} object(s) detected. Detector: {detect_ms:.0f} ms per frame."
    if selected and selected.get("track_id") is not None:
        if processor.selection.current(detections):
            note += f" Following your {selected['name']}."
        else:
            note += f" Lost sight of your {selected['name']}; select it again to follow it."
    st.markdown(f"<div class='vz-camera-note'>{note}</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Camera
# -----------------------------------------------------------------------------
init_state()

st.markdown(
    """
<div class="vz-section">
  <div class="vz-section-title">Click the object you want to learn about</div>
  <div class="vz-section-subtitle">Turn the camera on, point it at your surroundings, then click an object box or choose it from the buttons below the picture.</div>
</div>
""",
    unsafe_allow_html=True,
)

_, middle, _ = st.columns([1, 1.2, 1])
with middle:
    st.toggle("Explain as soon as I pick an object", value=True, key="auto_explain")
    st.toggle("Read new answers aloud", value=True, key="auto_read")
    if st.button(
        "Stop Camera" if st.session_state.camera_on else "Start Camera",
        type="secondary" if st.session_state.camera_on else "primary",
        width="stretch",
        key="camera_toggle_button",
    ):
        st.session_state.camera_on = not st.session_state.camera_on
        # Track IDs start again with each camera session, so stop following.
        if st.session_state.selected_detection:
            st.session_state.selected_detection = {**st.session_state.selected_detection, "track_id": None}
        st.rerun()

live_processor = None
if not st.session_state.camera_on:
    empty("<strong>Camera is off.</strong><br>Press Start Camera to begin.")
else:
    ctx = webrtc_streamer(
        key="vizolearn-camera",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={"video": {"width": 1280, "height": 720}, "audio": False},
        video_processor_factory=VizoVideoProcessor,
        desired_playing_state=True,
        async_processing=True,
    )
    live_view(ctx)
    live_processor = ctx.video_processor if ctx.state.playing else None

# -----------------------------------------------------------------------------
# Selected object
# -----------------------------------------------------------------------------
selected = st.session_state.selected_detection
crop = st.session_state.selected_crop

if selected is None:
    empty("Your selected object will appear here after you pick one in the camera.")
else:
    with st.container(border=True, key="vz-selected"):
        left, right = st.columns([1, 1.55], gap="large")
        with left:
            if crop is not None:
                st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), width="stretch")
        with right:
            st.markdown(
                f"<div class='vz-selected-card'><div class='vz-selected-name'>{selected['name']}</div>"
                f"<div class='vz-selected-meta'>Detected with {selected['confidence']:.0%} confidence</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            label = "Explain again" if st.session_state.explanation else "Analyze & Teach Me"
            if st.button(label, type="primary", width="stretch", key="analyze_button"):
                refresh_crop(live_processor)
                st.session_state.pending_explain = st.session_state.selected_crop is not None

            st.markdown("<div class='vz-small-heading'>Or jump straight into learning</div>", unsafe_allow_html=True)
            columns = st.columns(2)
            for i, (label, question) in enumerate(QUICK_QUESTIONS.items()):
                if columns[i % 2].button(label, width="stretch", key=f"quick-{i}"):
                    ask(question)

if st.session_state.pending_explain and st.session_state.selected_crop is not None:
    explain_selected()

if st.session_state.error:
    st.error(st.session_state.error)

# -----------------------------------------------------------------------------
# Tutor: the lesson, then each question and answer. Every card can be read
# aloud; only the last one has the follow-up inputs.
# -----------------------------------------------------------------------------
if st.session_state.explanation:
    st.markdown(
        """
<div class="vz-tutor">
  <div class="vz-tutor-title">Tutor Workspace</div>
  <div class="vz-tutor-caption">Listen to any answer and keep asking follow-up questions.</div>
</div>
""",
        unsafe_allow_html=True,
    )

    history = st.session_state.chat_history
    cards = [{"id": st.session_state.explanation_id, "user": None, "answer": st.session_state.explanation}]
    cards += [
        {"id": history[i + 1]["id"], "user": history[i]["content"], "answer": history[i + 1]["content"]}
        for i in range(0, len(history) - 1, 2)
    ]

    new_question = ""
    for i, card in enumerate(cards):
        is_last = i == len(cards) - 1
        is_lesson = card["user"] is None
        with st.container(border=True, key=f"vz-card-{card['id']}"):
            # st.markdown escapes raw HTML, so typed or generated text cannot inject markup.
            if is_lesson:
                st.markdown("<div class='vz-lesson-label'>Object lesson</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='vz-answer-user'>You</div>", unsafe_allow_html=True)
                st.markdown(card["user"])
                st.markdown("<div class='vz-answer-tutor'>VizoLearn</div>", unsafe_allow_html=True)
            st.markdown(card["answer"])
            if is_lesson and st.session_state.timing:
                st.caption(st.session_state.timing)
            result = answer_voice_controls(
                text=card["answer"],
                key=f"card-{card['id']}",
                answer_id=card["id"],
                autoplay=is_last and st.session_state.auto_read,
                show_question=is_last,
                placeholder="Ask a follow-up question…" if is_lesson else "Continue the conversation…",
            )
            if is_last:
                new_question = result.question

    if new_question:
        ask(new_question)
