"""Browser-side voice: read answers aloud and ask follow-ups by microphone."""
from __future__ import annotations

import re
from dataclasses import dataclass

import streamlit as st


@dataclass
class VoiceResult:
    """Result from the interactive follow-up controls."""

    question: str = ""


def speech_text(text: str) -> str:
    """Strip Markdown symbols so the browser does not read them out."""
    text = re.sub(r"(?m)^\s*(#{1,6}|>)\s*", "", text or "")
    text = re.sub(r"[*`]+|__", "", text)
    return re.sub(r"\s+", " ", text).strip()


# Components v2 run in the page itself (not an iframe), so a click anywhere in
# the app is enough for the browser to allow reading aloud automatically.
_SPEECH = st.components.v2.component(
    "vizolearn_speech",
    html="""
    <div class="bar">
      <button type="button" class="play">Read aloud</button>
      <button type="button" class="pause">Pause</button>
      <button type="button" class="stop">Stop</button>
      <select aria-label="Speech voice"></select>
      <span class="status" role="status">Ready</span>
    </div>
    """,
    css="""
    .bar { display:flex; align-items:center; gap:7px; flex-wrap:wrap; font-family:var(--st-font); }
    button, select { border:1px solid #d9def0; background:#f7f8ff; color:#26314a; border-radius:10px;
      padding:7px 10px; font-size:13px; font-weight:700; cursor:pointer; }
    button:hover, select:hover { background:#eef0ff; border-color:#bfc5f3; }
    .play { background:#5b5ce2; border-color:#5b5ce2; color:#fff; }
    .play:hover { background:#4647bd; }
    select { max-width:240px; font-weight:600; }
    .status { color:#667085; font-size:12px; }
    """,
    js="""
    export default function ({ parentElement, data }) {
      const $ = (s) => parentElement.querySelector(s);
      const play = $('.play'), pause = $('.pause'), stop = $('.stop');
      const select = $('select'), status = $('.status');
      const synth = window.speechSynthesis;
      if (!synth) {
        status.textContent = 'This browser cannot read aloud';
        play.disabled = pause.disabled = stop.disabled = true;
        return;
      }
      const voices = () => {
        const all = synth.getVoices();
        const english = all.filter((v) => v.lang.toLowerCase().startsWith('en'));
        return [...english, ...all.filter((v) => !english.includes(v))].slice(0, 30);
      };
      const fill = () => {
        const chosen = window.vizolearnVoice || '';
        select.replaceChildren(...voices().map(
          (v) => new Option(`${v.name} (${v.lang})`, v.name, false, v.name === chosen)));
      };
      fill();
      synth.addEventListener('voiceschanged', fill, { once: true });
      select.onchange = () => { window.vizolearnVoice = select.value; };

      // Chrome can cut off a very long utterance, so queue one per sentence.
      const sentences = data.text.match(/[^.!?]+[.!?]*\\s*/g) || [data.text];
      const speak = () => {
        synth.cancel();
        const voice = voices().find((v) => v.name === select.value);
        window.vizolearnQueue = sentences.map((sentence, i) => {
          const u = new SpeechSynthesisUtterance(sentence);
          if (voice) u.voice = voice;
          u.rate = 0.96;
          if (i === 0) u.onstart = () => { status.textContent = 'Speaking'; };
          if (i === sentences.length - 1) u.onend = () => { status.textContent = 'Finished'; };
          synth.speak(u);
          return u;
        });
      };
      play.onclick = speak;
      pause.onclick = () => {
        if (synth.paused) { synth.resume(); status.textContent = 'Speaking'; }
        else if (synth.speaking) { synth.pause(); status.textContent = 'Paused'; }
      };
      stop.onclick = () => { synth.cancel(); status.textContent = 'Stopped'; };

      // Read each new answer once, however often Streamlit reruns.
      window.vizolearnSpoken = window.vizolearnSpoken || new Set();
      if (data.autoplay && !window.vizolearnSpoken.has(data.id)) {
        window.vizolearnSpoken.add(data.id);
        speak();
      }
    }
    """,
)

# Interim words are painted in the browser only. Nothing is sent to Python until
# the final transcript, so speaking does not rerun the app.
_MIC = st.components.v2.component(
    "vizolearn_mic",
    html="""
    <div class="shell">
      <button type="button" class="mic" aria-label="Ask by voice">
        <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor"
             stroke-width="1.6" stroke-linecap="round" aria-hidden="true">
          <rect x="8.5" y="2.5" width="7" height="13" rx="3.5" fill="currentColor"/>
          <path d="M18.5 12a6.5 6.5 0 0 1-13 0M12 18.5v3M8.5 21.5h7"/>
        </svg>
      </button>
      <div>
        <div class="heard idle" aria-live="polite">Tap to ask a question</div>
        <div class="note"></div>
      </div>
    </div>
    """,
    css="""
    .shell { display:flex; align-items:center; gap:14px; padding:14px 16px; border-radius:18px;
      border:1px solid var(--st-border-color); background:var(--st-secondary-background-color);
      font-family:var(--st-font); color:var(--st-text-color); }
    .mic { width:44px; height:44px; flex:0 0 auto; border-radius:50%; display:flex;
      align-items:center; justify-content:center; cursor:pointer; background:transparent;
      border:1.5px solid #5b5ce2; color:#5b5ce2; }
    .mic:hover { background:rgba(91,92,226,.1); }
    .mic.listening { background:#dc2626; border-color:#dc2626; color:#fff; }
    .heard { font-size:.95rem; line-height:1.55; overflow-wrap:anywhere; }
    .idle { opacity:.55; }
    .note { font-size:.76rem; opacity:.65; }
    """,
    js="""
    export default function ({ parentElement, setTriggerValue }) {
      const mic = parentElement.querySelector('.mic');
      const heard = parentElement.querySelector('.heard');
      const note = parentElement.querySelector('.note');
      const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      let recognition = null;
      let listening = false;
      let finalText = '';

      const paint = (value) => {
        heard.textContent = value || 'Tap to ask a question';
        heard.classList.toggle('idle', !value);
      };
      const setListening = (on) => {
        listening = on;
        mic.classList.toggle('listening', on);
        mic.setAttribute('aria-label', on ? 'Stop' : 'Ask by voice');
      };

      const start = () => {
        if (!Recognition) {
          note.textContent = 'Voice is not supported here. Try Chrome or Edge, or type below.';
          return;
        }
        window.speechSynthesis?.cancel();  // do not transcribe the app's own voice
        finalText = '';
        note.textContent = '';
        paint('');
        recognition = new Recognition();
        recognition.lang = 'en-US';
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.onresult = (event) => {
          let interim = '';
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const text = event.results[i][0].transcript;
            if (event.results[i].isFinal) finalText += text + ' ';
            else interim += text;
          }
          paint(`${finalText}${interim}`.replace(/\\s+/g, ' ').trim());
        };
        recognition.onerror = (event) => {
          setListening(false);
          if (event.error === 'no-speech') note.textContent = 'Nothing heard. Tap to try again.';
          else if (event.error === 'not-allowed' || event.error === 'service-not-allowed')
            note.textContent = 'Microphone access is blocked. Allow it and try again.';
          else note.textContent = 'Voice input failed. Tap to try again, or type below.';
        };
        recognition.onend = () => {
          setListening(false);
          const result = finalText.replace(/\\s+/g, ' ').trim();
          if (result) setTriggerValue('question_ready', result);
        };
        recognition.start();
        setListening(true);
      };

      mic.onclick = () => (listening ? recognition?.stop() : start());
      return () => recognition?.abort?.();
    }
    """,
)


def answer_voice_controls(
    text: str,
    key: str,
    answer_id: str,
    autoplay: bool = False,
    show_question: bool = True,
    placeholder: str = "Ask a follow-up question…",
) -> VoiceResult:
    """Speaker controls for one answer, plus the follow-up inputs on the last one."""
    spoken = speech_text(text)
    if spoken:
        _SPEECH(key=f"{key}-speech", data={"text": spoken, "id": answer_id, "autoplay": autoplay})

    if not show_question:
        return VoiceResult()

    st.markdown("<div class='vz-follow-label'>Ask a follow-up question</div>", unsafe_allow_html=True)
    live = _MIC(key=f"{key}-mic", on_question_ready_change=lambda: None)
    question = str((live or {}).get("question_ready") or "").strip()
    if question:
        return VoiceResult(question=question)

    # A form submits on Enter or the button, not when the box merely loses focus.
    with st.form(f"{key}-typed", clear_on_submit=True, border=False):
        box, button = st.columns([5, 1])
        typed = box.text_input(
            "Or type your question",
            key=f"{key}-typed-question",
            placeholder=placeholder,
            label_visibility="collapsed",
        )
        sent = button.form_submit_button("Ask", width="stretch")
    if sent and typed.strip():
        return VoiceResult(question=typed.strip())
    return VoiceResult()
