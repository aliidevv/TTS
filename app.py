import os
import tempfile
from pathlib import Path

import streamlit as st
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

APP_NAME = "KUKU"
MODEL_REPO = "gguf/Qwen3.5-2B-GGUF"
MODEL_FILE = "qwen3.5-2b-Q4_K_M.gguf"
SYSTEM_PROMPT = """You are KUKU, a friendly, capable personal AI assistant. Speak naturally and clearly, like a thoughtful conversation partner. Be concise by default, but explain fully when useful. Avoid robotic phrasing and unnecessary disclaimers. If unsure, say so. Never claim to have performed an action you cannot perform."""

st.set_page_config(page_title="KUKU AI", page_icon="✦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#f5f5f7; --muted:#9699a5; --line:rgba(255,255,255,.09); }
.stApp { background:radial-gradient(ellipse at 50% -20%,#29233e 0%,#111217 42%,#0c0d11 100%); color:var(--ink); font-family:'DM Sans',sans-serif; }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:rgba(13,14,19,.96); border-right:1px solid var(--line); }
.block-container { max-width:1000px; padding-top:1.4rem; padding-bottom:6rem; }
.kuku-brand { font-family:Manrope,sans-serif; font-weight:800; letter-spacing:-1.5px; font-size:1.5rem; }
.kuku-brand span { color:#b9a5ff; }
.hero { text-align:center; padding:7vh 0 3vh; }
.hero h1 { font-family:Manrope,sans-serif; font-size:clamp(2.2rem,5vw,3.6rem); letter-spacing:-2px; margin:.4rem 0; }
.hero p,.muted { color:#a4a5b0; }
.orb,.call-orb { border-radius:50%; margin:0 auto; background:radial-gradient(circle at 35% 30%,#e5dcff,#9d83f2 42%,#493d76 75%,#28213f); box-shadow:0 0 55px rgba(167,139,250,.28),inset 0 2px 10px rgba(255,255,255,.5); }
.orb { width:82px;height:82px;margin-bottom:20px; }
.call-orb { width:145px;height:145px;margin:24px auto; }
div[data-testid="stChatMessage"] { background:rgba(25,26,33,.82); border:1px solid var(--line); border-radius:18px; padding:1rem; margin-bottom:.8rem; }
.stChatInput textarea { background:#171820 !important; border:1px solid rgba(255,255,255,.12) !important; border-radius:18px !important; color:#fff !important; }
.stButton button { border-radius:999px; border:1px solid var(--line); background:#1c1d26; color:#f6f4ff; }
.stButton button:hover { border-color:#a78bfa; color:white; }
.call-panel { text-align:center; padding:2rem 1rem; border:1px solid var(--line); border-radius:26px; background:linear-gradient(160deg,rgba(37,32,55,.72),rgba(18,19,25,.88)); }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state: st.session_state.messages = []
if "model" not in st.session_state: st.session_state.model = None
if "model_error" not in st.session_state: st.session_state.model_error = None
if "voice_enabled" not in st.session_state: st.session_state.voice_enabled = True

@st.cache_resource(show_spinner=False)
def load_model():
    # Downloads the GGUF automatically on first app start; Hugging Face cache
    # prevents a fresh download on ordinary Streamlit reruns.
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    return Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=max(2, min(4, os.cpu_count() or 2)),
        n_batch=128,
        verbose=False,
    )

def get_model():
    if st.session_state.model is None:
        with st.status("Downloading Qwen 3.5 2B and loading KUKU's brain…", expanded=True) as status:
            status.write("First launch downloads approximately 1.3 GB from Hugging Face.")
            try:
                st.session_state.model = load_model()
                status.update(label="KUKU is ready", state="complete", expanded=False)
            except Exception as exc:
                st.session_state.model_error = str(exc)
                status.update(label="Model could not be loaded", state="error")
                st.error(f"Model setup failed: {exc}")
                st.info("This model needs substantial RAM. On Streamlit Community Cloud, the free server may run out of memory. See README for the local-PC alternative.")
                return None
    return st.session_state.model

@st.cache_resource(show_spinner=False)
def load_tts():
    import ptts
    return ptts.TTS(lang="en")

def speak(text):
    tts = load_tts()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        tts.save(path, text[:2500])
        return Path(path).read_bytes()
    finally:
        try: os.unlink(path)
        except OSError: pass

@st.cache_resource(show_spinner="Loading speech recognition…")
def load_stt():
    from faster_whisper import WhisperModel
    return WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=2)

def transcribe(upload):
    model = load_stt()
    suffix = Path(upload.name or "voice.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(upload.getvalue())
        path = f.name
    try:
        segments, _ = model.transcribe(path, beam_size=1, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()
    finally:
        try: os.unlink(path)
        except OSError: pass

def generate(prompt):
    model = get_model()
    if model is None: return ""
    history = [{"role":"system","content":SYSTEM_PROMPT}]
    history.extend({"role":m["role"],"content":m["content"]} for m in st.session_state.messages[-12:])
    history.append({"role":"user","content":prompt})
    result = model.create_chat_completion(
        messages=history, max_tokens=400, temperature=0.7, top_p=0.9,
        stream=True
    )
    answer = ""
    for chunk in result:
        piece = chunk["choices"][0]["delta"].get("content", "")
        if piece:
            answer += piece
            yield piece

def assistant_turn(prompt, speak_reply=False):
    st.session_state.messages.append({"role":"user","content":prompt})
    with st.chat_message("user"): st.markdown(prompt)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer = ""
        try:
            for piece in generate(prompt):
                answer += piece
                placeholder.markdown(answer + "▍")
            placeholder.markdown(answer or "I couldn't generate a response.")
        except Exception as exc:
            st.error(f"Generation error: {exc}")
            return
        if answer:
            st.session_state.messages.append({"role":"assistant","content":answer})
            left, mid, right = st.columns([1,1,8])
            with left:
                if st.button("👍", key=f"up_{len(st.session_state.messages)}"): st.toast("Thanks for the feedback!")
            with mid:
                if st.button("👎", key=f"down_{len(st.session_state.messages)}"): st.toast("Feedback received.")
            if speak_reply:
                try:
                    with st.spinner("KUKU is speaking…"): audio = speak(answer)
                    st.audio(audio, format="audio/wav")
                except Exception as exc: st.warning(f"Phonon TTS couldn't start: {exc}")

with st.sidebar:
    st.markdown('<div class="kuku-brand">✦ KUKU<span>.</span></div>', unsafe_allow_html=True)
    st.caption("YOUR PERSONAL AI")
    if st.button("＋ New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.session_state.voice_enabled = st.toggle("Speak replies automatically", value=st.session_state.voice_enabled)
    st.caption("Voice engine: Phonon TTS")
    st.divider()
    st.markdown("**MODEL**")
    st.caption("Qwen 3.5 2B · Q4_K_M · Hugging Face")
    if st.button("Download / load model", use_container_width=True):
        get_model()
    st.caption("The model downloads automatically when you send your first message.")
    st.caption("First download is about 1.3 GB. The hosting server must have enough RAM.")

st.markdown('<div class="kuku-brand">✦ KUKU<span>.</span></div><div class="muted">A little more human, a little less machine.</div>', unsafe_allow_html=True)
chat_tab, call_tab = st.tabs(["Chat", "Voice call"])

with chat_tab:
    if not st.session_state.messages:
        st.markdown('<div class="hero"><div class="orb"></div><div class="muted">YOUR AI COMPANION</div><h1>What’s on your mind?</h1><p>Ask anything. Think out loud. Let’s figure it out together.</p></div>', unsafe_allow_html=True)
        cols = st.columns(3)
        starters = ["Help me plan my day", "Explain something simply", "Brainstorm a project"]
        for i, starter in enumerate(starters):
            with cols[i]:
                if st.button(starter, use_container_width=True):
                    assistant_turn(starter, st.session_state.voice_enabled)
                    st.rerun()
    else:
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    c1,c2,c3 = st.columns([1,1,8])
                    with c1:
                        if st.button("🔊", key=f"replay_{i}", help="Read this response aloud"):
                            try: st.audio(speak(msg["content"]), format="audio/wav")
                            except Exception as exc: st.warning(f"Phonon error: {exc}")
                    with c2: st.feedback("thumbs", key=f"feedback_{i}")
    prompt = st.chat_input("Message KUKU…")
    if prompt:
        assistant_turn(prompt, st.session_state.voice_enabled)
        st.rerun()

with call_tab:
    st.markdown('<div class="call-panel"><div class="muted">KUKU VOICE</div><div class="call-orb"></div><h2>Talk with KUKU</h2><p class="muted">Record a message, then KUKU will listen and reply aloud.</p></div>', unsafe_allow_html=True)
    audio_input = st.audio_input("Hold or click to record your voice")
    if audio_input is not None:
        if st.button("Transcribe and send", type="primary", use_container_width=True):
            try:
                with st.spinner("Listening…"): heard = transcribe(audio_input)
                if heard:
                    st.markdown(f"**You said:** {heard}")
                    assistant_turn(heard, speak_reply=True)
                else: st.warning("I couldn't hear any speech. Try recording again.")
            except Exception as exc:
                st.error(f"Speech recognition error: {exc}")
    st.caption("This is turn-based voice chat, not an always-listening live call. Microphone permission is requested by your browser.")
