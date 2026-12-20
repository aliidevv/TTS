from __future__ import annotations

import gc
import os
import re
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import streamlit as st
import torch


MODEL_ID = "k2-fsa/OmniVoice"
SAMPLE_RATE = 24_000
MAX_CHARACTERS = 30_000
CHUNK_SIZE = 500
CHUNK_PAUSE_SECONDS = 0.12
SUPPORTED_AUDIO_TYPES = ["wav", "mp3", "flac", "ogg"]

st.set_page_config(
    page_title="OmniVoice Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp {
        background:
          radial-gradient(circle at 12% 0%, rgba(72, 91, 150, .20), transparent 34rem),
          radial-gradient(circle at 92% 8%, rgba(20, 145, 130, .12), transparent 28rem),
          var(--background-color);
      }
      .block-container { max-width: 1060px; padding-top: 2.2rem; padding-bottom: 3rem; }
      .hero-kicker {
        color: #91a7ff; font-size: .78rem; font-weight: 750;
        letter-spacing: .16em; text-transform: uppercase; margin-bottom: .5rem;
      }
      .hero-title { font-size: clamp(2.25rem, 5vw, 3.6rem); font-weight: 800;
        letter-spacing: -.055em; line-height: 1.02; margin: 0; }
      .hero-copy { color: #a7afc0; font-size: 1.02rem; margin-top: .8rem; max-width: 44rem; }
      .section-label { color: #aeb8cb; font-size: .78rem; font-weight: 700;
        letter-spacing: .12em; text-transform: uppercase; }
      div[data-testid="stTextArea"] textarea { min-height: 220px; }
      div[data-testid="stButton"] button[kind="primary"] {
        border: 0; border-radius: 12px; font-weight: 750; min-height: 3rem;
        background: linear-gradient(100deg, #728bff, #4a68eb);
      }
      div[data-testid="stDownloadButton"] button { border-radius: 10px; font-weight: 650; }
      .small-muted { color: #8993a7; font-size: .86rem; }
      div[data-testid="stMetric"] {
        background: rgba(128, 145, 180, .08); border: 1px solid rgba(150, 165, 195, .13);
        padding: .85rem 1rem; border-radius: 14px;
      }
      hr { border-color: rgba(150, 165, 195, .16); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-kicker">Text to speech · Voice design · Voice cloning</div>
    <h1 class="hero-title">OmniVoice Studio</h1>
    <p class="hero-copy">Turn your script into clear, natural-sounding speech with the 0.6B OmniVoice model.
    Design a voice from attributes or clone one from a short reference clip.</p>
    """,
    unsafe_allow_html=True,
)

if not torch.cuda.is_available():
    st.warning(
        "CPU mode detected. OmniVoice will load in float32 on the CPU. The 0.6B model can be "
        "slow and may exceed the RAM available on small hosting instances. A CUDA GPU is strongly recommended."
    )
else:
    st.success("CUDA GPU detected. OmniVoice will attempt to load on cuda:0 using float16.")


@st.cache_resource(show_spinner=False)
def load_model() -> tuple[Any, str, str | None]:
    """Load OmniVoice once, preferring CUDA and falling back to CPU if needed."""
    from omnivoice import OmniVoice

    if torch.cuda.is_available():
        try:
            model = OmniVoice.from_pretrained(
                MODEL_ID,
                device_map="cuda:0",
                dtype=torch.float16,
            )
            return model, "cuda:0", None
        except Exception as cuda_error:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()

            try:
                model = OmniVoice.from_pretrained(
                    MODEL_ID,
                    device_map="cpu",
                    dtype=torch.float32,
                )
                warning = (
                    "CUDA initialization failed, so the app fell back to CPU/float32. "
                    f"CUDA error: {type(cuda_error).__name__}: {cuda_error}"
                )
                return model, "cpu", warning
            except Exception as cpu_error:
                raise RuntimeError(
                    "OmniVoice could not be initialized on CUDA or CPU. "
                    f"CUDA error: {cuda_error}; CPU error: {cpu_error}"
                ) from cpu_error

    model = OmniVoice.from_pretrained(
        MODEL_ID,
        device_map="cpu",
        dtype=torch.float32,
    )
    return model, "cpu", None


def split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split an unusually long sentence on word boundaries where possible."""
    words = sentence.split()
    if not words:
        return []

    pieces: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(word[index : index + max_chars] for index in range(0, len(word), max_chars))
            continue

        candidate = f"{current} {word}" if current else word
        if len(candidate) > max_chars:
            if current:
                pieces.append(current)
            current = word
        else:
            current = candidate

    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: int = CHUNK_SIZE) -> list[str]:
    """Group complete sentences into ~500-character chunks, splitting long sentences safely."""
    cleaned = text.strip()
    if not cleaned:
        return []

    sentence_parts: list[str] = []
    for paragraph in re.split(r"\n\s*\n|\r\n?", cleaned):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        sentences = re.split(r"(?<=[.!?。！？])\s+", paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                sentence_parts.extend(split_long_sentence(sentence, max_chars))

    chunks: list[str] = []
    current = ""
    for sentence in sentence_parts:
        candidate = f"{current} {sentence}" if current else sentence
        if len(candidate) > max_chars:
            if current:
                chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


def extract_waveform(generated: Any) -> np.ndarray:
    """Normalize OmniVoice's first generated waveform to a finite mono float32 array."""
    if isinstance(generated, (list, tuple)):
        if not generated:
            raise ValueError("The model returned no audio segments.")
        generated = generated[0]

    if isinstance(generated, torch.Tensor):
        generated = generated.detach().cpu().numpy()

    waveform = np.asarray(generated, dtype=np.float32).squeeze()
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError(f"Unexpected audio shape from the model: {waveform.shape}")
    return np.nan_to_num(waveform, copy=False)


def combine_audio_segments(segments: list[np.ndarray]) -> np.ndarray:
    """Join segments with a short quiet gap to avoid abrupt sentence transitions."""
    if not segments:
        raise ValueError("No audio was generated.")

    silence = np.zeros(int(SAMPLE_RATE * CHUNK_PAUSE_SECONDS), dtype=np.float32)
    joined: list[np.ndarray] = []
    for index, segment in enumerate(segments):
        if index:
            joined.append(silence)
        joined.append(segment.astype(np.float32, copy=False))
    return np.concatenate(joined)


def make_wav_bytes(waveform: np.ndarray) -> bytes:
    buffer = BytesIO()
    sf.write(buffer, waveform, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def build_voice_instruction(gender: str, age: str, pitch: str, style: str) -> str:
    attributes = [gender, age, pitch]
    if style != "default":
        attributes.append(style)
    return ", ".join(attributes)


st.markdown("<div class='section-label'>01 / Your script</div>", unsafe_allow_html=True)
script_text = st.text_area(
    "Text to synthesize",
    placeholder="Paste your narration or dialogue here…",
    max_chars=MAX_CHARACTERS,
    height=230,
    help=f"Maximum length: {MAX_CHARACTERS:,} characters. Long scripts are split automatically.",
    label_visibility="collapsed",
)
character_count = len(script_text)
count_color = "#ef9b9b" if character_count >= MAX_CHARACTERS else "#98a4b8"
st.markdown(
    f"<p style='text-align:right;color:{count_color};font-size:.85rem;margin-top:-.55rem;'>"
    f"{character_count:,} / {MAX_CHARACTERS:,}</p>",
    unsafe_allow_html=True,
)

st.markdown("<div class='section-label'>02 / Choose your voice</div>", unsafe_allow_html=True)
voice_mode = st.radio(
    "Voice mode",
    ["Voice Design", "Voice Cloning"],
    horizontal=True,
    label_visibility="collapsed",
)

reference_audio = None
reference_text = ""
voice_instruction = ""

if voice_mode == "Voice Design":
    left, middle, right, extra = st.columns(4)
    with left:
        gender = st.selectbox("Gender", ["female", "male"])
    with middle:
        age = st.selectbox("Age", ["child", "teenager", "young adult", "middle-aged", "elderly"])
    with right:
        pitch = st.selectbox("Pitch", ["low pitch", "normal pitch", "high pitch"])
    with extra:
        style = st.selectbox(
            "Style / Accent",
            ["default", "whisper", "american accent", "british accent", "indian accent"],
        )
    voice_instruction = build_voice_instruction(gender, age, pitch, style)
    st.caption(f"Voice instruction: `{voice_instruction}`")
    st.caption("Voice design is most reliable for English and Chinese; results can vary by language.")
else:
    reference_audio = st.file_uploader(
        "Upload a reference voice clip",
        type=SUPPORTED_AUDIO_TYPES,
        accept_multiple_files=False,
        help="A clean 3–10 second recording is a good starting point.",
    )
    reference_text = st.text_input(
        "Reference transcript (optional)",
        placeholder="Type exactly what is spoken in the reference clip…",
        help="Leave blank to let OmniVoice use its automatic transcription path.",
    )

st.markdown("<div class='section-label'>03 / Generate</div>", unsafe_allow_html=True)
col_info, col_button = st.columns([2.2, 1])
with col_info:
    st.markdown(
        "<span class='small-muted'>Automatic sentence-aware chunking · 24 kHz WAV output</span>",
        unsafe_allow_html=True,
    )
with col_button:
    generate_clicked = st.button("Generate voice", type="primary", use_container_width=True)

if generate_clicked:
    if not script_text or not script_text.strip():
        st.error("Please enter some text before generating audio.")
    elif len(script_text) > MAX_CHARACTERS:
        st.error(f"Your script exceeds the {MAX_CHARACTERS:,}-character limit.")
    elif voice_mode == "Voice Cloning" and reference_audio is None:
        st.error("Please upload a reference audio file for Voice Cloning.")
    else:
        chunks = chunk_text(script_text)
        if not chunks:
            st.error("No usable text was found. Please check your script and try again.")
        else:
            st.session_state.pop("omnivoice_audio_bytes", None)
            temp_reference_path: str | None = None
            audio_segments: list[np.ndarray] = []
            try:
                with st.spinner("Loading OmniVoice model. The first load downloads model weights and may take a while…"):
                    model, runtime_device, load_warning = load_model()

                if runtime_device == "cpu":
                    st.warning(
                        load_warning
                        or "OmniVoice is running on CPU/float32. Generation may be slow and can run out of memory."
                    )
                else:
                    st.success("OmniVoice is ready on CUDA/float16.")

                if voice_mode == "Voice Cloning" and reference_audio is not None:
                    suffix = Path(reference_audio.name).suffix.lower() or ".wav"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
                        temporary_file.write(reference_audio.getvalue())
                        temp_reference_path = temporary_file.name

                progress_bar = st.progress(0, text=f"Processed chunk 0 of {len(chunks)}")
                for chunk_index, chunk in enumerate(chunks, start=1):
                    generation_args: dict[str, Any] = {"text": chunk}
                    if voice_mode == "Voice Design":
                        generation_args["instruct"] = voice_instruction
                    else:
                        generation_args["ref_audio"] = temp_reference_path
                        generation_args["ref_text"] = reference_text.strip() or None

                    generated = model.generate(**generation_args)
                    audio_segments.append(extract_waveform(generated))
                    progress_bar.progress(
                        chunk_index / len(chunks),
                        text=f"Processed chunk {chunk_index} of {len(chunks)}",
                    )

                final_waveform = combine_audio_segments(audio_segments)
                wav_bytes = make_wav_bytes(final_waveform)
                st.session_state["omnivoice_audio_bytes"] = wav_bytes
                st.session_state["omnivoice_chunk_count"] = len(chunks)
                st.session_state["omnivoice_runtime_device"] = runtime_device
                st.success(f"Voice generated successfully from {len(chunks)} chunk(s).")

            except Exception as error:
                st.error(
                    "Audio generation failed. Check that the model dependencies are installed and that "
                    "the machine has enough RAM/VRAM. On CPU-only hosts, this model may run out of memory."
                )
                with st.expander("Technical error details"):
                    st.code(f"{type(error).__name__}: {error}")
            finally:
                if temp_reference_path and os.path.exists(temp_reference_path):
                    try:
                        os.remove(temp_reference_path)
                    except OSError as cleanup_error:
                        st.warning(f"Could not remove the temporary reference audio: {cleanup_error}")

if st.session_state.get("omnivoice_audio_bytes"):
    st.divider()
    st.markdown("<div class='section-label'>Your generated voice</div>", unsafe_allow_html=True)
    st.audio(st.session_state["omnivoice_audio_bytes"], format="audio/wav")
    st.download_button(
        "Download Generated Voice (.wav)",
        data=st.session_state["omnivoice_audio_bytes"],
        file_name="omnivoice-generated.wav",
        mime="audio/wav",
        use_container_width=True,
    )
    st.caption(
        f"24,000 Hz · WAV · {st.session_state.get('omnivoice_chunk_count', 0)} chunk(s) · "
        f"{st.session_state.get('omnivoice_runtime_device', 'unknown')}"
    )

st.divider()
st.markdown(
    "<p class='small-muted'>Powered by <a href='https://huggingface.co/k2-fsa/OmniVoice' target='_blank'>"
    "k2-fsa/OmniVoice</a>. Only upload voice recordings you have permission to use.</p>",
    unsafe_allow_html=True,
)
