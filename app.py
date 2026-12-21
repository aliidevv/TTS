from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import streamlit as st
import torch
from transformers import AutoModel, AutoProcessor

from text_chunking import split_text

MODEL_ID = "Edge0/Audio8-TTS-Realistic-Air"
MAX_TEXT_CHARS = 30_000
OUTPUT_SAMPLE_RATE_FALLBACK = 44_100

st.set_page_config(
    page_title="Audio8 Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp { background: radial-gradient(ellipse at 15% 0%, #172033 0%, #0b1020 43%, #080b13 100%); }
      .block-container { max-width: 1040px; padding-top: 2.2rem; padding-bottom: 3rem; }
      .hero { padding: 1.5rem 1.6rem; border: 1px solid rgba(148,163,184,.20);
              background: linear-gradient(130deg, rgba(30,41,59,.88), rgba(15,23,42,.62));
              border-radius: 22px; margin-bottom: 1.2rem; }
      .hero-kicker { color: #93c5fd; font-size: .78rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 700; }
      .hero h1 { font-size: clamp(2rem, 5vw, 3.15rem); letter-spacing: -.045em; margin: .35rem 0 .35rem; }
      .hero p { color: #cbd5e1; margin: 0; max-width: 720px; }
      div[data-testid="stMetric"] { background: rgba(15,23,42,.56); border: 1px solid rgba(148,163,184,.16); padding: .8rem 1rem; border-radius: 14px; }
      .section-card { border: 1px solid rgba(148,163,184,.17); background: rgba(15,23,42,.48); border-radius: 18px; padding: 1rem 1.1rem; }
      .muted { color: #94a3b8; font-size: .88rem; }
      div.stButton > button[kind="primary"] { border-radius: 12px; min-height: 3rem; font-weight: 700; }
      .stDownloadButton > button { border-radius: 12px; min-height: 2.8rem; }
    </style>
    <div class="hero">
      <div class="hero-kicker">Edge0 · Audio8 Realistic Air · 0.6B</div>
      <h1>Audio8 Studio</h1>
      <p>Expressive text-to-speech with local, zero-shot voice cloning. Generate speech, audition it in your browser, and save the result as a WAV file.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def runtime_device() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        # Follow the model's recommended BF16 path when the GPU supports it.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    return torch.device("cpu"), torch.float32


@st.cache_resource(show_spinner=False)
def load_audio8() -> tuple[Any, Any, str, int]:
    """Load the official Audio8 Transformers checkpoint once per app process."""
    device, dtype = runtime_device()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        dtype=dtype,
    ).eval().to(device)
    sample_rate = int(getattr(model.config, "codec_sample_rate", OUTPUT_SAMPLE_RATE_FALLBACK))
    return processor, model, str(device), sample_rate


def convert_reference_to_wav(uploaded_file: Any, destination: Path) -> Path:
    """Use ffmpeg to normalize uploaded WAV/MP3/FLAC/OGG audio for the model processor."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg and ensure it is available on PATH, "
            "then restart the app."
        )

    source = destination.with_name("reference_upload" + Path(uploaded_file.name).suffix.lower())
    source.write_bytes(uploaded_file.getvalue())
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not destination.exists() or destination.stat().st_size == 0:
        detail = (result.stderr or "Unknown FFmpeg conversion error").strip()
        raise RuntimeError(f"Could not convert the reference recording: {detail[-1200:]}")
    return destination


def synthesize_chunk(
    text: str,
    processor: Any,
    model: Any,
    device_name: str,
    reference_path: Path | None,
    reference_text: str | None,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    seed: int,
) -> np.ndarray:
    device = torch.device(device_name)
    processor_args: dict[str, Any] = {"text": [text], "return_tensors": "pt"}
    if reference_path is not None:
        processor_args["reference_audio"] = [str(reference_path)]
        processor_args["reference_text"] = [reference_text or ""]

    inputs = processor(**processor_args)
    inputs = {name: value.to(device) for name, value in inputs.items()}
    generator = torch.Generator(device=device).manual_seed(seed)

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            generator=generator,
            return_dict_in_generate=True,
        )
        waveforms, waveform_lengths = model.decode_audio(generated.codes)

    valid_length = int(waveform_lengths[0])
    audio = waveforms[0, :valid_length].float().cpu().numpy()
    if audio.size == 0:
        raise RuntimeError("The model returned an empty audio segment.")
    return np.asarray(audio, dtype=np.float32)


def join_segments(segments: list[np.ndarray], sample_rate: int) -> np.ndarray:
    if not segments:
        raise ValueError("No audio segments were generated.")
    silence = np.zeros(int(sample_rate * 0.12), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for index, segment in enumerate(segments):
        if index:
            pieces.append(silence)
        pieces.append(segment.astype(np.float32, copy=False))
    return np.concatenate(pieces)


# Hardware notice: Realistic Air is a 0.6B model plus its bundled neural codec.
device, _ = runtime_device()
if device.type == "cuda":
    st.success("CUDA GPU detected. Audio8 will use GPU inference.")
else:
    st.warning(
        "CPU mode detected. Audio8 Realistic Air is a 0.6B model with a separate audio codec. "
        "CPU inference can be slow and memory-heavy. A 2 GB VPS and Streamlit Community Cloud "
        "are not suitable for hosting this model. Use a GPU machine or a larger-memory local PC."
    )

with st.container(border=True):
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Your script")
        text = st.text_area(
            "Text to speak",
            height=230,
            max_chars=MAX_TEXT_CHARS,
            placeholder="Paste your narration here. For best quality, the app automatically splits it into short sentence-aware segments...",
            label_visibility="collapsed",
            key="input_text",
        )
        current_len = len(text or "")
        st.caption(f"{current_len:,} / {MAX_TEXT_CHARS:,} characters")
        if current_len > MAX_TEXT_CHARS:
            st.error("Your script exceeds the 30,000-character limit.")
    with right:
        st.subheader("Voice mode")
        mode = st.radio(
            "Choose generation mode",
            ["Standard voice", "Voice cloning"],
            horizontal=False,
            help="Standard voice generates without a speaker reference. Voice cloning uses a reference recording and its exact transcript.",
        )
        reference_file = None
        reference_text = ""
        if mode == "Voice cloning":
            reference_file = st.file_uploader(
                "Upload your reference recording",
                type=["wav", "mp3", "flac", "ogg"],
                help="Use a clean recording of one speaker. The transcript must match the recording exactly.",
            )
            reference_text = st.text_area(
                "Exact reference transcript",
                height=105,
                placeholder="Type exactly what is spoken in the reference recording.",
            )
            st.caption("Tip: use a clean, single-speaker sample with no music or background noise.")
        else:
            st.info("No reference recording is used. Audio8 generates speech without explicit speaker conditioning.")

with st.expander("Generation settings", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        temperature = st.slider("Temperature", 0.1, 1.5, 0.8, 0.05)
    with c2:
        top_p = st.slider("Top-p", 0.1, 1.0, 0.95, 0.05)
    with c3:
        top_k = st.slider("Top-k", 0, 100, 50, 1)
    with c4:
        max_new_tokens = st.select_slider("Max new tokens", options=[256, 512, 768, 1024, 1536, 2048], value=1024)
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1)

st.markdown("### Generate")
chunks_preview = split_text(text or "", max_chars=140) if (text or "").strip() else []
st.caption(
    f"Audio8 recommends short inputs (up to about 150 characters). "
    f"Your current script will be divided into {len(chunks_preview)} segment(s)."
)

if st.button("Generate speech", type="primary", use_container_width=True, disabled=current_len > MAX_TEXT_CHARS):
    if not (text or "").strip():
        st.error("Enter some text before generating speech.")
    elif mode == "Voice cloning" and reference_file is None:
        st.error("Upload a reference recording for voice cloning.")
    elif mode == "Voice cloning" and not reference_text.strip():
        st.error("Enter the exact transcript spoken in your reference recording.")
    elif mode == "Voice cloning" and len(reference_text.strip()) < 3:
        st.error("The reference transcript is too short. Enter the complete spoken transcript.")
    else:
        chunks = split_text(text, max_chars=140)
        progress = st.progress(0, text="Preparing Audio8...")
        status = st.empty()
        st.session_state.pop("generated_audio", None)
        st.session_state.pop("generated_sample_rate", None)
        try:
            with st.spinner("Loading Audio8 Realistic Air. The first launch downloads the model files..."):
                processor, model, device_name, sample_rate = load_audio8()

            segments: list[np.ndarray] = []
            with tempfile.TemporaryDirectory(prefix="audio8-reference-") as temp_dir:
                reference_path: Path | None = None
                if mode == "Voice cloning" and reference_file is not None:
                    reference_path = convert_reference_to_wav(
                        reference_file,
                        Path(temp_dir) / "reference.wav",
                    )

                for index, chunk in enumerate(chunks, start=1):
                    status.info(f"Processed chunk {index - 1} of {len(chunks)} · Generating chunk {index}...")
                    segment = synthesize_chunk(
                        text=chunk,
                        processor=processor,
                        model=model,
                        device_name=device_name,
                        reference_path=reference_path,
                        reference_text=reference_text.strip() if reference_path else None,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        max_new_tokens=int(max_new_tokens),
                        seed=int(seed) + index - 1,
                    )
                    segments.append(segment)
                    progress.progress(index / len(chunks), text=f"Processed chunk {index} of {len(chunks)}")

            final_audio = join_segments(segments, sample_rate)
            buffer = io.BytesIO()
            sf.write(buffer, final_audio, sample_rate, format="WAV", subtype="PCM_16")
            st.session_state["generated_audio"] = buffer.getvalue()
            st.session_state["generated_sample_rate"] = sample_rate
            st.session_state["generated_mode"] = mode
            progress.progress(1.0, text=f"Completed all {len(chunks)} chunk(s)")
            status.success("Speech generated successfully.")
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            progress.empty()
            status.empty()
            st.error(f"Generation failed: {type(exc).__name__}: {exc}")
            st.info(
                "Common causes include insufficient RAM/VRAM, missing FFmpeg, an incomplete model download, "
                "or a reference transcript that does not match the recording."
            )

if st.session_state.get("generated_audio"):
    audio_bytes = st.session_state["generated_audio"]
    sample_rate = int(st.session_state.get("generated_sample_rate", OUTPUT_SAMPLE_RATE_FALLBACK))
    st.markdown("### Your generated voice")
    st.audio(audio_bytes, format="audio/wav")
    st.download_button(
        "Download Generated Voice (.wav)",
        data=audio_bytes,
        file_name="audio8-generated.wav",
        mime="audio/wav",
        use_container_width=True,
    )
    st.caption(f"WAV · {sample_rate:,} Hz · {len(audio_bytes) / (1024 * 1024):.2f} MB")

st.markdown(
    "<p class='muted' style='text-align:center;margin-top:2rem'>Audio8 Realistic Air · Local inference · Use voice references only with the speaker’s permission.</p>",
    unsafe_allow_html=True,
)
