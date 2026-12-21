# Audio8 Studio (Streamlit)

A Streamlit front end for **[Edge0/Audio8-TTS-Realistic-Air](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air)** with two modes:

- **Standard voice:** generate without a speaker reference.
- **Voice cloning:** upload a clean WAV/MP3/FLAC/OGG reference and provide its exact transcript. The reference is converted locally and passed to Audio8's zero-shot cloning interface.

The app uses the official Transformers API, downloads model files on first load, chunks scripts into sentence-aware segments of at most 140 characters, joins the generated 44.1 kHz audio, and provides browser playback plus WAV download.

## Important hardware note

Audio8 Realistic Air is a 0.6B DualAR model plus a bundled neural audio codec. The official Transformers workflow recommends a CUDA-capable GPU. This project automatically uses CUDA when available (BF16 when supported, otherwise FP16) and falls back to CPU/FP32 with a warning.

**Do not deploy this model on a 2 vCPU / 2 GB RAM VPS or Streamlit Community Cloud.** Streamlit Community Cloud is CPU-only with roughly 1 GB RAM, which is not enough for this checkpoint. CPU inference can be very slow and memory-heavy. For testing, use a GPU-backed machine, a GPU Hugging Face Space with a compatible deployment setup, or Google Colab. A dedicated GPU-backed Streamlit host is preferable for this exact app. The initial model download is several gigabytes; allow adequate disk space and a stable connection.

The model's own inference guide recommends keeping each text input within about 150 characters for best synthesis quality. This app uses 140-character chunks.

## Local setup

### 1. Requirements

- Python 3.10 or newer (Python 3.11 is a good default).
- FFmpeg available on `PATH`.
- For practical inference, a compatible NVIDIA CUDA GPU with sufficient VRAM is strongly recommended. CPU mode is provided for experimentation, not for a small VPS.

Ubuntu/Debian system packages:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1
```

Windows: install FFmpeg and add its `bin` folder to `PATH`.

### 2. Create an environment and install Python packages

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**PyTorch/CUDA note:** install the PyTorch wheel matching your CUDA version from the official PyTorch selector if the default pip wheel does not match your GPU/driver: https://pytorch.org/get-started/locally/ . The requirements file specifies the minimum package versions but does not pin a CUDA-specific wheel index.

### 3. Run the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

The first model load downloads `Edge0/Audio8-TTS-Realistic-Air` from Hugging Face and caches it under the Hugging Face cache directory. It is not bundled in this ZIP.

## Streamlit Cloud / hosted deployment

Streamlit Community Cloud is not suitable for this 0.6B model: it is CPU-only and has roughly 1 GB RAM, so model loading or synthesis is likely to fail with an out-of-memory error. Use Google Colab for experiments, or a dedicated GPU-backed VM/container for a persistent Streamlit deployment. A Hugging Face ZeroGPU Space typically uses the Gradio/ZeroGPU integration; this Streamlit app is not a drop-in ZeroGPU deployment without adapting its UI/runtime integration.

## Voice cloning tips

- Use a reference recording from one speaker, with clean speech and minimal background noise.
- Type the reference transcript exactly as spoken, including words and contractions.
- Only clone voices with the speaker's permission and rights.
- Long scripts are synthesized as independent chunks using the same reference recording. A short silence is inserted between chunks to reduce abrupt joins.

## Project files

- `app.py` — Streamlit interface and Audio8 inference.
- `text_chunking.py` — sentence-aware segmentation (max 140 characters per segment).
- `requirements.txt` — Python dependencies.
- `packages.txt` — system packages for Streamlit build environments.
- `tests/test_text_chunking.py` — chunking tests.

## Model and license

The model card lists the model as Apache-2.0. Review the upstream model card, notices, and any third-party dependencies before commercial use: https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air
