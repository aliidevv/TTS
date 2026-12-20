# OmniVoice Studio

A Streamlit interface for **[`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice)** with voice design and reference-audio voice cloning. It accepts scripts up to 30,000 characters, splits long scripts at sentence boundaries, and exports 24 kHz WAV audio.

## Run locally

Use Python 3.10 or newer. A CUDA-enabled PyTorch build is recommended when you have a compatible NVIDIA GPU.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install PyTorch for your hardware first
# See https://pytorch.org/get-started/locally/ for the correct CUDA/CPU command.

# 3. Install the app dependencies
python -m pip install -r requirements.txt

# 4. Start Streamlit
streamlit run app.py
```

The first generation downloads the OmniVoice model weights, so the first run can take time and needs a reliable internet connection. The model is cached by Streamlit for the lifetime of the app process.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository, then push this project folder:

   ```bash
   git add .
   git commit -m "Initial OmniVoice Studio app"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
   git push -u origin main
   ```

2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from that repository.
3. Set the app's main file path to `app.py` and deploy. Community Cloud reads `requirements.txt` and `packages.txt` from the app directory.

**Important hardware caveat:** Streamlit Community Cloud is a CPU-only environment for this app, with limited memory (roughly 1 GB-class on a small/free deployment, although actual allocations vary; Streamlit's published Community Cloud figures have ranged from about 690 MB to 2.7 GB of RAM). A 0.6B-parameter PyTorch model needs additional memory for weights and inference, so this app may be very slow or run out of memory (OOM) there. The app detects CUDA when available, uses `cuda:0` with `float16`, and otherwise falls back to CPU with `float32` and a warning. That fallback improves compatibility, but it does not make a small-memory host suitable for this model.

If it crashes on Community Cloud, use a GPU-backed environment such as Google Colab. Hugging Face Spaces ZeroGPU is another possible option, **but ZeroGPU currently supports the Gradio SDK rather than Streamlit**; using it requires porting this interface to Gradio (or choosing a standard GPU Space instead). Check the current [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu) before deploying because hardware availability and quotas can change.

## Features

- Voice Design: gender, age, pitch, and style/accent controls combined into an OmniVoice `instruct` prompt.
- Voice Cloning: WAV, MP3, FLAC, and OGG reference uploads, with an optional transcript.
- 30,000-character script limit and live character counter.
- Automatic sentence-aware chunking around 500 characters, progress reporting, and a short silence gap between generated chunks.
- In-browser playback and WAV download.
- Temporary reference-audio files are deleted after generation, including when generation raises an exception.

## Notes

- OmniVoice returns audio at 24 kHz; this app writes a 24 kHz PCM WAV file.
- A clean 3–10 second reference clip is a good starting point for voice cloning.
- Voice design is most reliable for English and Chinese. Cloning is the model's more stable generation mode.
- Only upload reference recordings you own or have permission to use.
