# KUKU AI: Streamlit + automatic Qwen 3.5 2B download

This version is designed for a GitHub repository deployed with Streamlit. It does **not** require Ollama or a manually installed model.

## Automatic model setup

On the first chat message, the app downloads `qwen3.5-2b-Q4_K_M.gguf` from Hugging Face (`gguf/Qwen3.5-2B-GGUF`) using `huggingface_hub`, then loads it with `llama-cpp-python`. The file is approximately 1.31 GB. Hugging Face's cache is used on the server, so it is not downloaded on every Streamlit rerun. Phonon TTS and Whisper tiny.en are also initialized/downloaded only when their features are used.

## GitHub / Streamlit deployment

Put these files in the root of your GitHub repository:
- `app.py`
- `requirements.txt`
- `packages.txt`
- `README.md`

Then deploy the repository from Streamlit Community Cloud. No model file should be committed to GitHub.

## Important hosting limitation

Automatic download does not mean the model runs on your own computer. With Streamlit Community Cloud, the model downloads to and runs on the **Streamlit server**. A 2B Q4 model needs around 1.3 GB just for its weights, plus Python, inference buffers, context/KV cache, and any speech models. The free Community Cloud instance may run out of RAM or fail while building `llama-cpp-python`. This project attempts to load the model, but free hosting cannot be guaranteed to support it.

If the Streamlit server runs out of memory, deploy the same GitHub app to a machine with more RAM, or run Streamlit locally on your PC. If you want the model to run on your PC while the UI is hosted on Streamlit, you need a separately secured inference endpoint; a normal Streamlit cloud app cannot directly access your PC's local files or Ollama service.

## Voice

- Phonon TTS (`ptts`) is loaded on demand and speaks generated answers.
- Faster-Whisper `tiny.en` is loaded on demand for recorded voice input.
- The voice tab is turn-based (record, submit, hear reply), not a full-duplex always-listening call.
- Browser microphone permission is required.

## Model source

The selected GGUF repository is `https://huggingface.co/gguf/Qwen3.5-2B-GGUF`, Q4_K_M quantization. See the model repository and license before redistributing.


## 404 fix

The Hugging Face repository uses a lowercase filename:
`qwen3.5-2b-Q4_K_M.gguf`. Filenames are case-sensitive. The app now requests the exact filename. The explicit `chat_format="chatml"` override was also removed so llama.cpp can use the model's embedded chat template.
