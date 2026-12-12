# Dhvani

Dhvani is an audio understanding prototype for recordings that contain both speech and environmental sound. Team IDK built it for its internal Smart India Hackathon presentation based on problem statement 25242.

[View the SIH presentation](docs/DHVANI-SIH-Presentation.pdf)

## What the app does

The Streamlit app accepts up to 20 seconds of uploaded or microphone audio. It shows speaker timelines, transcripts, and possible background events. Reviewers can listen to the separated tracks, correct the results, and save a review session.

We trained a 4-bit QLoRA adapter for Qwen2.5-Omni-3B Thinker on 5,000 supervised examples combining speech and environmental sound. The adapter analyzes the original recording. The app also uses pyannote for speaker diarization, Whisper for transcription, and AudioSet AST for background event candidates. IndicConformer can provide a secondary transcript for Hindi and Telugu.

## Run locally

Use a Python environment with CUDA-enabled PyTorch and torchaudio. From the repository root:

```powershell
python -m pip install -r requirements_layered_studio.txt
Copy-Item .env.example .env
```

Set `HF_TOKEN` in `.env` using a Hugging Face account with access to `pyannote/speaker-diarization-community-1`. The app looks for the trained adapter in `weights/dhvani_balanced_alm_lora/`. If Git checked out an LFS pointer for the weights, run `git lfs pull`. Set `DHVANI_ADAPTER_PATH` if the adapter is stored elsewhere.

```powershell
python -m streamlit run streamlit_app.py
```

The first run downloads model dependencies. Saved review sessions can contain the original recording and derived audio tracks.

## Training and evaluation

The dataset was split into 4,500 training, 250 validation, and 250 held-out examples. The training report records a validation generation loss of 0.1417 and a held-out generation loss of 0.1589. These figures measure structured generation loss. Transcription, diarization, and sound classification each require their own evaluation.
