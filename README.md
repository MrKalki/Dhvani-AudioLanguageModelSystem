# Dhvani - Joint Speech and Sound Understanding

[View the SIH presentation](DHVANI-SIH-Presentation.pdf)

Dhvani analyzes what people say, what else can be heard, and how those sounds relate. Team IDK built it for GITAM's internal Smart India Hackathon selection, based on problem statement 25242.

## How it works

The Streamlit app takes a short recording, identifies who is speaking when, and groups the result into speaker tracks and a residual background track. Whisper transcribes the speaker tracks, IndicConformer can provide a Telugu or Hindi cross-check, and AudioSet AST proposes environmental sound events from the background track.

In parallel, our Qwen2.5-Omni-3B adapter analyzes the original audio. Dhvani combines the transcript, speaker timing, sound events, and adapter output to explain what may be happening in the recording. The reviewer can listen to the tracks, correct transcripts and event labels, and save the reviewed result.

## Run locally

Use a Python environment with CUDA-enabled PyTorch and torchaudio, then run from the repository root:

~~~powershell
python -m pip install -r requirements_layered_studio.txt
git lfs pull
Copy-Item .env.example .env
python -m streamlit run streamlit_app.py
~~~

Set `HF_TOKEN` in `.env` using an account with access to `pyannote/speaker-diarization-community-1` before analyzing audio. The optional Telugu/Hindi IndicConformer pass requires separate access to `ai4bharat/indic-conformer-600m-multilingual`. Install Git LFS before pulling the adapter weights. The adapter lives in `weights/dhvani_balanced_alm_lora/`. To use an adapter stored elsewhere, set `DHVANI_ADAPTER_PATH`. The app accepts recordings up to 20 seconds. A saved review can contain the original audio and derived tracks.

## Training and evaluation

**Built with Qwen.** See [model attribution and source terms](DATASET-AND-TRAINING.md#model-and-data-sources).

We collected 200 real recordings and retained 195 after human review. They supplied 1,000 of the 5,000 training examples. We built the rest from FLEURS speech, ESC-50 sounds, and controlled mixtures of the two. The [dataset and training guide](DATASET-AND-TRAINING.md) explains how we prepared the data and trained the 4-bit QLoRA adapter. The split used 4,500 training, 250 validation, and 250 held-out examples. The [training report](balanced_alm_training_report.json) records structured-generation losses of 0.1417 on validation and 0.1589 on the held-out set. Transcription, speaker separation, and sound classification require their own measurements.

[Audio analysis and evidence assembly](dhvani_studio/) · [Training script](train_balanced_alm_5000.py)
