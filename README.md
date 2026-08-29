# DHVANI Balanced ALM 5000 — Layered Review Studio

This is a **drop-in upgrade** for the existing `Dhavni_balanced_ALM_5000` project.
It keeps the original trained DHVANI QLoRA as the learned contribution and adds an auditable
20-second speaker/background review workflow around it.

## What the Streamlit app now does

For an uploaded or microphone recording (maximum 20 seconds):

1. **Diarizes speakers** with `pyannote/speaker-diarization-community-1` on the original 16 kHz mix.
2. **Builds a speech-dominant layer and residual background layer** with a diarization-guided spectral decomposition.
3. **Creates one time-aligned audio lane per diarized speaker** using exclusive diarization.
4. **Transcribes every speaker lane** with multilingual Whisper.
5. **Scans the residual background layer** with AudioSet AST and produces timestamped background-event candidates.
6. **Runs the original trained DHVANI QLoRA on the untouched original audio** as the project-trained joint speech/sound model.
7. Optionally uses **AI4Bharat IndicConformer** as a native-script Telugu/Hindi cross-check.
8. Fuses those evidence lanes, creates an inspectable **Audio Scene Graph**, and asks base Qwen (adapter disabled) to reconcile the evidence without hiding uncertainty.
9. Lets a human reviewer correct speaker IDs/times/roles, per-speaker transcripts, background labels/times/decisions, languages, code-switching, and total scene interpretation.
10. Saves a complete review session containing original audio, speech/background layers, corrected speaker stems, event clips, machine evidence, and human corrections.

## Important scientific distinction

### Our trained component

`Qwen/Qwen2.5-Omni-3B` Thinker + the **DHVANI 4-bit QLoRA adapter** trained on the 5,000-example joint-supervision corpus.

### Runtime reliability experts

- pyannote Community-1: speaker diarization / exclusive speaker timeline
- Whisper large-v3-turbo: per-speaker multilingual ASR hypothesis
- AI4Bharat IndicConformer: Telugu/Hindi native-script cross-check
- MIT AST AudioSet: environmental/background event candidates
- Base Qwen (LoRA disabled): evidence reconciliation / final explanation

Do **not** present the specialists as the research contribution. They are verification and audit lanes around the trained adapter.

## Training facts shown in the app

- 195 human-corrected real-world DHVANI recordings
- 5,000 supervised examples total
  - 1,000 DHVANI domain examples
  - 1,500 FLEURS multilingual speech examples
  - 1,500 ESC-50 environmental-sound examples
  - 1,000 FLEURS + ESC-50 waveform mixtures
- 4,500 train / 250 validation / 250 locked test
- Qwen2.5-Omni-3B Thinker, 4-bit NF4 QLoRA
- one epoch on RTX 3060
- training loss: 2.9524
- validation generation loss: 0.1417
- locked-test generation loss: 0.1589
- locked test was not used for model selection

These losses are **structured-generation losses**, not WER, sound F1, DER, or overall accuracy.

---

# Installation into your current project

## 1. Back up the current folder

Make a copy of your current `Dhavni_balanced_ALM_5000` folder first.

## 2. Extract this ZIP into that project folder

Allow these project files to be added/replaced. Your existing trained weights should remain at:

```text
weights/
└── dhvani_balanced_alm_lora/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

The ZIP intentionally **does not fabricate or overwrite your trained binary weights**. The app verifies that the two real adapter files exist before analysis. If your trained adapter is still in the original training output, you can copy those exact existing weights into this project with:

```powershell
.\restore_existing_adapter.ps1
```

The script defaults to the adapter path recorded by your training report. You can also pass another source folder:

```powershell
.\restore_existing_adapter.ps1 -Source "C:\path\to\dhvani_balanced_alm_lora"
```

If you do not want to copy it, simply select its existing folder in the Streamlit sidebar.

## 3. Use the same CUDA virtual environment used for DHVANI

From PowerShell in the project folder:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Do not accidentally run a Python executable from another PyCharm project.

## 4. Install only the additions

**Do not run a generic `pip install torch`**. Keep your existing CUDA-enabled Torch/Torchaudio.

```powershell
python -m pip install -r requirements_layered_studio.txt
```

## 5. Configure Hugging Face access

Copy:

```text
.env.example
```

to:

```text
.env
```

and put your Hugging Face token in `HF_TOKEN`.

You must accept access conditions for:

```text
pyannote/speaker-diarization-community-1
```

if Hugging Face asks you to do so.

## 6. Verify first

```powershell
python verify_environment.py
```

## 7. Launch

```powershell
python -m streamlit run streamlit_app.py
```

or:

```powershell
.\launch_streamlit.ps1
```

---

# Streamlit workflow for teammates

## A. Record 20 seconds

Choose **Record microphone**, record a new clip, and press **Analyse audio**.

Prefer **unseen clips** if you are building evaluation evidence. Do not use clips already present in the training corpus for a generalization demonstration.

## B. Inspect speaker layers

The `Speaker layers` tab shows:

- detected speaker count
- exclusive speaker turns
- overlap intervals
- a playable time-aligned WAV for each speaker ID
- a per-speaker transcript hypothesis

The speaker lane is created by combining diarization with a speech-dominant representation. It is **not claimed to be perfect blind source separation during simultaneous speech**.

## C. Inspect background layers

The `Background layers` tab shows:

- speech-dominant audio
- residual-background audio
- timestamped sound-event candidates
- a playable residual interval for every candidate
- candidate confidence

A background interval can contain multiple acoustic sources. AST candidates are evidence, not ground truth.

## D. Inspect our trained adapter

The `Trained adapter` tab visibly marks:

> OUR TRAINED COMPONENT — DHVANI QLoRA

It shows:

- adapter artifact proof
- exact training facts
- raw/normalized adapter evidence
- an optional **Base Qwen vs Base + LoRA qualitative same-clip ablation**

Do not turn a single qualitative comparison into an accuracy percentage.

## E. Correct the output

In `Human correction`:

### Diarization

Edit:

- speaker ID
- start/end time
- speaker role: `foreground`, `background`, or `uncertain`

This role matters. A distant person can be acoustic speech but must stay out of the foreground transcript.

### Transcript

Correct each speaker transcript and language evidence.

### Background sounds

For each candidate choose:

- `accept`
- `reject`
- `uncertain`

You can rename the event, edit its interval, delete false candidates, or add missed events.

### Total interpretation

Correct:

- foreground speech present/absent/unknown
- background speech present/absent/unknown
- languages
- code-switching
- what is happening
- likely setting
- evidence relationship
- uncertainty

You can regenerate the final explanation from the **human-corrected evidence** without changing the trained adapter.

## F. Save a review session

Saved folders look like:

```text
review_sessions/
└── 20260828_221500_microphone_recording/
    ├── original.wav
    ├── review.json
    ├── layers/
    │   ├── speech_layer.wav
    │   └── background_residual.wav
    ├── speakers/
    │   ├── SPEAKER_00.wav
    │   └── SPEAKER_01.wav
    └── background_events/
        ├── 00_accept_footsteps.wav
        └── 01_uncertain_fan.wav
```

Machine output and human correction are stored separately for auditability.

---

# Building an unseen evaluation set

For SIH defence, use the same clips for all systems:

1. Base Qwen2.5-Omni — adapter disabled
2. Base + trained DHVANI LoRA
3. Full DHVANI multi-expert pipeline

Recommended unseen categories:

- Telugu–English code-switching
- Hindi–English code-switching
- English-only speech
- foreground speech + distinct environmental sound
- background/distant speech only
- non-speech only

If a clip is used to change prompts/rules/model weights after seeing its result, it is **development data**, not a locked test sample.

Use `export_review_sessions.py` to aggregate saved review JSONs for evaluation.

---

# What you can defend

Say:

> We constructed a 5,000-example joint speech/non-speech supervision set and trained a Qwen2.5-Omni-3B QLoRA adapter on it. At inference, our trained adapter remains one evidence-producing model. Independent speaker, speech and environmental experts expose failure modes and improve reliability. The review UI keeps every machine lane visible and lets humans correct it instead of hiding errors behind one generated paragraph.

Also say:

> The speaker and sound layers are inspectable approximations. We do not claim perfect source separation or benchmarked diarization until DER and source-separation metrics are measured.

Avoid:

- “5,000 human-recorded clips”
- “trained from scratch”
- “validation loss means 98% accuracy”
- “perfect diarization”
- “every detected event is correct”
- “the final answer comes only from the LoRA”

---

# Project files

```text
streamlit_app.py                     New layered review UI
legacy_streamlit_app.py              Previous recovered Streamlit prototype
dhvani_studio/dhvani_core.py         Existing DHVANI LoRA + expert inference core
dhvani_studio/layered_audio.py       Diarization, layer split, speaker stems, event windows
dhvani_studio/review_store.py        Save original/layers/stems/events/review JSON
dhvani_studio/defense.py             Training proof + safe claim helpers
verify_environment.py                Local dependency/adapter/token verification
restore_existing_adapter.ps1         Copies your REAL existing trained weights from training output
export_review_sessions.py            Aggregate human-reviewed sessions
test_layered_smoke.py                 Offline DSP/review-store smoke test
balanced_alm_training_report.json    Recorded training report
DEFENSE_GUIDE.md                     Judge-facing technical framing
requirements_layered_studio.txt      Dependencies without replacing CUDA torch
launch_streamlit.ps1                 Windows launcher
install_layered_studio.ps1           Safe dependency installer
train_balanced_alm_5000.py           Original 5,000-example trainer retained
run_dhvani_prototype.py              Original adapter-only CLI retained
```
