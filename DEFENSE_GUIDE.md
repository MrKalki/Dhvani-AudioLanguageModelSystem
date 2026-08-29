# DHVANI Layered Review Studio — Defence Guide

## The core claim

DHVANI has two required research artifacts:

1. **A new joint speech + non-speech supervision corpus** — 5,000 structured training examples built from 195 human-corrected DHVANI recordings plus FLEURS, ESC-50 and controlled waveform mixtures.
2. **A model trained on that generated corpus** — a 4-bit QLoRA adapter on the Qwen2.5-Omni-3B Thinker.

The new layered Streamlit studio is the **verification, audit and human-quality-control surface** around those artifacts.

## Why this is not “just a wrapper”

A wrapper would connect pretrained models and claim their outputs as the contribution. DHVANI does something different:

- the generated 5,000-example corpus has a custom foreground/background, multilingual, sound-relation and uncertainty target structure;
- the Qwen2.5-Omni Thinker was actually adapted on 4,500 of those examples;
- the trained adapter can be run on the original audio by itself;
- independent experts are explicitly labelled **runtime checks**, not the trained contribution;
- the UI allows a same-audio base-vs-LoRA qualitative ablation;
- all evidence and human corrections are exportable for a proper unseen benchmark.

## What each lane proves

| Lane | Purpose | Claim boundary |
|---|---|---|
| DHVANI QLoRA | Learned joint speech/sound/relationship evidence | Our trained model |
| pyannote Community-1 | Speaker timeline and exclusive turns | Runtime diarization expert; DER still to be measured |
| Speaker stems | Playable lanes for reviewer inspection | Time-aligned diarization-guided separation; not oracle overlap separation |
| Whisper | Per-speaker multilingual transcript hypothesis | Runtime ASR cross-check, not human truth |
| IndicConformer | Telugu/Hindi native-script check | Runtime language-specific cross-check |
| AST AudioSet | Timestamped background-event candidates | Ranked evidence, not ground truth |
| Base Qwen, LoRA disabled | Reconciles normalized evidence | Runtime reasoner; not the trained adapter contribution |
| Human correction | Accept/reject/correct machine evidence | Builds evaluation/annotation proof |

## Exact training proof

- Backbone: `Qwen/Qwen2.5-Omni-3B`
- Method: 4-bit QLoRA on Thinker
- LoRA rank 8, alpha 16, dropout 0.05
- target projections: q/k/v/o/gate/up/down
- 20-second maximum audio, 16 kHz
- 4,500 train, 250 validation, 250 locked test
- train loss: 2.9524
- validation structured-generation loss: 0.1417
- locked-test structured-generation loss: 0.1589
- locked test was not used for model selection

Never call these losses WER, F1, DER or “overall accuracy”.

## Best live-demo narration

> Watch the separation of evidence. The original audio first produces a speaker timeline and inspectable speaker lanes. Environmental candidates are detected on a residual background representation rather than being hidden inside a single transcript. In parallel, our trained DHVANI adapter listens to the original waveform and produces the joint learned evidence. Only then are the lanes reconciled into a scene explanation. Every machine decision stays editable, and the reviewer can accept, reject or correct it.

## If a speaker stem sounds imperfect

Say:

> The lane is a diarization-guided review representation, not a claim of oracle source separation. Simultaneous speakers are marked as overlap and remain a measurable limitation. The point of exposing the lane is precisely to make that failure auditable rather than hiding it.

## If AST predicts a wrong sound

Say:

> That is a candidate from the runtime sound expert, not a forced scene fact. The reviewer can reject it and the final reasoning is constrained to accepted or supported evidence. This is why DHVANI preserves uncertainty and source provenance.

## If asked why experts are needed after training an ALM

> The expected deliverable is a trained model, and we have one. The specialists are inference-time reliability checks. The adapter contains what was learned from our generated corpus; the experts make speech, diarization and environmental evidence independently inspectable. We quantify the difference using base, base-plus-LoRA and full-pipeline ablations on the same unseen clips.

Only quote numerical ablation improvements after you actually measure them.

## Strong unseen benchmark

At minimum, collect 20–40 new 10–20 second clips that never entered training. Include:

- Telugu–English
- Hindi–English
- English-only
- foreground speech + distinct sound
- background/distant speech only
- non-speech only
- overlapping speakers if possible

Two teammates should independently review important clips before resolving disagreements.

Metrics worth reporting:

- WER/CER for foreground speech
- language/code-switch F1
- foreground/background speech F1
- sound macro F1 and top-3 recall
- prominent speaker-count accuracy
- DER after timestamped diarization is evaluated
- human joint-reasoning rubric
- unsupported-claim rate

## The most important boundary

Do not make the live UI stronger than the scientific evidence.

The defensible statement is:

> DHVANI is a research prototype demonstrating joint Indian multilingual audio supervision, a trained audio-language adapter, and an auditable multi-expert inference workflow. The current studio improves inspectability and human evaluation; it does not by itself prove perfect diarization, source separation or environmental recognition.
