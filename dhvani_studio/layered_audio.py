from __future__ import annotations

import io
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SAMPLE_RATE = 16_000
DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(
        buffer,
        np.asarray(audio, dtype=np.float32),
        sample_rate,
        format="WAV",
        subtype="PCM_16",
    )
    return buffer.getvalue()


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(path),
        np.asarray(audio, dtype=np.float32),
        sample_rate,
        subtype="PCM_16",
    )
    return path


def _iter_annotation(annotation: Any):
    """Support both current Community-1 iterables and older pyannote annotations."""
    if annotation is None:
        return
    try:
        for item in annotation:
            if len(item) == 2:
                segment, speaker = item
                yield segment, speaker
            elif len(item) == 3:
                segment, _track, speaker = item
                yield segment, speaker
        return
    except Exception:
        pass

    if hasattr(annotation, "itertracks"):
        for segment, _track, speaker in annotation.itertracks(yield_label=True):
            yield segment, speaker


def normalize_turns(turns: Iterable[dict[str, Any]], duration_seconds: float) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for raw in turns:
        if not isinstance(raw, dict):
            continue
        speaker = str(raw.get("speaker") or "").strip()
        start = max(0.0, min(duration_seconds, _safe_float(raw.get("start_seconds"))))
        end = max(0.0, min(duration_seconds, _safe_float(raw.get("end_seconds"))))
        if not speaker or end <= start:
            continue
        item = {
            "speaker": speaker,
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "duration_seconds": round(end - start, 3),
        }
        role = str(raw.get("role") or "").strip().casefold()
        if role in {"foreground", "background", "uncertain"}:
            item["role"] = role
        cleaned.append(item)
    cleaned.sort(key=lambda x: (x["start_seconds"], x["end_seconds"], x["speaker"]))
    return cleaned


def diarization_output_to_dict(output: Any, duration_seconds: float) -> dict[str, Any]:
    regular = []
    for segment, speaker in _iter_annotation(getattr(output, "speaker_diarization", output)):
        regular.append(
            {
                "speaker": str(speaker),
                "start_seconds": round(float(segment.start), 3),
                "end_seconds": round(float(segment.end), 3),
            }
        )

    exclusive_annotation = getattr(output, "exclusive_speaker_diarization", None)
    exclusive = []
    for segment, speaker in _iter_annotation(exclusive_annotation):
        exclusive.append(
            {
                "speaker": str(speaker),
                "start_seconds": round(float(segment.start), 3),
                "end_seconds": round(float(segment.end), 3),
            }
        )
    if not exclusive:
        exclusive = regular

    regular = normalize_turns(regular, duration_seconds)
    exclusive = normalize_turns(exclusive, duration_seconds)
    speakers = sorted({turn["speaker"] for turn in regular + exclusive})

    overlap_intervals: list[dict[str, Any]] = []
    points = sorted(
        {
            float(turn["start_seconds"])
            for turn in regular
        }
        | {
            float(turn["end_seconds"])
            for turn in regular
        }
    )
    for left, right in zip(points, points[1:]):
        if right <= left:
            continue
        active = sorted(
            {
                turn["speaker"]
                for turn in regular
                if turn["start_seconds"] < right and turn["end_seconds"] > left
            }
        )
        if len(active) >= 2:
            overlap_intervals.append(
                {
                    "start_seconds": round(left, 3),
                    "end_seconds": round(right, 3),
                    "speakers": active,
                }
            )

    return {
        "model": DEFAULT_DIARIZATION_MODEL,
        "speakers_detected": len(speakers),
        "speaker_labels": speakers,
        "speaker_turns": regular,
        "exclusive_speaker_turns": exclusive,
        "overlap_intervals": overlap_intervals,
        "note": (
            "Exclusive diarization is used to build editable speaker lanes. "
            "It assigns one speaker at a time for ASR alignment; overlap intervals "
            "from regular diarization remain visible and are not claimed to be "
            "perfectly source-separated."
        ),
    }



def load_pyannote_pipeline(
    hf_token: str | None = None,
    model_id: str = DEFAULT_DIARIZATION_MODEL,
):
    from pyannote.audio import Pipeline

    token = hf_token or os.getenv("HF_TOKEN") or None
    return Pipeline.from_pretrained(model_id, token=token)


def run_loaded_pyannote_diarization(
    pipeline: Any,
    audio: np.ndarray,
    model_id: str = DEFAULT_DIARIZATION_MODEL,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    import torch

    duration = len(audio) / SAMPLE_RATE
    device = torch.device("cuda:0" if prefer_cuda and torch.cuda.is_available() else "cpu")
    try:
        pipeline.to(device)
        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        output = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE})
        result = diarization_output_to_dict(output, duration)
        result["model"] = model_id
        result["device_used"] = str(device)
        result["status"] = "completed"
        return result
    finally:
        try:
            pipeline.to(torch.device("cpu"))
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def run_pyannote_diarization(
    audio: np.ndarray,
    hf_token: str | None = None,
    model_id: str = DEFAULT_DIARIZATION_MODEL,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    import torch
    from pyannote.audio import Pipeline

    token = hf_token or os.getenv("HF_TOKEN") or None
    duration = len(audio) / SAMPLE_RATE
    pipeline = Pipeline.from_pretrained(model_id, token=token)

    device = torch.device("cuda:0" if prefer_cuda and torch.cuda.is_available() else "cpu")
    try:
        pipeline.to(device)
        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        output = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE})
        result = diarization_output_to_dict(output, duration)
        result["model"] = model_id
        result["device_used"] = str(device)
        result["status"] = "completed"
        return result
    finally:
        try:
            pipeline.to(torch.device("cpu"))
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _activity_vector(
    turns: list[dict[str, Any]],
    sample_count: int,
    sample_rate: int = SAMPLE_RATE,
    fade_seconds: float = 0.025,
) -> np.ndarray:
    mask = np.zeros(sample_count, dtype=np.float32)
    fade = max(1, int(round(fade_seconds * sample_rate)))

    for turn in turns:
        start = max(0, min(sample_count, int(round(float(turn["start_seconds"]) * sample_rate))))
        end = max(0, min(sample_count, int(round(float(turn["end_seconds"]) * sample_rate))))
        if end <= start:
            continue
        mask[start:end] = 1.0

        left = min(fade, end - start)
        if left > 1:
            mask[start : start + left] *= np.linspace(0.0, 1.0, left, dtype=np.float32)

        right = min(fade, end - start)
        if right > 1:
            mask[end - right : end] *= np.linspace(1.0, 0.0, right, dtype=np.float32)

    return np.clip(mask, 0.0, 1.0)


def diarization_guided_speech_background_split(
    audio: np.ndarray,
    exclusive_turns: list[dict[str, Any]],
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """
    Approximate speech/background decomposition.

    The diarization activity tells us which time regions contain foreground
    speaker activity. A Wiener-style STFT mask estimates stationary/background
    spectral energy from non-speech regions and removes it from the speech layer.
    The residual is retained as the background layer.

    This is intentionally described as an approximate layer decomposition,
    not oracle source separation.
    """
    from scipy.signal import istft, stft

    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("Audio is empty")

    nperseg = 512
    noverlap = 384
    _freqs, times, spectrum = stft(
        audio,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    power = np.abs(spectrum) ** 2 + 1e-10

    active_time = np.zeros_like(times, dtype=bool)
    for turn in exclusive_turns:
        start = _safe_float(turn.get("start_seconds"))
        end = _safe_float(turn.get("end_seconds"))
        active_time |= (times >= start) & (times <= end)

    noise_frames = ~active_time
    if int(np.sum(noise_frames)) >= 2:
        noise_psd = np.median(power[:, noise_frames], axis=1, keepdims=True)
        noise_basis = "median PSD from diarization non-speech intervals"
    else:
        noise_psd = np.percentile(power, 20, axis=1, keepdims=True)
        noise_basis = "20th-percentile PSD fallback because no clean non-speech interval existed"

    wiener = np.clip(1.0 - noise_psd / power, 0.0, 1.0)
    # Speech probability should be low when diarization says no foreground speaker.
    activity_gain = np.where(active_time[None, :], 1.0, 0.12)
    speech_mask = np.clip((wiener ** 0.75) * activity_gain, 0.0, 1.0)

    speech_spec = spectrum * speech_mask
    background_spec = spectrum - speech_spec

    _t, speech = istft(
        speech_spec,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        input_onesided=True,
        boundary=True,
    )
    _t, background = istft(
        background_spec,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        input_onesided=True,
        boundary=True,
    )

    speech = np.asarray(speech[: len(audio)], dtype=np.float32)
    background = np.asarray(background[: len(audio)], dtype=np.float32)
    if speech.size < audio.size:
        speech = np.pad(speech, (0, audio.size - speech.size))
    if background.size < audio.size:
        background = np.pad(background, (0, audio.size - background.size))

    # Preserve exact mixture reconstruction as much as numerical precision allows.
    background = audio - speech

    return {
        "speech_layer": np.clip(speech, -1.0, 1.0),
        "background_layer": np.clip(background, -1.0, 1.0),
        "method": "diarization-guided STFT Wiener decomposition",
        "noise_estimation_basis": noise_basis,
        "limitation": (
            "This separates speech-dominant and residual-background energy. "
            "It is not a guarantee of clean source isolation, especially during "
            "speaker overlap or when a background sound shares speech frequencies."
        ),
    }


def build_speaker_stems(
    speech_layer: np.ndarray,
    exclusive_turns: list[dict[str, Any]],
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, np.ndarray]:
    speech_layer = np.asarray(speech_layer, dtype=np.float32)
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in exclusive_turns:
        speaker = str(turn.get("speaker") or "").strip()
        if speaker:
            by_speaker[speaker].append(turn)

    stems: dict[str, np.ndarray] = {}
    for speaker, turns in sorted(by_speaker.items()):
        mask = _activity_vector(turns, len(speech_layer), sample_rate)
        stems[speaker] = np.asarray(speech_layer * mask, dtype=np.float32)
    return stems


def compact_speaker_audio(
    stem: np.ndarray,
    turns: list[dict[str, Any]],
    speaker: str,
    sample_rate: int = SAMPLE_RATE,
    gap_seconds: float = 0.12,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    gap = np.zeros(max(1, int(round(gap_seconds * sample_rate))), dtype=np.float32)
    for turn in turns:
        if str(turn.get("speaker")) != speaker:
            continue
        start = max(0, int(round(_safe_float(turn.get("start_seconds")) * sample_rate)))
        end = min(len(stem), int(round(_safe_float(turn.get("end_seconds")) * sample_rate)))
        if end > start:
            chunks.append(stem[start:end])
            chunks.append(gap)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks[:-1]) if len(chunks) > 1 else chunks[0]


def transcribe_speaker_stems(
    speaker_stems: dict[str, np.ndarray],
    exclusive_turns: list[dict[str, Any]],
    whisper_fn,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for speaker, stem in speaker_stems.items():
        compact = compact_speaker_audio(stem, exclusive_turns, speaker)
        if compact.size < int(0.15 * SAMPLE_RATE):
            evidence = {"status": "skipped", "text_hypothesis": "", "script_languages": []}
        else:
            evidence = whisper_fn(compact)
        results.append(
            {
                "speaker": speaker,
                "transcript_hypothesis": str(evidence.get("text_hypothesis") or "").strip(),
                "languages": list(evidence.get("script_languages") or []),
                "whisper_status": evidence.get("status"),
                "role": "speaker-lane ASR hypothesis; human editable",
            }
        )
    return results


def _sound_category(label: str) -> str:
    key = re_key(label)
    if any(token in key for token in ("speech", "conversation", "chatter", "babbling", "narration", "crowd")):
        return "background_speech_or_crowd"
    if any(token in key for token in ("footstep", "walk", "run", "clap", "cheer", "applause")):
        return "human_activity"
    if any(token in key for token in ("vehicle", "car", "truck", "bus", "traffic", "engine", "motorcycle", "horn")):
        return "transport"
    if any(token in key for token in ("door", "knock", "typing", "keyboard", "click", "slam", "ring")):
        return "object_activity"
    if any(token in key for token in ("wind", "rain", "thunder", "bird", "water", "animal")):
        return "environment"
    if any(token in key for token in ("fan", "air_condition", "mechanical", "machine", "hum")):
        return "mechanical"
    if any(token in key for token in ("music", "sing", "instrument")):
        return "music"
    return "other_audio_event"


def re_key(value: Any) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").casefold()).strip("_")


def classify_background_windows(
    background_audio: np.ndarray,
    sound_bundle: dict[str, Any],
    window_seconds: float = 4.0,
    hop_seconds: float = 2.0,
    top_k_per_window: int = 5,
    min_score: float = 0.10,
) -> dict[str, Any]:
    torch = sound_bundle["torch"]
    model = sound_bundle["model"]
    extractor = sound_bundle["extractor"]

    audio = np.asarray(background_audio, dtype=np.float32)
    window_samples = max(1, int(round(window_seconds * SAMPLE_RATE)))
    hop_samples = max(1, int(round(hop_seconds * SAMPLE_RATE)))
    duration = len(audio) / SAMPLE_RATE

    windows: list[dict[str, Any]] = []
    start = 0
    while start < len(audio):
        end = min(len(audio), start + window_samples)
        chunk = audio[start:end]
        if chunk.size < window_samples:
            chunk = np.pad(chunk, (0, window_samples - chunk.size))

        inputs = extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**{key: value.to("cpu") for key, value in dict(inputs).items()}).logits[0]

        # Preserve the same ranking semantics as the recovered DHVANI prototype.
        probabilities = torch.sigmoid(logits)
        values, indices = torch.topk(probabilities, k=min(top_k_per_window, probabilities.numel()))

        candidates = []
        for score, index in zip(values.tolist(), indices.tolist()):
            score = float(score)
            if score < min_score:
                continue
            label = str(model.config.id2label[int(index)])
            candidates.append(
                {
                    "label": label,
                    "category": _sound_category(label),
                    "score": round(score, 4),
                }
            )

        windows.append(
            {
                "start_seconds": round(start / SAMPLE_RATE, 3),
                "end_seconds": round(min(duration, end / SAMPLE_RATE), 3),
                "candidates": candidates,
            }
        )

        if end >= len(audio):
            break
        start += hop_samples

    events = merge_window_candidates(windows, hop_seconds)
    return {
        "status": "completed",
        "model": sound_bundle.get("model_id"),
        "window_seconds": window_seconds,
        "hop_seconds": hop_seconds,
        "minimum_candidate_score": min_score,
        "windows": windows,
        "events": events,
        "role": (
            "AudioSet candidates on the separated residual-background layer. "
            "Scores rank candidates; humans accept/reject/rename them."
        ),
    }


def merge_window_candidates(windows: list[dict[str, Any]], hop_seconds: float) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for window in windows:
        for item in window.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            by_label[str(item.get("label"))].append(
                {
                    "start_seconds": float(window["start_seconds"]),
                    "end_seconds": float(window["end_seconds"]),
                    "score": float(item.get("score") or 0.0),
                    "category": str(item.get("category") or "other_audio_event"),
                }
            )

    merged: list[dict[str, Any]] = []
    for label, items in by_label.items():
        items.sort(key=lambda x: x["start_seconds"])
        current: dict[str, Any] | None = None
        for item in items:
            if current is None:
                current = {
                    "label": label,
                    "category": item["category"],
                    "start_seconds": item["start_seconds"],
                    "end_seconds": item["end_seconds"],
                    "maximum_score": item["score"],
                    "_scores": [item["score"]],
                }
                continue

            if item["start_seconds"] <= current["end_seconds"] + hop_seconds + 1e-6:
                current["end_seconds"] = max(current["end_seconds"], item["end_seconds"])
                current["maximum_score"] = max(current["maximum_score"], item["score"])
                current["_scores"].append(item["score"])
            else:
                merged.append(_finish_event(current))
                current = {
                    "label": label,
                    "category": item["category"],
                    "start_seconds": item["start_seconds"],
                    "end_seconds": item["end_seconds"],
                    "maximum_score": item["score"],
                    "_scores": [item["score"]],
                }

        if current is not None:
            merged.append(_finish_event(current))

    merged.sort(key=lambda x: (x["start_seconds"], -x["maximum_score"], x["label"]))
    return merged


def _finish_event(event: dict[str, Any]) -> dict[str, Any]:
    scores = list(event.pop("_scores"))
    return {
        **event,
        "start_seconds": round(float(event["start_seconds"]), 3),
        "end_seconds": round(float(event["end_seconds"]), 3),
        "maximum_score": round(float(event["maximum_score"]), 4),
        "mean_window_score": round(float(sum(scores) / len(scores)), 4),
        "decision": "unreviewed",
        "reviewer_label": str(event["label"]),
    }


def event_clip(
    background_audio: np.ndarray,
    start_seconds: float,
    end_seconds: float,
    pad_seconds: float = 0.15,
) -> np.ndarray:
    start = max(0, int(round((float(start_seconds) - pad_seconds) * SAMPLE_RATE)))
    end = min(len(background_audio), int(round((float(end_seconds) + pad_seconds) * SAMPLE_RATE)))
    return np.asarray(background_audio[start:end], dtype=np.float32)


def layer_summary(
    diarization: dict[str, Any],
    speaker_transcripts: list[dict[str, Any]],
    background_events: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "speaker_count": int(diarization.get("speakers_detected") or 0),
        "speaker_turns": list(diarization.get("exclusive_speaker_turns") or []),
        "speaker_transcripts": speaker_transcripts,
        "background_events": [
            {
                key: event.get(key)
                for key in (
                    "label",
                    "category",
                    "start_seconds",
                    "end_seconds",
                    "maximum_score",
                )
            }
            for event in background_events
        ],
        "overlap_intervals": list(diarization.get("overlap_intervals") or []),
    }


def build_audio_scene_graph(
    diarization: dict[str, Any],
    speaker_transcripts: list[dict[str, Any]],
    background_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Small inspectable graph used by the demo. It does not invent scene nodes.
    It only records speaker/event nodes and timestamp-overlap relations.
    """
    speaker_text = {
        str(item.get("speaker")): str(item.get("transcript_hypothesis") or "")
        for item in speaker_transcripts
        if isinstance(item, dict)
    }

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for speaker in sorted(set(diarization.get("speaker_labels") or [])):
        nodes.append(
            {
                "id": f"speaker:{speaker}",
                "type": "speaker",
                "speaker": speaker,
                "transcript_hypothesis": speaker_text.get(speaker, ""),
            }
        )

    turns = list(diarization.get("exclusive_speaker_turns") or [])
    for index, turn in enumerate(turns):
        node_id = f"turn:{index}"
        nodes.append(
            {
                "id": node_id,
                "type": "speech_turn",
                "speaker": turn.get("speaker"),
                "start_seconds": turn.get("start_seconds"),
                "end_seconds": turn.get("end_seconds"),
            }
        )
        edges.append(
            {
                "source": node_id,
                "relation": "spoken_by",
                "target": f"speaker:{turn.get('speaker')}",
            }
        )

    for event_index, event in enumerate(background_events):
        node_id = f"sound:{event_index}"
        nodes.append(
            {
                "id": node_id,
                "type": "background_sound_candidate",
                "label": event.get("label"),
                "category": event.get("category"),
                "start_seconds": event.get("start_seconds"),
                "end_seconds": event.get("end_seconds"),
                "score": event.get("maximum_score"),
            }
        )
        for turn_index, turn in enumerate(turns):
            overlap = min(
                _safe_float(event.get("end_seconds")),
                _safe_float(turn.get("end_seconds")),
            ) - max(
                _safe_float(event.get("start_seconds")),
                _safe_float(turn.get("start_seconds")),
            )
            if overlap > 0:
                edges.append(
                    {
                        "source": node_id,
                        "relation": "overlaps",
                        "target": f"turn:{turn_index}",
                        "overlap_seconds": round(overlap, 3),
                    }
                )

    return {
        "nodes": nodes,
        "edges": edges,
        "policy": (
            "Graph edges are timestamp/evidence relations only. A setting is not "
            "created unless the final reasoner has enough independent evidence."
        ),
    }
