from __future__ import annotations

import math
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000
DEFAULT_SPEAKER_EMBEDDING_MODEL = "microsoft/wavlm-base-plus-sv"
DEFAULT_SORTFORMER_MODEL = "nvidia/diar_sortformer_4spk-v1"
SUPPORTED_LANGUAGES = ("English", "Hindi", "Telugu")
LANG_TO_CODE = {"Hindi": "hi", "Telugu": "te"}
CODE_TO_LANG = {"hi": "Hindi", "te": "Telugu"}


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _duration(turn: dict[str, Any]) -> float:
    start = max(0.0, float(turn.get("start_seconds") or 0.0))
    end = max(start, float(turn.get("end_seconds") or start))
    return end - start


def _crop(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    a = max(0, min(len(audio), int(round(float(start) * SAMPLE_RATE))))
    b = max(a, min(len(audio), int(round(float(end) * SAMPLE_RATE))))
    return np.asarray(audio[a:b], dtype=np.float32)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return -1.0
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return -1.0
    return float(np.dot(left, right) / denominator)


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-12)


@lru_cache(maxsize=1)
def _load_wavlm_bundle(model_id: str = DEFAULT_SPEAKER_EMBEDDING_MODEL) -> dict[str, Any]:
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

    token = os.getenv("HF_TOKEN") or None
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id, token=token)
    model = WavLMForXVector.from_pretrained(
        model_id,
        token=token,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).eval()
    return {
        "torch": torch,
        "extractor": extractor,
        "model": model,
        "model_id": model_id,
    }


@lru_cache(maxsize=1)
def _load_sortformer_model(model_id: str = DEFAULT_SORTFORMER_MODEL):
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(model_id)
    model.eval()
    return model


def clear_speaker_fusion_caches() -> None:
    try:
        _load_wavlm_bundle.cache_clear()
    except Exception:
        pass
    try:
        _load_sortformer_model.cache_clear()
    except Exception:
        pass


def _embed_waveforms(
    waveforms: list[np.ndarray],
    prefer_cuda: bool = True,
    model_id: str = DEFAULT_SPEAKER_EMBEDDING_MODEL,
) -> list[np.ndarray]:
    if not waveforms:
        return []

    bundle = _load_wavlm_bundle(model_id)
    torch = bundle["torch"]
    model = bundle["model"]
    extractor = bundle["extractor"]
    device = torch.device("cuda:0" if prefer_cuda and torch.cuda.is_available() else "cpu")

    safe_waveforms: list[np.ndarray] = []
    for waveform in waveforms:
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if waveform.size < int(0.35 * SAMPLE_RATE):
            waveform = np.pad(waveform, (0, int(0.35 * SAMPLE_RATE) - waveform.size))
        safe_waveforms.append(waveform)

    try:
        model.to(device)
        inputs = extractor(
            safe_waveforms,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
        )
        moved = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in dict(inputs).items()
        }
        with torch.inference_mode():
            embeddings = model(**moved).embeddings
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu().numpy()
        return [_normalize(row) for row in embeddings]
    finally:
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _merge_adjacent_turns(turns: list[dict[str, Any]], max_gap: float = 0.18) -> list[dict[str, Any]]:
    if not turns:
        return []
    ordered = sorted(turns, key=lambda row: (float(row.get("start_seconds") or 0.0), float(row.get("end_seconds") or 0.0)))
    merged: list[dict[str, Any]] = []
    for raw in ordered:
        row = dict(raw)
        row["start_seconds"] = round(float(row.get("start_seconds") or 0.0), 3)
        row["end_seconds"] = round(max(float(row.get("end_seconds") or 0.0), row["start_seconds"]), 3)
        if not merged:
            merged.append(row)
            continue
        previous = merged[-1]
        gap = float(row["start_seconds"]) - float(previous["end_seconds"])
        if row.get("speaker") == previous.get("speaker") and gap <= max_gap:
            previous["end_seconds"] = round(max(float(previous["end_seconds"]), float(row["end_seconds"])), 3)
            if row.get("source_speaker") and not previous.get("source_speaker"):
                previous["source_speaker"] = row.get("source_speaker")
        else:
            merged.append(row)
    return merged


def refine_pyannote_turns_with_embeddings(
    audio: np.ndarray,
    turns: list[dict[str, Any]],
    similarity_threshold: float = 0.82,
    prefer_cuda: bool = True,
    minimum_embedding_seconds: float = 0.55,
    max_speakers: int = 12,
) -> dict[str, Any]:
    """Conservatively verify pyannote speaker identities with WavLM embeddings.

    Reliability rule: pyannote speaker IDs are the immutable baseline. WavLM is not allowed to
    freely re-cluster every turn. Different pyannote IDs are merged only when several clean
    embedding observations provide strong, internally consistent evidence that they are the same
    voice. Short/unembeddable turns always retain their original pyannote identity; adjacency is
    never used as a reason to inherit another speaker. Suspected within-ID inconsistencies are
    reported for audit instead of automatically splitting the speaker and cascading an error.
    """
    source_turns = [dict(turn) for turn in turns if _duration(turn) > 0.03]
    source_labels = sorted({_clean(turn.get("speaker")) for turn in source_turns if _clean(turn.get("speaker"))})
    if not source_turns:
        return {
            "status": "skipped",
            "reason": "No pyannote turns were available for speaker embedding verification.",
            "exclusive_speaker_turns": [],
            "speakers_detected": 0,
            "speaker_labels": [],
            "source_speaker_count": 0,
            "speaker_count_confidence": "low",
            "resolution_accepted": False,
            "source": "pyannote_only",
        }

    embeddable_indices: list[int] = []
    crops: list[np.ndarray] = []
    embedded_duration_by_source: dict[str, float] = {}
    indices_by_source: dict[str, list[int]] = {}
    for index, turn in enumerate(source_turns):
        source = _clean(turn.get("speaker"))
        if source:
            indices_by_source.setdefault(source, []).append(index)
        if _duration(turn) < minimum_embedding_seconds:
            continue
        crop = _crop(audio, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0))
        if crop.size:
            embeddable_indices.append(index)
            crops.append(crop)
            if source:
                embedded_duration_by_source[source] = embedded_duration_by_source.get(source, 0.0) + _duration(turn)

    if not crops:
        kept = [
            {**turn, "source_speaker": _clean(turn.get("speaker")), "speaker_refinement": "pyannote_preserved_no_embedding"}
            for turn in source_turns
        ]
        return {
            "status": "skipped",
            "reason": "All diarized turns were too short for stable speaker embeddings; pyannote identities were preserved.",
            "exclusive_speaker_turns": kept,
            "speakers_detected": len(source_labels),
            "speaker_labels": source_labels,
            "source_speaker_count": len(source_labels),
            "speaker_count_changed": False,
            "speaker_count_confidence": "medium" if source_labels else "low",
            "resolution_accepted": True,
            "merge_decisions": [],
            "split_suspicions": [],
            "source": "pyannote_preserved",
        }

    embeddings = _embed_waveforms(crops, prefer_cuda=prefer_cuda)
    embedding_by_index = {index: _normalize(embedding) for index, embedding in zip(embeddable_indices, embeddings)}

    # Aggregate clean embeddings per pyannote identity. We keep individual observations so a merge
    # cannot be justified by one lucky centroid similarity.
    vectors_by_source: dict[str, list[np.ndarray]] = {label: [] for label in source_labels}
    for index, embedding in embedding_by_index.items():
        source = _clean(source_turns[index].get("speaker"))
        if source:
            vectors_by_source.setdefault(source, []).append(embedding)

    centroids: dict[str, np.ndarray] = {}
    for source, vectors in vectors_by_source.items():
        if vectors:
            centroids[source] = _normalize(np.mean(np.stack(vectors, axis=0), axis=0))

    # Detect suspicious inconsistency *within* a pyannote identity, but do not automatically split.
    # That keeps one noisy WavLM vector from creating a new speaker and corrupting all downstream ASR.
    split_suspicions: list[dict[str, Any]] = []
    for source, vectors in vectors_by_source.items():
        if len(vectors) < 2:
            continue
        pair_scores = [
            _cosine(vectors[i], vectors[j])
            for i in range(len(vectors))
            for j in range(i + 1, len(vectors))
        ]
        if pair_scores and min(pair_scores) < max(0.48, float(similarity_threshold) - 0.24):
            split_suspicions.append({
                "source_speaker": source,
                "minimum_within_identity_similarity": round(float(min(pair_scores)), 3),
                "median_within_identity_similarity": round(float(np.median(pair_scores)), 3),
                "decision": "preserve_pyannote_and_lower_confidence",
            })

    parent = {label: label for label in source_labels}

    def find(label: str) -> str:
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            # Keep the first-appearing pyannote label as the canonical ID.
            first_index = {
                label: min(indices_by_source.get(label) or [10**9])
                for label in (a, b)
            }
            if first_index[a] <= first_index[b]:
                parent[b] = a
            else:
                parent[a] = b

    merge_floor = max(0.90, min(0.96, float(similarity_threshold) + 0.08))
    pair_floor = max(0.84, min(0.93, float(similarity_threshold) + 0.02))
    merge_decisions: list[dict[str, Any]] = []

    for left_i, left in enumerate(source_labels):
        for right in source_labels[left_i + 1:]:
            left_vectors = vectors_by_source.get(left) or []
            right_vectors = vectors_by_source.get(right) or []
            if not left_vectors or not right_vectors:
                merge_decisions.append({
                    "left": left, "right": right, "accepted": False,
                    "reason": "insufficient_clean_embedding_evidence",
                })
                continue

            cross = [_cosine(a, b) for a in left_vectors for b in right_vectors]
            centroid_score = _cosine(centroids[left], centroids[right])
            median_cross = float(np.median(cross)) if cross else -1.0
            minimum_cross = float(min(cross)) if cross else -1.0
            observations = len(cross)
            left_duration = float(embedded_duration_by_source.get(left, 0.0))
            right_duration = float(embedded_duration_by_source.get(right, 0.0))

            # Require repeated evidence whenever possible. A single segment per source is only allowed
            # to merge at an exceptionally high similarity and with substantial clean duration.
            repeated = len(left_vectors) >= 2 and len(right_vectors) >= 2
            enough_duration = left_duration >= 1.0 and right_duration >= 1.0
            accepted = (
                enough_duration
                and centroid_score >= merge_floor
                and median_cross >= merge_floor
                and minimum_cross >= pair_floor
                and repeated
            )

            decision = {
                "left": left,
                "right": right,
                "accepted": bool(accepted),
                "centroid_similarity": round(float(centroid_score), 3),
                "median_cross_similarity": round(float(median_cross), 3),
                "minimum_cross_similarity": round(float(minimum_cross), 3),
                "cross_observations": int(observations),
                "left_clean_segments": len(left_vectors),
                "right_clean_segments": len(right_vectors),
                "left_embedded_seconds": round(left_duration, 3),
                "right_embedded_seconds": round(right_duration, 3),
                "required_merge_similarity": round(float(merge_floor), 3),
                "reason": "strong_repeated_voice_identity_evidence" if accepted else "preserve_distinct_pyannote_identities",
            }
            merge_decisions.append(decision)
            if accepted:
                union(left, right)

    mapping = {label: find(label) for label in source_labels}
    refined_turns: list[dict[str, Any]] = []
    for turn in source_turns:
        source = _clean(turn.get("speaker"))
        resolved = mapping.get(source, source)
        refined_turns.append({
            **turn,
            "source_speaker": source,
            "speaker": resolved,
            "speaker_refinement": "wavlm_conservative_verification" if resolved != source else "pyannote_identity_preserved",
        })
    refined_turns = _merge_adjacent_turns(refined_turns)

    labels = sorted({_clean(turn.get("speaker")) for turn in refined_turns if _clean(turn.get("speaker"))})
    accepted_merges = [row for row in merge_decisions if row.get("accepted")]
    count_changed = len(labels) != len(source_labels)

    # Confidence is about the speaker *structure*, not merely whether WavLM executed.
    if split_suspicions:
        count_confidence = "low"
    elif count_changed:
        # Even a strong automatic merge remains a non-oracle change unless another diarizer agrees.
        count_confidence = "medium" if accepted_merges else "low"
    elif source_labels:
        count_confidence = "medium"
    else:
        count_confidence = "low"

    return {
        "status": "completed",
        "model": DEFAULT_SPEAKER_EMBEDDING_MODEL,
        "similarity_threshold": round(float(similarity_threshold), 3),
        "effective_cross_id_merge_threshold": round(float(merge_floor), 3),
        "source_speaker_count": len(source_labels),
        "speakers_detected": len(labels),
        "speaker_labels": labels,
        "exclusive_speaker_turns": refined_turns,
        "source_to_resolved_mapping": mapping,
        "merge_decisions": merge_decisions,
        "accepted_merge_count": len(accepted_merges),
        "split_suspicions": split_suspicions,
        "speaker_count_changed": count_changed,
        "speaker_count_confidence": count_confidence,
        "resolution_accepted": True,
        "source": "pyannote_primary_plus_conservative_wavlm_verification",
        "limitation": (
            "pyannote remains the primary speaker-count/turn hypothesis. WavLM can merge distinct IDs only with "
            "strong repeated evidence; short turns keep their pyannote identity and suspected splits lower confidence "
            "instead of silently changing the speaker structure."
        ),
    }


def _parse_sortformer_segment(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        start = value.get("start") if value.get("start") is not None else value.get("start_seconds")
        end = value.get("end") if value.get("end") is not None else value.get("end_seconds")
        speaker = value.get("speaker") if value.get("speaker") is not None else value.get("speaker_index")
        if start is None or end is None or speaker is None:
            return None
        return {"start_seconds": float(start), "end_seconds": float(end), "speaker": f"SORT_{speaker}"}

    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return {
                "start_seconds": float(value[0]),
                "end_seconds": float(value[1]),
                "speaker": f"SORT_{value[2]}",
            }
        except Exception:
            return None

    text = _clean(value)
    if not text:
        return None
    match = re.search(
        r"(?P<start>\d+(?:\.\d+)?)\s*[,\s]\s*(?P<end>\d+(?:\.\d+)?)\s*[,\s]\s*(?P<speaker>[A-Za-z0-9_\-]+)",
        text,
    )
    if not match:
        return None
    return {
        "start_seconds": float(match.group("start")),
        "end_seconds": float(match.group("end")),
        "speaker": f"SORT_{match.group('speaker')}",
    }


def run_sortformer_verification(
    audio: np.ndarray,
    enabled: bool,
    prefer_cuda: bool = True,
    model_id: str = DEFAULT_SORTFORMER_MODEL,
) -> dict[str, Any]:
    if not enabled:
        return {"status": "disabled", "segments": [], "model": model_id}

    try:
        import soundfile as sf
        import torch

        model = _load_sortformer_model(model_id)
        device = torch.device("cuda:0" if prefer_cuda and torch.cuda.is_available() else "cpu")
        model.to(device)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temp_path = Path(handle.name)
        try:
            sf.write(temp_path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE)
            predicted = model.diarize(audio=str(temp_path), batch_size=1)
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass
            model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        raw_segments: Any = predicted
        if isinstance(predicted, list) and len(predicted) == 1 and isinstance(predicted[0], (list, tuple)):
            raw_segments = predicted[0]
        if not isinstance(raw_segments, (list, tuple)):
            raw_segments = [raw_segments]

        segments = [segment for item in raw_segments if (segment := _parse_sortformer_segment(item)) is not None]
        segments = [segment for segment in segments if segment["end_seconds"] > segment["start_seconds"]]
        labels = sorted({segment["speaker"] for segment in segments})
        return {
            "status": "completed",
            "model": model_id,
            "segments": _merge_adjacent_turns(segments),
            "speakers_detected": len(labels),
            "speaker_labels": labels,
            "role": "secondary diarization verifier; not automatically treated as ground truth",
        }
    except Exception as error:
        return {
            "status": "unavailable",
            "model": model_id,
            "segments": [],
            "error": str(error),
            "role": "optional verifier; primary diarization continues without it",
        }


def _overlap(left: dict[str, Any], right: dict[str, Any]) -> float:
    start = max(float(left.get("start_seconds") or 0.0), float(right.get("start_seconds") or 0.0))
    end = min(float(left.get("end_seconds") or 0.0), float(right.get("end_seconds") or 0.0))
    return max(0.0, end - start)


def compare_diarizers(primary_turns: list[dict[str, Any]], secondary: dict[str, Any]) -> dict[str, Any]:
    secondary_turns = list(secondary.get("segments") or [])
    if not primary_turns or not secondary_turns:
        return {
            "status": "not_compared",
            "primary_speakers": len({_clean(row.get("speaker")) for row in primary_turns if _clean(row.get("speaker"))}),
            "secondary_speakers": int(secondary.get("speakers_detected") or 0),
            "agreement": None,
        }

    primary_labels = sorted({_clean(row.get("speaker")) for row in primary_turns if _clean(row.get("speaker"))})
    secondary_labels = sorted({_clean(row.get("speaker")) for row in secondary_turns if _clean(row.get("speaker"))})

    overlap_scores: dict[tuple[str, str], float] = {}
    for left in primary_turns:
        for right in secondary_turns:
            amount = _overlap(left, right)
            if amount <= 0:
                continue
            key = (_clean(left.get("speaker")), _clean(right.get("speaker")))
            overlap_scores[key] = overlap_scores.get(key, 0.0) + amount

    mapping: dict[str, str] = {}
    used_secondary: set[str] = set()
    for primary in primary_labels:
        ranked = sorted(
            ((score, secondary_label) for (primary_label, secondary_label), score in overlap_scores.items() if primary_label == primary),
            reverse=True,
        )
        for score, secondary_label in ranked:
            if secondary_label not in used_secondary:
                mapping[primary] = secondary_label
                used_secondary.add(secondary_label)
                break

    total_primary_speech = sum(_duration(row) for row in primary_turns)
    matching_overlap = 0.0
    for left in primary_turns:
        expected_secondary = mapping.get(_clean(left.get("speaker")))
        if not expected_secondary:
            continue
        for right in secondary_turns:
            if _clean(right.get("speaker")) == expected_secondary:
                matching_overlap += _overlap(left, right)

    temporal_agreement = matching_overlap / max(total_primary_speech, 1e-6)
    count_match = len(primary_labels) == len(secondary_labels)
    if count_match and temporal_agreement >= 0.72:
        confidence = "high"
    elif abs(len(primary_labels) - len(secondary_labels)) <= 1 and temporal_agreement >= 0.45:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "status": "completed",
        "primary_speakers": len(primary_labels),
        "secondary_speakers": len(secondary_labels),
        "speaker_count_match": count_match,
        "mapped_temporal_agreement": round(temporal_agreement, 3),
        "agreement": confidence,
        "mapping_for_audit": mapping,
        "policy": "Disagreement lowers confidence; it is not sent to the final scene reasoner as competing raw hypotheses.",
    }


def score_speaker_prominence(
    audio: np.ndarray,
    turns: list[dict[str, Any]],
    transcripts: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Estimate foreground/background role from multiple auditable cues.

    Loudness alone is not enough. We retain the previous duration/share/ASR signals and add an
    estimated SNR against non-speech portions of the same recording. The result is still a heuristic,
    so borderline cases remain `uncertain` instead of being forced into foreground/background.
    """
    transcripts = transcripts or []
    words_by_speaker = {
        _clean(row.get("speaker")): len(_clean(row.get("transcript_hypothesis")).split())
        for row in transcripts
        if _clean(row.get("speaker"))
    }

    grouped: dict[str, list[dict[str, Any]]] = {}
    for turn in turns:
        speaker = _clean(turn.get("speaker"))
        if speaker:
            grouped.setdefault(speaker, []).append(turn)

    # Estimate a recording-local noise/background floor from samples outside diarized speech. If the
    # clip is almost fully speech, fall back to the low-percentile frame energy rather than an absolute
    # microphone-dependent threshold.
    waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
    mask = np.zeros(waveform.size, dtype=bool)
    for turn in turns:
        a = max(0, min(waveform.size, int(float(turn.get("start_seconds") or 0.0) * SAMPLE_RATE)))
        b = max(a, min(waveform.size, int(float(turn.get("end_seconds") or 0.0) * SAMPLE_RATE)))
        mask[a:b] = True
    background_samples = waveform[~mask]
    if background_samples.size >= int(0.35 * SAMPLE_RATE):
        noise_rms = float(np.sqrt(np.mean(np.square(background_samples, dtype=np.float64)) + 1e-12))
        noise_source = "non_speech_regions"
    else:
        frame = max(1, int(0.25 * SAMPLE_RATE))
        usable = waveform[: (waveform.size // frame) * frame]
        if usable.size:
            frames = usable.reshape(-1, frame)
            levels = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)
            noise_rms = float(np.percentile(levels, 15))
        else:
            noise_rms = 1e-6
        noise_source = "low_percentile_frame_energy"
    noise_rms = max(noise_rms, 1e-7)

    raw: dict[str, dict[str, Any]] = {}
    maximum_rms = 1e-9
    total_speech = sum(_duration(turn) for turn in turns)
    for speaker, speaker_turns in grouped.items():
        chunks = [_crop(audio, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0)) for turn in speaker_turns]
        chunks = [chunk for chunk in chunks if chunk.size]
        active = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        rms = float(np.sqrt(np.mean(np.square(active, dtype=np.float64)) + 1e-12))
        maximum_rms = max(maximum_rms, rms)
        speaking_seconds = sum(_duration(turn) for turn in speaker_turns)
        raw[speaker] = {
            "speaking_seconds": speaking_seconds,
            "speech_share": speaking_seconds / max(total_speech, 1e-6),
            "rms": rms,
            "turn_count": len(speaker_turns),
            "asr_word_count": words_by_speaker.get(speaker, 0),
            "estimated_snr_db": 20.0 * math.log10(max(rms, 1e-9) / noise_rms),
        }

    output: dict[str, dict[str, Any]] = {}
    for speaker, row in raw.items():
        relative_db = 20.0 * math.log10(max(row["rms"], 1e-9) / maximum_rms)
        duration = row["speaking_seconds"]
        share = row["speech_share"]
        words = int(row["asr_word_count"])
        snr_db = float(row["estimated_snr_db"])

        if duration >= 0.8 and relative_db >= -7.0 and snr_db >= 2.5:
            role = "foreground"
        elif duration >= 1.5 and share >= 0.35 and relative_db >= -11.0 and snr_db >= 1.0:
            role = "foreground"
        elif relative_db <= -14.0 and share <= 0.30 and duration <= 3.5:
            role = "background"
        elif words == 0 and relative_db <= -11.0 and duration <= 2.5:
            role = "background"
        else:
            role = "uncertain"

        output[speaker] = {
            "role": role,
            "speaking_seconds": round(duration, 3),
            "speech_share": round(share, 3),
            "relative_level_db": round(relative_db, 2),
            "estimated_snr_db": round(snr_db, 2),
            "noise_floor_source": noise_source,
            "turn_count": int(row["turn_count"]),
            "asr_word_count": words,
            "policy": "Prominence combines duration/share, relative level, local SNR and ASR evidence; borderline cases remain uncertain.",
        }
    return output


def _script_languages(text: str) -> list[str]:
    languages: list[str] = []
    telugu_count = len(re.findall(r"[\u0C00-\u0C7F]", text))
    hindi_count = len(re.findall(r"[\u0900-\u097F]", text))
    latin_tokens = re.findall(r"\b[A-Za-z][A-Za-z'\-]*\b", text)
    if telugu_count >= 2:
        languages.append("Telugu")
    if hindi_count >= 2:
        languages.append("Hindi")
    if len(latin_tokens) >= 2 or (len(latin_tokens) >= 1 and (telugu_count >= 2 or hindi_count >= 2)):
        languages.append("English")
    return languages




def build_compact_speaker_asr_audio(
    audio: np.ndarray,
    turns: list[dict[str, Any]],
    *,
    separator_seconds: float = 0.10,
    min_turn_seconds: float = 0.08,
    max_seconds_per_speaker: float = 20.0,
) -> dict[str, np.ndarray]:
    """Build ASR-friendly per-speaker audio directly from the original waveform.

    The normal speaker stems are intentionally time-aligned for audit/playback, which means they
    contain long zero regions and may also inherit artifacts from the speech-dominant spectral layer.
    ASR does not need that alignment.  For recognition we concatenate only the diarized speech turns
    from the ORIGINAL waveform, preserving turn order and inserting a tiny separator between turns.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for turn in sorted(
        [dict(row) for row in turns if _clean(row.get("speaker"))],
        key=lambda row: (float(row.get("start_seconds") or 0.0), float(row.get("end_seconds") or 0.0)),
    ):
        if _duration(turn) < float(min_turn_seconds):
            continue
        grouped.setdefault(_clean(turn.get("speaker")), []).append(turn)

    separator = np.zeros(max(1, int(float(separator_seconds) * SAMPLE_RATE)), dtype=np.float32)
    maximum_samples = max(1, int(float(max_seconds_per_speaker) * SAMPLE_RATE))
    output: dict[str, np.ndarray] = {}
    for speaker, speaker_turns in grouped.items():
        chunks: list[np.ndarray] = []
        total = 0
        for turn in speaker_turns:
            chunk = _crop(audio, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0))
            if chunk.size == 0:
                continue
            remaining = maximum_samples - total
            if remaining <= 0:
                break
            chunk = chunk[:remaining]
            chunks.append(chunk)
            total += int(chunk.size)
            if total < maximum_samples:
                sep = separator[: max(0, min(separator.size, maximum_samples - total))]
                if sep.size:
                    chunks.append(sep)
                    total += int(sep.size)
        if chunks:
            compact = np.concatenate(chunks).astype(np.float32, copy=False)[:maximum_samples]
            # Remove tiny DC offset but do not aggressively normalize quiet audio, which would amplify noise.
            if compact.size:
                compact = compact - np.float32(np.mean(compact, dtype=np.float64))
            output[speaker] = compact
    return output


def transcribe_compact_speaker_audio(
    compact_audio: dict[str, np.ndarray],
    transcriber: Any,
) -> list[dict[str, Any]]:
    """Run Whisper on compact original-waveform speaker audio and preserve its language evidence."""
    rows: list[dict[str, Any]] = []
    for speaker in sorted(compact_audio):
        waveform = np.asarray(compact_audio[speaker], dtype=np.float32).reshape(-1)
        if waveform.size < int(0.12 * SAMPLE_RATE):
            continue
        result = transcriber(waveform)
        text = _clean(result.get("text_hypothesis"))
        scripts = [value for value in list(result.get("script_languages") or []) if value in SUPPORTED_LANGUAGES]
        detected = _clean(result.get("detected_language"))
        languages: list[str] = []
        for value in scripts + ([detected] if detected in SUPPORTED_LANGUAGES else []):
            if value not in languages:
                languages.append(value)
        rows.append({
            "speaker": speaker,
            "transcript_hypothesis": text,
            "languages": languages,
            "whisper_status": result.get("status"),
            "whisper_detected_language": detected if detected in SUPPORTED_LANGUAGES else None,
            "whisper_detected_language_code": result.get("detected_language_code"),
            "whisper_script_languages": scripts,
            "role": "ASR hypothesis from compact diarized turns cropped from the original waveform",
        })
    return rows

def choose_per_speaker_indic_routes(
    speaker_transcripts: list[dict[str, Any]],
    adapter_languages: list[str],
    indic_mode: str,
) -> dict[str, list[str]]:
    """Choose native-language checks using Whisper LID + script + trained-adapter evidence.

    Crucially, Latin-script Whisper output is not treated as proof of English. Whisper's own language
    token can still route Hindi/Telugu even when the decoded text is romanized or badly scripted.
    """
    routes: dict[str, list[str]] = {}
    adapter_names = {str(value).strip().title() for value in adapter_languages}
    adapter_indic = [code for language, code in LANG_TO_CODE.items() if language in adapter_names]

    for row in speaker_transcripts:
        speaker = _clean(row.get("speaker"))
        if not speaker:
            continue
        if indic_mode == "Off":
            routes[speaker] = []
            continue
        if indic_mode == "Telugu":
            routes[speaker] = ["te"]
            continue
        if indic_mode == "Hindi":
            routes[speaker] = ["hi"]
            continue

        text = _clean(row.get("transcript_hypothesis"))
        scripts = set(_script_languages(text))
        detected = _clean(row.get("whisper_detected_language")).title()
        selected: list[str] = []
        if "Telugu" in scripts or detected == "Telugu":
            selected.append("te")
        if "Hindi" in scripts or detected == "Hindi":
            selected.append("hi")

        # If Whisper's surface text looks English/Latin but the trained DHVANI audio pass identifies
        # an Indic language, run that native recognizer instead of prematurely declaring English.
        if not selected:
            selected.extend(adapter_indic)

        routes[speaker] = list(dict.fromkeys(selected))
    return routes

def _valid_native_hypothesis(language: str, text: str) -> bool:
    text = _clean(text)
    if len(text) < 3:
        return False
    if language == "Telugu":
        native = len(re.findall(r"[\u0C00-\u0C7F]", text))
    else:
        native = len(re.findall(r"[\u0900-\u097F]", text))
    if native < 4:
        return False
    tokens = text.split()
    if len(tokens) >= 4 and len(set(tokens)) <= max(1, len(tokens) // 3):
        return False
    return True


def resolve_multilingual_transcripts(
    speaker_transcripts: list[dict[str, Any]],
    per_speaker_indic: dict[str, list[dict[str, Any]]],
    adapter_languages: list[str] | None = None,
    indic_mode: str = "Auto",
) -> list[dict[str, Any]]:
    """Resolve Whisper + IndicConformer without letting a Latin-script Whisper error lock out Indic ASR.

    Evidence order:
    1. Explicit user language mode, when selected, is a routing instruction rather than a semantic claim.
    2. Whisper's hidden language token is stronger language evidence than the script of its decoded text.
    3. The trained DHVANI adapter may corroborate one native language.
    4. Forced Indic output is accepted only if it passes native-script/degeneracy checks.

    Code-switched cases retain competing hypotheses rather than concatenating them into fake text.
    """
    adapter_names = {str(value).strip().title() for value in (adapter_languages or []) if str(value).strip().title() in SUPPORTED_LANGUAGES}
    adapter_native = {value for value in adapter_names if value in {"Hindi", "Telugu"}}
    manual_target = "Hindi" if indic_mode == "Hindi" else "Telugu" if indic_mode == "Telugu" else None

    resolved: list[dict[str, Any]] = []
    for raw in speaker_transcripts:
        row = dict(raw)
        speaker = _clean(row.get("speaker"))
        whisper_text = _clean(row.get("transcript_hypothesis"))
        whisper_scripts = set(_script_languages(whisper_text))
        whisper_detected = _clean(row.get("whisper_detected_language")).title()
        declared = {value for value in (row.get("languages") or []) if value in SUPPORTED_LANGUAGES}
        primary_languages = set(whisper_scripts) | declared
        if whisper_detected in SUPPORTED_LANGUAGES:
            primary_languages.add(whisper_detected)

        indic_rows = list(per_speaker_indic.get(speaker) or [])
        valid_indic: list[dict[str, Any]] = []
        for item in indic_rows:
            language = str(item.get("language") or "").strip().title()
            text = _clean(item.get("text_hypothesis"))
            if language in {"Hindi", "Telugu"} and _valid_native_hypothesis(language, text):
                valid_indic.append({**item, "language": language, "text_hypothesis": text})

        by_language = {item["language"]: item for item in valid_indic}
        selected_text = whisper_text
        source = "whisper"
        resolved_languages = set(primary_languages)
        rescue_reason = None

        preferred_language: str | None = None
        if manual_target and manual_target in by_language:
            preferred_language = manual_target
            rescue_reason = "explicit_language_mode"
        elif whisper_detected in {"Hindi", "Telugu"} and whisper_detected in by_language:
            # The model may correctly detect Hindi/Telugu but decode poor Latin/incorrect-script text.
            native_script_present = whisper_detected in whisper_scripts
            if not native_script_present:
                preferred_language = whisper_detected
                rescue_reason = "whisper_language_token_native_but_surface_script_mismatch"
        elif len(adapter_native) == 1:
            only_native = next(iter(adapter_native))
            if only_native in by_language:
                # If the trained audio model says one native language and Whisper only produced Latin/English,
                # let a valid native recognizer rescue it. Do not do this when the adapter itself says English
                # too; that may be a genuine code-switched utterance, so preserve both hypotheses instead.
                if "English" not in adapter_names:
                    preferred_language = only_native
                    rescue_reason = "trained_dhvani_native_language_corroboration"

        if preferred_language:
            preferred = by_language[preferred_language]
            selected_text = preferred["text_hypothesis"]
            resolved_languages = {preferred_language}
            # Keep an independently supported English component for explicit/manual code-switch cases only.
            if "English" in adapter_names and len(re.findall(r"\b[A-Za-z][A-Za-z'\-]*\b", whisper_text)) >= 2:
                resolved_languages.add("English")
            source = f"indicconformer_{preferred_language.casefold()}_rescue"

        # If both English and one Indic language are independently indicated, retain both languages but do
        # not manufacture a merged transcript. The contextual semantic stage may inspect the alternatives.
        code_switching = False
        if len(whisper_scripts) >= 2:
            code_switching = True
        elif "English" in adapter_names and bool(adapter_native) and valid_indic:
            code_switching = True
            resolved_languages.update({"English"} | adapter_native)
        elif bool(row.get("code_switching")) and len(primary_languages) >= 2:
            code_switching = True

        alternatives = []
        if whisper_text:
            alternatives.append({"source": "whisper", "language": whisper_detected or None, "text": whisper_text})
        for item in valid_indic:
            alternatives.append({"source": "indicconformer", "language": item["language"], "text": item["text_hypothesis"]})

        row["whisper_transcript_hypothesis"] = whisper_text
        row["transcript_hypothesis"] = selected_text
        row["languages"] = [language for language in SUPPORTED_LANGUAGES if language in resolved_languages]
        row["code_switching"] = bool(code_switching)
        row["indic_hypotheses"] = valid_indic
        row["asr_alternatives"] = alternatives
        row["asr_resolution_source"] = source
        row["asr_rescue_reason"] = rescue_reason
        row["transcript_policy"] = (
            "Whisper language-token evidence, native-script evidence and trained-DHVANI language cues are "
            "reconciled conservatively. A Latin-script Whisper output cannot by itself block a validated "
            "Hindi/Telugu rescue; competing code-switch hypotheses remain separate for audit."
        )
        resolved.append(row)
    return resolved

def aggregate_indic_evidence(per_speaker_indic: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    hypotheses: list[dict[str, Any]] = []
    for speaker, rows in per_speaker_indic.items():
        for row in rows:
            hypotheses.append({"speaker": speaker, **row})
    return {
        "status": "completed" if hypotheses else "skipped",
        "hypotheses": hypotheses,
        "role": "per-speaker native-script cross-check; forced-language hypotheses are filtered before resolution",
    }


def _concat_speaker_audio(audio: np.ndarray, turns: list[dict[str, Any]], speaker: str) -> np.ndarray:
    chunks: list[np.ndarray] = []
    silence = np.zeros(int(0.08 * SAMPLE_RATE), dtype=np.float32)
    for turn in turns:
        if _clean(turn.get("speaker")) != speaker:
            continue
        chunk = _crop(audio, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0))
        if chunk.size:
            chunks.extend([chunk, silence])
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


def _read_audio_file(path: Path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if int(sample_rate) != SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), SAMPLE_RATE)
        waveform = resample_poly(
            waveform,
            SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32)
    return waveform.reshape(-1)


def _profile_files(root: Path) -> dict[str, list[Path]]:
    profiles: dict[str, list[Path]] = {}
    if not root.is_dir():
        return profiles
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in {".wav", ".flac", ".ogg"}:
            continue
        if path.parent != root:
            identity = path.parent.name.strip()
        else:
            identity = re.split(r"__|--|_ref\d*$", path.stem, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if identity:
            profiles.setdefault(identity, []).append(path)
    return profiles


def identify_known_speakers(
    audio: np.ndarray,
    turns: list[dict[str, Any]],
    profiles_root: Path,
    enabled: bool = True,
    threshold: float = 0.86,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    if not enabled:
        return {"status": "disabled", "matches": {}, "profiles_root": str(profiles_root)}

    profiles = _profile_files(profiles_root)
    if not profiles:
        return {
            "status": "no_profiles",
            "matches": {},
            "profiles_root": str(profiles_root),
            "instruction": "Add reference audio under speaker_profiles/<Name>/*.wav to enable known-speaker matching.",
        }

    speakers = sorted({_clean(row.get("speaker")) for row in turns if _clean(row.get("speaker"))})
    speaker_audio = {speaker: _concat_speaker_audio(audio, turns, speaker) for speaker in speakers}
    speaker_audio = {speaker: waveform for speaker, waveform in speaker_audio.items() if waveform.size >= int(0.6 * SAMPLE_RATE)}
    if not speaker_audio:
        return {"status": "insufficient_audio", "matches": {}, "profiles_root": str(profiles_root)}

    names: list[str] = []
    profile_waveforms: list[np.ndarray] = []
    for identity, files in profiles.items():
        chunks = []
        for path in files:
            try:
                waveform = _read_audio_file(path)
            except Exception:
                continue
            if waveform.size:
                chunks.append(waveform[: int(12 * SAMPLE_RATE)])
        if chunks:
            profile_waveforms.append(np.concatenate(chunks))
            names.append(identity)

    if not profile_waveforms:
        return {"status": "profile_read_failed", "matches": {}, "profiles_root": str(profiles_root)}

    profile_embeddings = _embed_waveforms(profile_waveforms, prefer_cuda=prefer_cuda)
    speaker_names = list(speaker_audio)
    speaker_embeddings = _embed_waveforms([speaker_audio[name] for name in speaker_names], prefer_cuda=prefer_cuda)

    matches: dict[str, Any] = {}
    for speaker, embedding in zip(speaker_names, speaker_embeddings):
        scores = [(_cosine(embedding, profile_embedding), identity) for profile_embedding, identity in zip(profile_embeddings, names)]
        scores.sort(reverse=True)
        best_score, best_identity = scores[0]
        if best_score >= threshold:
            matches[speaker] = {
                "identity": best_identity,
                "similarity": round(best_score, 3),
                "status": "matched",
            }
        else:
            matches[speaker] = {
                "identity": None,
                "similarity": round(best_score, 3),
                "closest_profile": best_identity,
                "status": "unknown",
            }

    return {
        "status": "completed",
        "model": DEFAULT_SPEAKER_EMBEDDING_MODEL,
        "threshold": round(float(threshold), 3),
        "profiles_root": str(profiles_root),
        "matches": matches,
        "policy": "Known identity is audit metadata only and is not injected into the scene Overview.",
    }



def build_foreground_context_layers(
    audio: np.ndarray,
    turns: list[dict[str, Any]],
    prominence: dict[str, dict[str, Any]],
    *,
    foreground_suppression: float = 0.86,
    fade_seconds: float = 0.035,
) -> dict[str, Any]:
    """Extract foreground speech first, then analyse what remains as context.

    This is intentionally a soft, reconstruction-safe mask rather than hard source separation.
    Foreground speakers are selected by the already-computed prominence layer.  Background
    and uncertain speakers remain in the context residual, so distant conversation can be
    described as social/acoustic context instead of being erased.  A small residual floor is
    preserved inside foreground intervals so overlapping non-speech sounds such as chair
    movement, claps, typing, or impacts are still audible to the background expert.
    """
    waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = int(waveform.size)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return {
            "method": "foreground_suppression_context_residual",
            "foreground_speech_layer": empty,
            "context_residual_layer": empty,
            "background_speech_layer": empty,
            "uncertain_speech_layer": empty,
            "foreground_mask_coverage": 0.0,
            "context_policy": "No usable audio was available.",
        }

    foreground_speakers = {speaker for speaker, row in prominence.items() if row.get("role") == "foreground"}
    background_speakers = {speaker for speaker, row in prominence.items() if row.get("role") == "background"}
    uncertain_speakers = {speaker for speaker, row in prominence.items() if row.get("role") == "uncertain"}

    fg_mask = np.zeros(n, dtype=np.float32)
    bg_mask = np.zeros(n, dtype=np.float32)
    un_mask = np.zeros(n, dtype=np.float32)
    fade = max(1, int(float(fade_seconds) * SAMPLE_RATE))

    def add_soft(mask: np.ndarray, start: float, end: float) -> None:
        a = max(0, min(n, int(round(float(start) * SAMPLE_RATE))))
        b = max(a, min(n, int(round(float(end) * SAMPLE_RATE))))
        if b <= a:
            return
        length = b - a
        window = np.ones(length, dtype=np.float32)
        ramp = min(fade, max(1, length // 2))
        if ramp > 1:
            up = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            window[:ramp] = np.maximum(window[:ramp], up)
            window[-ramp:] = np.minimum(window[-ramp:], up[::-1])
        mask[a:b] = np.maximum(mask[a:b], window)

    for turn in turns:
        speaker = _clean(turn.get("speaker"))
        if not speaker:
            continue
        if speaker in foreground_speakers:
            add_soft(fg_mask, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0))
        elif speaker in background_speakers:
            add_soft(bg_mask, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0))
        elif speaker in uncertain_speakers:
            add_soft(un_mask, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0))
        else:
            # Unknown role: keep it out of the foreground and preserve it in the context residual.
            add_soft(un_mask, turn.get("start_seconds", 0.0), turn.get("end_seconds", 0.0))

    fg_mask = np.clip(fg_mask, 0.0, 1.0)
    bg_mask = np.clip(bg_mask * (1.0 - 0.65 * fg_mask), 0.0, 1.0)
    un_mask = np.clip(un_mask * (1.0 - 0.65 * fg_mask), 0.0, 1.0)

    suppression = max(0.0, min(0.95, float(foreground_suppression)))
    context_gain = np.clip(1.0 - suppression * fg_mask, 0.08, 1.0).astype(np.float32)
    foreground = (waveform * fg_mask).astype(np.float32, copy=False)
    context = (waveform * context_gain).astype(np.float32, copy=False)
    background_speech = (waveform * bg_mask).astype(np.float32, copy=False)
    uncertain_speech = (waveform * un_mask).astype(np.float32, copy=False)

    return {
        "method": "prominence_first_foreground_suppression_context_residual",
        "foreground_speech_layer": foreground,
        "context_residual_layer": context,
        "background_speech_layer": background_speech,
        "uncertain_speech_layer": uncertain_speech,
        "foreground_mask_coverage": round(float(np.mean(fg_mask > 0.05)), 4),
        "foreground_speakers": sorted(foreground_speakers),
        "background_speakers": sorted(background_speakers),
        "uncertain_speakers": sorted(uncertain_speakers),
        "context_policy": (
            "Foreground speech is softly suppressed rather than hard-deleted. Background voices "
            "and environmental sounds remain in the residual so they can enrich the scene context."
        ),
        "reconstruction_policy": "original ~= foreground_speech_layer + context_residual_layer only qualitatively; this is not oracle source separation.",
    }

def build_resolved_speech_scene(
    diarization: dict[str, Any],
    transcripts: list[dict[str, Any]],
    prominence: dict[str, dict[str, Any]],
    diarizer_consensus: dict[str, Any] | None = None,
) -> dict[str, Any]:
    diarizer_consensus = diarizer_consensus or {}
    turns = list(diarization.get("exclusive_speaker_turns") or [])

    foreground = [speaker for speaker, row in prominence.items() if row.get("role") == "foreground"]
    background = [speaker for speaker, row in prominence.items() if row.get("role") == "background"]
    uncertain = [speaker for speaker, row in prominence.items() if row.get("role") == "uncertain"]

    fg_seconds = {speaker: float(prominence[speaker].get("speaking_seconds") or 0.0) for speaker in foreground}
    total_fg = sum(fg_seconds.values())
    dominant_share = max(fg_seconds.values(), default=0.0) / max(total_fg, 1e-6)

    if len(foreground) == 0:
        interaction = "foreground speaker structure is uncertain"
    elif len(foreground) == 1:
        interaction = "single foreground speaker / monologue-like activity"
    elif dominant_share >= 0.68:
        interaction = "one dominant foreground speaker with shorter responses from another speaker"
    else:
        interaction = "multi-speaker foreground conversation or discussion"

    transcript_by_speaker = {_clean(row.get("speaker")): row for row in transcripts if _clean(row.get("speaker"))}
    foreground_semantics: list[dict[str, Any]] = []
    provisional_semantics: list[dict[str, Any]] = []
    languages: set[str] = set()
    code_switching = False

    # Only use the ASR fallback as foreground when diarization truly produced no usable turns.
    # If turns exist and were deliberately classified background, never promote them to foreground.
    diarization_unavailable = not turns or str(diarization.get("status") or "").casefold() == "failed"
    if not foreground and not uncertain and diarization_unavailable and transcripts:
        fallback_speakers = [
            _clean(row.get("speaker")) for row in transcripts
            if _clean(row.get("speaker")) and _clean(row.get("transcript_hypothesis"))
        ]
        if fallback_speakers:
            foreground = fallback_speakers[:1]
            interaction = "single foreground speaker recovered by ASR because diarization was unavailable"

    for speaker in foreground:
        row = transcript_by_speaker.get(speaker) or {}
        text = _clean(row.get("transcript_hypothesis"))
        row_languages = [value for value in row.get("languages") or [] if value in SUPPORTED_LANGUAGES]
        languages.update(row_languages)
        code_switching = code_switching or bool(row.get("code_switching"))
        if text:
            foreground_semantics.append({
                "speaker": speaker,
                "role": "foreground",
                "activity": "dominant" if fg_seconds and fg_seconds.get(speaker, 0.0) == max(fg_seconds.values(), default=-1.0) else "participant",
                "languages": row_languages,
                "text_hypothesis": " ".join(text.split()[:90]),
                "asr_alternatives": list(row.get("asr_alternatives") or [])[:4],
                "asr_resolution_source": row.get("asr_resolution_source"),
            })

    # Uncertain speakers are visible as provisional evidence only. They never share authority with
    # established foreground speech and are ignored whenever foreground semantics are available.
    for speaker in uncertain:
        row = transcript_by_speaker.get(speaker) or {}
        text = _clean(row.get("transcript_hypothesis"))
        row_languages = [value for value in row.get("languages") or [] if value in SUPPORTED_LANGUAGES]
        if text:
            provisional_semantics.append({
                "speaker": speaker,
                "role": "uncertain",
                "languages": row_languages,
                "text_hypothesis": " ".join(text.split()[:70]),
                "asr_alternatives": list(row.get("asr_alternatives") or [])[:4],
                "asr_resolution_source": row.get("asr_resolution_source"),
            })

    overlap_intervals = list(diarization.get("overlap_intervals") or [])
    refinement_meta = diarization.get("speaker_refinement") if isinstance(diarization.get("speaker_refinement"), dict) else {}
    refinement_conf = str(refinement_meta.get("speaker_count_confidence") or "low").casefold()
    verifier_conf = str(diarizer_consensus.get("agreement") or "").casefold()
    if verifier_conf == "high" and refinement_conf in {"medium", "high"}:
        speaker_count_confidence = "high"
    elif verifier_conf == "low":
        speaker_count_confidence = "low"
    elif refinement_conf in {"high", "medium", "low"}:
        speaker_count_confidence = refinement_conf
    else:
        speaker_count_confidence = "low"

    return {
        "foreground_speakers": len(foreground),
        "background_speech_present": bool(background),
        "uncertain_speaker_count": len(uncertain),
        "interaction": interaction,
        "overlap_present": bool(overlap_intervals),
        "overlap_interval_count": len(overlap_intervals),
        "languages": [language for language in SUPPORTED_LANGUAGES if language in languages],
        "code_switching": bool(code_switching),
        "speaker_count_confidence": speaker_count_confidence,
        "raw_pyannote_speaker_count": int(refinement_meta.get("source_speaker_count") or diarization.get("raw_pyannote_speaker_count") or diarization.get("speakers_detected") or 0),
        "resolved_speaker_count": int(diarization.get("speakers_detected") or 0),
        "speaker_resolution_changed_count": bool(refinement_meta.get("speaker_count_changed")),
        "speaker_resolution_merge_evidence": list(refinement_meta.get("merge_decisions") or []),
        "foreground_semantic_hypotheses": foreground_semantics,
        "provisional_semantic_hypotheses": provisional_semantics,
        "role_summary": {
            "foreground": len(foreground),
            "background": len(background),
            "uncertain": len(uncertain),
        },
        "policy": (
            "Foreground speech has lexical authority. Uncertain speech is provisional and cannot override "
            "foreground meaning. Background speech contributes presence/activity only, never lexical scene meaning."
        ),
    }

