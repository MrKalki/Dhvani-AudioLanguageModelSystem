"""Efficient residual-background recognition for DHVANI.

This module intentionally keeps the expensive scene reasoner simple.  It turns
raw residual audio into a compact set of canonical, time-aligned environmental
events using the already-loaded AST expert.

Design goals:
- skip acoustically empty regions;
- batch AST windows instead of one forward pass per window;
- use multiple time scales only where useful;
- merge AudioSet near-synonyms into stable event families;
- require persistence/repetition for continuous ambience;
- require stronger evidence for one-off transient events;
- expose raw detections for audit, but only canonical admitted events to Qwen.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class BackgroundConfig:
    min_classifier_score: float = 0.10
    batch_size: int = 8
    multiscale: bool = True
    max_scene_events: int = 4
    top_k_per_window: int = 8


VOICE_TERMS = (
    "speech", "conversation", "chatter", "babbling", "narration", "crowd",
    "whisper", "talking", "voice", "speaking", "children playing",
)

# Order matters: more specific families go before generic ones.
FAMILY_RULES: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    (
        "mechanical_ambience",
        (
            "mechanical fan", "fan", "air conditioning", "air conditioner",
            "ventilation", "hum", "mains hum", "white noise",
        ),
        "continuous mechanical ambience",
        "continuous",
    ),
    (
        "keyboard_typing",
        ("typing", "computer keyboard", "typewriter", "keyboard"),
        "typing or keyboard activity",
        "transient",
    ),
    (
        "footsteps_movement",
        ("footsteps", "walk", "walking", "shuffle", "shuffling", "movement"),
        "footsteps or nearby movement",
        "transient",
    ),
    (
        "chair_furniture",
        ("chair", "furniture", "creak", "scrape", "sliding", "drawer"),
        "chair or furniture movement",
        "transient",
    ),
    (
        "door",
        ("door", "knock", "knocking"),
        "door or knock sound",
        "transient",
    ),
    (
        "impact",
        ("impact", "thump", "bang", "slam", "tap", "click", "clap", "crash"),
        "brief impact sound",
        "transient",
    ),
    (
        "human_vocal_non_speech",
        (
            "throat clearing", "throat clear", "cough", "coughing",
            "sneeze", "sneezing", "sniff", "sniffing", "sigh", "hiccup",
        ),
        "brief non-speech human vocal sound",
        "transient",
    ),
    (
        "traffic_vehicle",
        (
            "traffic", "vehicle", "car", "truck", "bus", "motorcycle", "motor vehicle",
            "road", "engine", "engine idling", "horn", "siren",
        ),
        "traffic or vehicle activity",
        "mixed",
    ),
    (
        "music",
        ("music", "singing", "song", "musical instrument"),
        "music",
        "continuous",
    ),
    (
        "bird_animal",
        ("bird", "chirp", "tweet", "dog", "bark", "cat", "meow", "animal",
         "bleat", "sheep", "goat", "livestock"),
        "animal or bird sound",
        "transient",
    ),
    (
        "water_weather",
        ("rain", "water", "stream", "drip", "thunder", "wind", "weather"),
        "weather or water ambience",
        "mixed",
    ),
    (
        "electronic_alert",
        ("telephone", "ringtone", "alarm", "beep", "electronic", "notification"),
        "electronic alert or tone",
        "transient",
    ),
)

CONTINUOUS_FAMILIES = {"mechanical_ambience", "music"}
TRANSIENT_FAMILIES = {
    "keyboard_typing", "footsteps_movement", "chair_furniture", "door",
    "impact", "human_vocal_non_speech", "bird_animal", "electronic_alert",
}

# These labels have strong learned location associations (farm, road, emergency, etc.).
# A single classifier window must never be enough to let them steer scene interpretation.
SEMANTICALLY_SPECIFIC_FAMILIES = {
    "bird_animal", "traffic_vehicle", "electronic_alert", "water_weather",
}

# These can enrich a scene, but AST alone should not turn them into a precise source claim.
CAUTIOUS_SOURCE_FAMILIES = {"human_vocal_non_speech"}

# Context-only families must never be used to infer a physical setting.
CONTEXT_ONLY_FAMILIES = {"human_vocal_non_speech"}


def _clean_label(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _label_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _clean_label(value).casefold()).strip()


def is_voice_like(label: str) -> bool:
    key = _label_key(label)
    return any(term in key for term in VOICE_TERMS)


def canonical_family(label: str) -> tuple[str, str, str]:
    key = _label_key(label)
    for family, terms, display, behavior in FAMILY_RULES:
        if any(term in key for term in terms):
            return family, display, behavior
    # Unknown AudioSet labels are preserved, but are forced through stronger gates.
    compact = re.sub(r"[^a-z0-9]+", "_", key).strip("_") or "other_audio_event"
    return f"other::{compact}", _clean_label(label), "unknown"


def describe_background_event(item: dict[str, Any]) -> dict[str, Any]:
    """Turn an admitted canonical event into cautious human-level acoustic language.

    This does not change event admission or invent a source. It only verbalizes the
    already-resolved family, temporal behavior and recurrence in a form useful to
    the scene narrator.
    """
    family = str(item.get("event_family") or item.get("category") or "").strip()
    behavior = str(item.get("behavior") or "unknown").strip().casefold()
    persistence = max(0.0, min(1.0, float(item.get("temporal_persistence") or 0.0)))
    groups = max(1, int(item.get("independent_support_groups") or 1))

    source_phrases = {
        "mechanical_ambience": "fan-, ventilation-, or hum-like mechanical ambience",
        "keyboard_typing": "typing or keyboard-like tapping",
        "footsteps_movement": "footstep- or movement-like sounds",
        "chair_furniture": "chair or furniture movement",
        "door": "a door- or knock-like sound",
        "impact": "brief tapping, thumping, or impact-like sounds",
        "human_vocal_non_speech": "a brief non-speech human vocal sound",
        "traffic_vehicle": "vehicle- or traffic-like noise",
        "music": "music",
        "bird_animal": "animal- or bird-like sound",
        "water_weather": "weather- or water-like ambience",
        "electronic_alert": "an electronic alert or tone",
    }
    source = source_phrases.get(family)
    if not source:
        label = _clean_label(item.get("label") or "background sound")
        source = f"{label}-like background sound" if label else "background sound"

    if behavior == "continuous":
        if persistence >= 0.65:
            temporal = "continues through much of the clip"
            pattern = "persistent ambience"
        elif persistence >= 0.30:
            temporal = "remains audible for a substantial part of the clip"
            pattern = "sustained ambience"
        else:
            temporal = "is intermittently audible"
            pattern = "intermittent ambience"
    elif behavior == "transient":
        if groups >= 3:
            temporal = "recurs several times"
            pattern = "repeated brief activity"
        elif groups == 2:
            temporal = "appears more than once"
            pattern = "repeated brief activity"
        else:
            temporal = "is briefly audible"
            pattern = "brief transient activity"
    elif behavior == "mixed":
        if persistence >= 0.50:
            temporal = "remains present across a sizeable part of the clip"
            pattern = "sustained mixed activity"
        elif groups >= 2:
            temporal = "appears intermittently more than once"
            pattern = "intermittent mixed activity"
        else:
            temporal = "is intermittently audible"
            pattern = "intermittent activity"
    else:
        temporal = "is audible in the background"
        pattern = "background activity"

    # Semantically specific families stay explicitly cautious even after admission.
    cautious = (
        family in SEMANTICALLY_SPECIFIC_FAMILIES
        or family in CAUTIOUS_SOURCE_FAMILIES
        or family.startswith("other::")
    )
    if cautious:
        description = f"{source.capitalize()} {temporal}; the sound character is suggestive rather than a precise source identification."
    else:
        description = f"{source.capitalize()} {temporal}."

    return {
        "narrative_description": description,
        "activity_pattern": pattern,
        "source_character": source,
        "source_identification_policy": "cautious" if cautious else "canonical_family",
    }


def _frame_rms(audio: np.ndarray, frame_seconds: float = 0.25) -> np.ndarray:
    frame = max(1, int(frame_seconds * SAMPLE_RATE))
    count = int(math.ceil(max(1, audio.size) / frame))
    padded = np.pad(audio.astype(np.float32), (0, max(0, count * frame - audio.size)))
    frames = padded.reshape(count, frame)
    return np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)


def _window_descriptor(audio: np.ndarray, start: int, end: int, scale: str) -> dict[str, Any]:
    segment = audio[start:end]
    rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64)) + 1e-12)) if segment.size else 0.0
    return {
        "start_sample": int(start),
        "end_sample": int(end),
        "start_seconds": round(start / SAMPLE_RATE, 3),
        "end_seconds": round(end / SAMPLE_RATE, 3),
        "scale": scale,
        "rms": rms,
        "audio": segment.astype(np.float32, copy=False),
    }


def build_candidate_windows(audio: np.ndarray, multiscale: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a small useful set of windows and skip acoustically empty ones."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return [], {"reason": "empty_audio", "windows_considered": 0, "windows_skipped": 0}

    overall_rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4 or overall_rms < 3e-5:
        return [], {
            "reason": "residual_below_activity_floor",
            "overall_rms": round(overall_rms, 7),
            "peak": round(peak, 7),
            "windows_considered": 0,
            "windows_skipped": 0,
        }

    duration = audio.size / SAMPLE_RATE
    windows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    considered = 0
    skipped = 0

    def add_grid(seconds: float, hop: float, scale: str, activity_ratio: float) -> None:
        nonlocal considered, skipped
        size = max(1, int(seconds * SAMPLE_RATE))
        hop_size = max(1, int(hop * SAMPLE_RATE))
        if audio.size <= size:
            starts = [0]
        else:
            starts = list(range(0, max(1, audio.size - size + 1), hop_size))
            final = max(0, audio.size - size)
            if not starts or starts[-1] != final:
                starts.append(final)
        for start in starts:
            end = min(audio.size, start + size)
            considered += 1
            descriptor = _window_descriptor(audio, start, end, scale)
            # Relative gate preserves quiet continuous fans while dropping empty separated regions.
            floor = max(2e-5, overall_rms * activity_ratio)
            if descriptor["rms"] < floor:
                skipped += 1
                continue
            key = (start, end)
            if key not in seen:
                seen.add(key)
                windows.append(descriptor)

    # Long windows are the backbone for ambience/persistence.
    add_grid(4.0, 2.0, "context_4s", 0.28)

    if multiscale and duration > 2.0:
        # Only create short windows around conspicuous energy changes. This catches knocks,
        # footsteps and chair movement without doubling inference across the whole clip.
        rms = _frame_rms(audio, 0.25)
        med = float(np.median(rms)) + 1e-9
        delta = np.abs(np.diff(rms, prepend=rms[0]))
        transient_indices = np.where((rms > med * 1.7) | (delta > med * 0.8))[0]
        chosen: list[int] = []
        for idx in transient_indices.tolist():
            if not chosen or idx - chosen[-1] >= 3:
                chosen.append(idx)
        short_size = int(1.5 * SAMPLE_RATE)
        for idx in chosen[:8]:
            center = int((idx + 0.5) * 0.25 * SAMPLE_RATE)
            start = max(0, min(audio.size - 1, center - short_size // 2))
            end = min(audio.size, start + short_size)
            start = max(0, end - short_size)
            considered += 1
            descriptor = _window_descriptor(audio, start, end, "transient_1p5s")
            if descriptor["rms"] < max(3e-5, overall_rms * 0.45):
                skipped += 1
                continue
            key = (start, end)
            if key not in seen:
                seen.add(key)
                windows.append(descriptor)

    windows.sort(key=lambda row: (row["start_sample"], row["end_sample"]))
    return windows, {
        "reason": "ok",
        "overall_rms": round(overall_rms, 7),
        "peak": round(peak, 7),
        "windows_considered": considered,
        "windows_skipped": skipped,
        "windows_classified": len(windows),
    }


def _batch_ast(
    windows: list[dict[str, Any]],
    sound_bundle: dict[str, Any],
    config: BackgroundConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    torch = sound_bundle["torch"]
    model = sound_bundle["model"]
    extractor = sound_bundle["extractor"]
    detections: list[dict[str, Any]] = []
    batch_calls = 0
    fallback_single_calls = 0

    for offset in range(0, len(windows), max(1, config.batch_size)):
        batch = windows[offset : offset + max(1, config.batch_size)]
        waveforms = [row["audio"] for row in batch]
        try:
            inputs = extractor(
                waveforms,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding=True,
            )
            with torch.inference_mode():
                logits = model(**{key: value.to("cpu") for key, value in dict(inputs).items()}).logits
            batch_calls += 1
            probabilities = torch.sigmoid(logits)
            for row_index, window in enumerate(batch):
                vector = probabilities[row_index]
                values, indices = torch.topk(vector, k=min(config.top_k_per_window, vector.numel()))
                for score, index in zip(values.tolist(), indices.tolist()):
                    if float(score) < config.min_classifier_score:
                        continue
                    label = str(model.config.id2label[int(index)])
                    if is_voice_like(label):
                        continue
                    family, display, behavior = canonical_family(label)
                    detections.append({
                        "label": label,
                        "family": family,
                        "family_label": display,
                        "behavior": behavior,
                        "score": float(score),
                        "start_seconds": window["start_seconds"],
                        "end_seconds": window["end_seconds"],
                        "scale": window["scale"],
                    })
        except Exception:
            # Some older feature-extractor versions are finicky about list batching.
            # Fall back safely rather than breaking the demo.
            for window in batch:
                inputs = extractor(window["audio"], sampling_rate=SAMPLE_RATE, return_tensors="pt")
                with torch.inference_mode():
                    logits = model(**{key: value.to("cpu") for key, value in dict(inputs).items()}).logits[0]
                fallback_single_calls += 1
                probabilities = torch.sigmoid(logits)
                values, indices = torch.topk(probabilities, k=min(config.top_k_per_window, probabilities.numel()))
                for score, index in zip(values.tolist(), indices.tolist()):
                    if float(score) < config.min_classifier_score:
                        continue
                    label = str(model.config.id2label[int(index)])
                    if is_voice_like(label):
                        continue
                    family, display, behavior = canonical_family(label)
                    detections.append({
                        "label": label,
                        "family": family,
                        "family_label": display,
                        "behavior": behavior,
                        "score": float(score),
                        "start_seconds": window["start_seconds"],
                        "end_seconds": window["end_seconds"],
                        "scale": window["scale"],
                    })

    return detections, {
        "batched_forward_calls": batch_calls,
        "single_window_fallback_calls": fallback_single_calls,
    }


def _merge_family_detections(detections: list[dict[str, Any]], clip_duration: float) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in detections:
        grouped.setdefault(str(row["family"]), []).append(row)

    merged: list[dict[str, Any]] = []
    for family, rows in grouped.items():
        rows.sort(key=lambda row: (float(row["start_seconds"]), float(row["end_seconds"])))
        behavior = str(rows[0].get("behavior") or "unknown")
        max_gap = 2.25 if behavior == "continuous" else 0.9 if behavior == "transient" else 1.5
        clusters: list[list[dict[str, Any]]] = []
        for row in rows:
            if not clusters:
                clusters.append([row])
                continue
            previous_end = max(float(item["end_seconds"]) for item in clusters[-1])
            if float(row["start_seconds"]) <= previous_end + max_gap:
                clusters[-1].append(row)
            else:
                clusters.append([row])

        for cluster in clusters:
            scores = [float(row["score"]) for row in cluster]
            labels: dict[str, list[float]] = {}
            scales: set[str] = set()
            for row in cluster:
                labels.setdefault(str(row["label"]), []).append(float(row["score"]))
                scales.add(str(row.get("scale") or ""))
            best_raw = max(labels, key=lambda name: max(labels[name]))
            start = min(float(row["start_seconds"]) for row in cluster)
            end = max(float(row["end_seconds"]) for row in cluster)
            event_duration = max(0.0, end - start)
            persistence = min(1.0, event_duration / max(0.001, clip_duration))
            hit_count = len(cluster)
            peak = max(scores)
            mean = float(np.mean(scores))
            scale_agreement = min(1.0, len(scales) / 2.0)

            # Overlapping windows from the same AST model are correlated evidence, not independent
            # repetitions. Count support groups by time separation so 0-4, 2-6, 4-8 does not become
            # three independent occurrences of a transient sound.
            intervals = sorted(
                (float(row["start_seconds"]), float(row["end_seconds"]))
                for row in cluster
            )
            independent_intervals: list[tuple[float, float]] = []
            recurrence_gap = 0.50 if behavior == "transient" else 1.00
            for start_i, end_i in intervals:
                if not independent_intervals or start_i >= independent_intervals[-1][1] + recurrence_gap:
                    independent_intervals.append((start_i, end_i))
            independent_support_groups = max(1, len(independent_intervals))
            repeat = min(1.0, independent_support_groups / 3.0)
            contextual_admission = False

            if behavior == "continuous":
                support = 0.48 * peak + 0.17 * mean + 0.20 * persistence + 0.10 * repeat + 0.05 * scale_agreement
                admitted = peak >= 0.58 or (hit_count >= 2 and support >= 0.39 and persistence >= 0.25)
            elif behavior == "transient":
                support = 0.65 * peak + 0.15 * mean + 0.10 * repeat + 0.10 * scale_agreement
                if family in SEMANTICALLY_SPECIFIC_FAMILIES:
                    # Animal/traffic/alert/weather labels can easily hijack a language model's
                    # location inference. Require cross-window/multi-scale corroboration.
                    admitted = (
                        (independent_support_groups >= 2 and peak >= 0.72 and support >= 0.52)
                        or (independent_support_groups >= 3 and peak >= 0.48 and support >= 0.50)
                        or (independent_support_groups == 1 and len(scales) >= 2 and peak >= 0.90)
                    )
                else:
                    admitted = peak >= 0.58 or (hit_count >= 2 and peak >= 0.32 and support >= 0.40)
            else:
                # Unknown labels need stronger evidence so bizarre one-off AudioSet guesses do not
                # become scene facts.  But repeated / multi-scale near-high evidence can still be
                # useful as cautious context instead of being thrown away completely.
                support = 0.72 * peak + 0.13 * mean + 0.10 * repeat + 0.05 * scale_agreement
                regular_admission = peak >= 0.68 or (hit_count >= 3 and peak >= 0.42 and support >= 0.48)
                contextual_admission = (
                    not regular_admission
                    and peak >= 0.58
                    and mean >= 0.34
                    and support >= 0.48
                    and (independent_support_groups >= 2 or len(scales) >= 2)
                )
                admitted = regular_admission or contextual_admission

            if peak >= 0.72 and admitted:
                tier = "strong"
            elif admitted and contextual_admission:
                tier = "contextual_support"
            elif admitted:
                tier = "supporting"
            else:
                tier = "audit_only"

            # Prefer a stable canonical family phrase when several raw labels compete.
            family_label = str(cluster[0].get("family_label") or best_raw)
            if family.startswith("other::"):
                display_label = best_raw
            elif len(labels) == 1 and peak >= 0.72:
                display_label = best_raw
            else:
                display_label = family_label

            event_row = {
                "label": display_label,
                "category": family,
                "event_family": family,
                "behavior": behavior,
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "maximum_score": round(peak, 4),
                "mean_window_score": round(mean, 4),
                "detection_hits": hit_count,
                "independent_support_groups": independent_support_groups,
                "temporal_persistence": round(persistence, 3),
                "support_score": round(float(support), 3),
                "support_tier": tier,
                "raw_model_labels": sorted(labels, key=lambda name: max(labels[name]), reverse=True)[:6],
                "window_scales": sorted(scale for scale in scales if scale),
                "admitted_to_scene": bool(admitted),
                "setting_semantic_risk": "high" if family in SEMANTICALLY_SPECIFIC_FAMILIES else "low",
                "setting_evidence_eligible": bool(
                    admitted
                    and family not in SEMANTICALLY_SPECIFIC_FAMILIES
                    and family not in CONTEXT_ONLY_FAMILIES
                    and tier == "strong"
                ),
                "narrative_role": "secondary_context",
                "contextual_support_only": bool(tier == "contextual_support" or family in CONTEXT_ONLY_FAMILIES),
                # start/end are classifier support-window bounds, NOT exact acoustic event duration.
                "localization_precision": "analysis_window_support",
                "exact_event_duration_established": False,
            }
            event_row.update(describe_background_event(event_row))
            merged.append(event_row)

    merged.sort(
        key=lambda row: (
            row["admitted_to_scene"],
            row["support_tier"] == "strong",
            row["support_score"],
            row["maximum_score"],
        ),
        reverse=True,
    )
    return merged


def analyze_background_residual(
    audio: np.ndarray,
    sound_bundle: dict[str, Any],
    min_score: float = 0.10,
    *,
    batch_size: int = 8,
    multiscale: bool = True,
    max_scene_events: int = 4,
) -> dict[str, Any]:
    config = BackgroundConfig(
        min_classifier_score=float(min_score),
        batch_size=max(1, int(batch_size)),
        multiscale=bool(multiscale),
        max_scene_events=max(1, int(max_scene_events)),
    )
    clip_duration = len(audio) / SAMPLE_RATE if len(audio) else 0.0
    windows, activity = build_candidate_windows(audio, multiscale=config.multiscale)
    if not windows:
        return {
            "status": "completed",
            "model": sound_bundle.get("model_id"),
            "method": "activity-gated multi-scale batched AST with canonical temporal fusion",
            "window_seconds": 4.0,
            "hop_seconds": 2.0,
            "windows": [],
            "raw_detections": [],
            "events": [],
            "scene_background_evidence": [],
            "efficiency": activity,
        }

    detections, inference_stats = _batch_ast(windows, sound_bundle, config)
    events = _merge_family_detections(detections, clip_duration)
    scene_events = [row for row in events if row.get("admitted_to_scene")][: config.max_scene_events]

    efficiency = dict(activity)
    efficiency.update(inference_stats)
    efficiency["raw_detection_count"] = len(detections)
    efficiency["canonical_event_count"] = len(events)
    efficiency["scene_event_count"] = len(scene_events)

    public_windows = [
        {key: value for key, value in row.items() if key != "audio"}
        for row in windows
    ]
    return {
        "status": "completed",
        "model": sound_bundle.get("model_id"),
        "method": "activity-gated multi-scale batched AST with canonical temporal fusion",
        "window_seconds": 4.0,
        "hop_seconds": 2.0,
        "windows": public_windows,
        "raw_detections": detections,
        "events": events,
        "scene_background_evidence": scene_events,
        "efficiency": efficiency,
        "policy": (
            "Raw AudioSet detections are audit data. Only temporally supported canonical events "
            "with category-aware evidence gates are admitted to final scene reasoning."
        ),
    }


def build_background_summary(background_analysis: dict[str, Any]) -> dict[str, Any]:
    selected = [
        row for row in list(background_analysis.get("scene_background_evidence") or [])
        if isinstance(row, dict)
    ]
    return {
        "status": background_analysis.get("status", "completed"),
        "model": background_analysis.get("model"),
        "window_count": len(background_analysis.get("windows") or []),
        "predictions": [
            {
                "label": row.get("label"),
                "score": row.get("maximum_score"),
                "strength": row.get("support_tier"),
                "support_score": row.get("support_score"),
            }
            for row in selected
        ],
        "scene_background_evidence": selected,
        "efficiency": background_analysis.get("efficiency") or {},
        "role": (
            "Strong and cautiously supported canonical context evidence only. Raw classifier alternatives stay audit-only."
        ),
    }
