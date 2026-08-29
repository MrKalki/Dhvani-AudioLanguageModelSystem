from __future__ import annotations

import copy
import gc
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dhvani_studio import dhvani_core as core
from dhvani_studio.defense import (
    TRAINING_PROOF,
    adapter_artifact_proof,
    defense_lines,
    judge_ready_architecture,
)
from dhvani_studio.layered_audio import (
    DEFAULT_DIARIZATION_MODEL,
    SAMPLE_RATE,
    build_audio_scene_graph,
    build_speaker_stems,
    diarization_guided_speech_background_split,
    event_clip,
    layer_summary,
    load_pyannote_pipeline,
    normalize_turns,
    run_loaded_pyannote_diarization,
    transcribe_speaker_stems,
    wav_bytes,
)
from dhvani_studio.background_fusion import (
    analyze_background_residual,
    build_background_summary,
    canonical_family,
)
from dhvani_studio.speaker_fusion import (
    DEFAULT_SORTFORMER_MODEL,
    build_resolved_speech_scene,
    build_foreground_context_layers,
    build_compact_speaker_asr_audio,
    transcribe_compact_speaker_audio,
    choose_per_speaker_indic_routes,
    clear_speaker_fusion_caches,
    compare_diarizers,
    identify_known_speakers,
    refine_pyannote_turns_with_embeddings,
    resolve_multilingual_transcripts,
    run_sortformer_verification,
    score_speaker_prominence,
    aggregate_indic_evidence,
)
from dhvani_studio.review_store import append_review_index, save_review_session


APP_TITLE = "DHVANI Layered Review Studio"
PROJECT_ROOT = Path(__file__).resolve().parent
DECISIONS = ["accept", "reject", "uncertain"]
TRISTATE = ["unknown", "true", "false"]


def tri_to_value(value: str) -> bool | None:
    if value == "true":
        return True
    if value == "false":
        return False
    return None


def value_to_tri(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "unknown"


def clean_text(value: Any) -> str:
    return str(value or "").strip()



def recompute_overlap_intervals(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recompute cross-speaker overlaps from the currently active/corrected turn table."""
    rows = sorted(
        [dict(row) for row in turns if clean_text(row.get("speaker"))],
        key=lambda row: (float(row.get("start_seconds") or 0.0), float(row.get("end_seconds") or 0.0)),
    )
    overlaps: list[dict[str, Any]] = []
    for i, left in enumerate(rows):
        left_start = float(left.get("start_seconds") or 0.0)
        left_end = max(left_start, float(left.get("end_seconds") or left_start))
        for right in rows[i + 1:]:
            right_start = float(right.get("start_seconds") or 0.0)
            if right_start >= left_end:
                break
            if clean_text(left.get("speaker")) == clean_text(right.get("speaker")):
                continue
            right_end = max(right_start, float(right.get("end_seconds") or right_start))
            start = max(left_start, right_start)
            end = min(left_end, right_end)
            if end > start:
                overlaps.append({
                    "start_seconds": round(start, 3),
                    "end_seconds": round(end, 3),
                    "speakers": [clean_text(left.get("speaker")), clean_text(right.get("speaker"))],
                    "source": "recomputed_from_active_turns",
                })
    return overlaps


def _is_voice_like_sound(label: str) -> bool:
    key = re.sub(r"[^a-z0-9]+", "_", clean_text(label).casefold()).strip("_")
    return any(
        token in key
        for token in (
            "speech", "conversation", "chatter", "babbling", "narration",
            "crowd", "whispering", "talking", "voice"
        )
    )


def rank_scene_background_evidence(
    background_analysis: dict[str, Any],
    clip_duration: float,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Choose only persistent, comparatively reliable non-speech evidence for scene reasoning.

    AudioSet scores are ranking signals rather than calibrated probabilities, so selection
    combines the peak score with agreement across overlapping windows and temporal persistence.
    Weak one-window guesses are intentionally kept out of the final scene prompt.
    """
    window_seconds = float(background_analysis.get("window_seconds") or 4.0)
    hop_seconds = float(background_analysis.get("hop_seconds") or 2.0)
    duration = max(0.001, float(clip_duration or 0.0))
    ranked: list[dict[str, Any]] = []

    for event in background_analysis.get("events") or []:
        label = clean_text(event.get("label"))
        if not label or _is_voice_like_sound(label):
            continue

        maximum = max(0.0, min(1.0, float(event.get("maximum_score") or 0.0)))
        mean = max(0.0, min(1.0, float(event.get("mean_window_score") or maximum)))
        start = max(0.0, float(event.get("start_seconds") or 0.0))
        end = max(start, float(event.get("end_seconds") or start))
        event_duration = max(0.0, end - start)
        estimated_hits = max(
            1,
            int(round(max(0.0, event_duration - window_seconds) / max(hop_seconds, 1e-6))) + 1,
        )
        consistency = min(1.0, mean / maximum) if maximum > 1e-8 else 0.0
        repeat_factor = min(1.0, estimated_hits / 4.0)
        persistence = min(1.0, event_duration / max(8.0, duration * 0.60))

        support_score = (
            0.65 * maximum
            + 0.15 * consistency
            + 0.10 * repeat_factor
            + 0.10 * persistence
        )

        # Require either strong absolute evidence or repeated moderate evidence.
        if maximum >= 0.60:
            tier = "strong"
        elif support_score >= 0.42 and maximum >= 0.18 and estimated_hits >= 2:
            tier = "supporting"
        else:
            continue

        ranked.append(
            {
                "label": label,
                "category": clean_text(event.get("category")) or "other_audio_event",
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "maximum_score": round(maximum, 4),
                "mean_window_score": round(mean, 4),
                "estimated_window_hits": estimated_hits,
                "temporal_persistence": round(min(1.0, event_duration / duration), 3),
                "support_score": round(support_score, 3),
                "support_tier": tier,
            }
        )

    ranked.sort(
        key=lambda row: (
            row["support_tier"] == "strong",
            row["support_score"],
            row["maximum_score"],
        ),
        reverse=True,
    )

    # Avoid flooding the reasoner with several near-synonyms from the same event family.
    selected: list[dict[str, Any]] = []
    seen_categories: dict[str, int] = {}
    for row in ranked:
        category = row["category"]
        if seen_categories.get(category, 0) >= 2:
            continue
        selected.append(row)
        seen_categories[category] = seen_categories.get(category, 0) + 1
        if len(selected) >= limit:
            break
    return selected


def make_sound_summary(
    background_analysis: dict[str, Any],
    clip_duration: float,
) -> dict[str, Any]:
    # background_fusion already applies activity gating, category-aware thresholds,
    # temporal consensus and canonicalization. Keep this wrapper for compatibility
    # with the review/runtime code that expects a sound summary helper.
    return build_background_summary(background_analysis)


def summarize_speaker_interaction(
    diarization: dict[str, Any],
    speaker_transcripts: list[dict[str, Any]],
    clip_duration: float,
) -> dict[str, Any]:
    turns = list(diarization.get("exclusive_speaker_turns") or [])
    totals: dict[str, float] = {}
    turn_counts: dict[str, int] = {}
    for turn in turns:
        speaker = clean_text(turn.get("speaker"))
        if not speaker:
            continue
        start = float(turn.get("start_seconds") or 0.0)
        end = max(start, float(turn.get("end_seconds") or start))
        totals[speaker] = totals.get(speaker, 0.0) + max(0.0, end - start)
        turn_counts[speaker] = turn_counts.get(speaker, 0) + 1

    speaker_count = int(diarization.get("speakers_detected") or len(totals))
    total_speech = sum(totals.values())
    dominant_speaker = max(totals, key=totals.get) if totals else None
    dominant_ratio = totals.get(dominant_speaker, 0.0) / total_speech if total_speech else 0.0

    if speaker_count <= 0:
        pattern = "no reliable diarized foreground interaction established"
    elif speaker_count == 1:
        pattern = "one diarized speaker dominates the audible speech"
    elif dominant_ratio >= 0.68:
        pattern = "one dominant speaker with shorter contributions from other speakers"
    else:
        pattern = "multi-speaker conversational turn-taking"

    semantic_hypotheses = []
    for row in speaker_transcripts:
        text = clean_text(row.get("transcript_hypothesis"))
        if text:
            semantic_hypotheses.append(
                {
                    "speaker": clean_text(row.get("speaker")),
                    "text_hypothesis": text,
                    "languages": list(row.get("languages") or []),
                }
            )

    return {
        "speaker_count": speaker_count,
        "interaction_pattern": pattern,
        "dominant_speaker_present": bool(dominant_speaker),
        "dominant_speaker_share_of_diarized_speech": round(dominant_ratio, 3),
        "speaker_speaking_seconds": {key: round(value, 3) for key, value in totals.items()},
        "speaker_turn_counts": turn_counts,
        "overlap_interval_count": len(diarization.get("overlap_intervals") or []),
        "clip_duration_seconds": round(float(clip_duration or 0.0), 3),
        "internal_speech_semantic_hypotheses": semantic_hypotheses,
        "display_policy": "Use transcripts internally for meaning; do not display them in Overview.",
    }


def make_whisper_summary(speaker_transcripts: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [
        clean_text(item.get("transcript_hypothesis"))
        for item in speaker_transcripts
        if clean_text(item.get("transcript_hypothesis"))
    ]
    text = " ".join(texts).strip()
    return {
        "status": "completed" if texts else "skipped",
        "model": core.DEFAULT_WHISPER_MODEL,
        "text_hypothesis": text,
        "script_languages": core.detect_text_languages(text),
        "speaker_transcripts": speaker_transcripts,
        "role": "aggregated per-speaker ASR hypotheses; not verified quotation",
    }


def generate_base_audio_evidence(
    bundle: dict[str, Any],
    audio: np.ndarray,
    display_name: str,
    max_new_tokens: int,
) -> str:
    """Same audio prompt as the adapter pass, but LoRA disabled for qualitative ablation."""
    torch = bundle["torch"]
    processor = bundle["processor"]
    model = bundle["model"]
    conversation = [
        {"role": "system", "content": core.ADAPTER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": display_name},
                {"type": "text", "text": core.EVIDENCE_INSTRUCTION},
            ],
        },
    ]
    text = processor.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=text, audio=[audio], padding=True, return_tensors="pt")
    prompt_length = int(inputs["input_ids"].shape[1])
    device = next(model.parameters()).device
    moved = core.move_inputs(inputs, torch, device)
    with model.disable_adapter(), torch.inference_mode():
        generated = model.generate(
            **moved,
            max_new_tokens=min(max_new_tokens, 256),
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.03,
        )
    return core.decode_generation(generated, processor, prompt_length)


@st.cache_resource(show_spinner=False)
def load_diarization_cached(model_id: str):
    return load_pyannote_pipeline(
        hf_token=os.getenv("HF_TOKEN") or None,
        model_id=model_id,
    )


def clear_all_caches() -> None:
    core.load_model_bundle.clear()
    core.load_whisper_bundle.clear()
    core.load_indic_bundle.clear()
    core.load_sound_bundle.clear()
    load_diarization_cached.clear()
    clear_speaker_fusion_caches()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def result_to_timeline(machine: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    diarization = machine.get("diarization") or {}
    speaker_text = {
        item.get("speaker"): item.get("transcript_hypothesis")
        for item in machine.get("speaker_transcripts") or []
        if isinstance(item, dict)
    }
    for turn in diarization.get("exclusive_speaker_turns") or []:
        rows.append(
            {
                "start": turn.get("start_seconds"),
                "end": turn.get("end_seconds"),
                "type": "speech",
                "source": turn.get("speaker"),
                "detail": speaker_text.get(turn.get("speaker"), ""),
            }
        )
    for event in (machine.get("background_analysis") or {}).get("events") or []:
        rows.append(
            {
                "start": event.get("start_seconds"),
                "end": event.get("end_seconds"),
                "type": "background sound",
                "source": event.get("label"),
                "detail": f"{event.get('category')} | score={event.get('maximum_score')}",
            }
        )
    return pd.DataFrame(rows).sort_values(["start", "end"], ignore_index=True) if rows else pd.DataFrame(
        columns=["start", "end", "type", "source", "detail"]
    )


def machine_review_defaults(machine: dict[str, Any]) -> dict[str, Any]:
    final = machine.get("final_understanding")
    final = final if isinstance(final, dict) else {}
    speech = final.get("speech") if isinstance(final.get("speech"), dict) else {}
    scene = final.get("scene") if isinstance(final.get("scene"), dict) else {}

    turn_rows = [
        {
            "speaker": item.get("speaker"),
            "role": "uncertain",
            "start_seconds": item.get("start_seconds"),
            "end_seconds": item.get("end_seconds"),
        }
        for item in (machine.get("diarization") or {}).get("exclusive_speaker_turns") or []
    ]

    transcript_rows = [
        {
            "speaker": item.get("speaker"),
            "transcript": item.get("transcript_hypothesis"),
            "languages": ", ".join(item.get("languages") or []),
        }
        for item in machine.get("speaker_transcripts") or []
    ]

    sound_rows = [
        {
            "decision": "uncertain",
            "reviewer_label": event.get("label"),
            "category": event.get("category"),
            "start_seconds": event.get("start_seconds"),
            "end_seconds": event.get("end_seconds"),
            "machine_score": event.get("maximum_score"),
            "reviewer_notes": "",
        }
        for event in (machine.get("background_analysis") or {}).get("events") or []
    ]

    return {
        "turn_rows": turn_rows,
        "transcript_rows": transcript_rows,
        "sound_rows": sound_rows,
        "foreground": value_to_tri(speech.get("foreground")),
        "background_speech": value_to_tri(speech.get("background_speech")),
        "languages": list(speech.get("languages") or []),
        "code_switching": value_to_tri(speech.get("code_switching")),
        "what_is_happening": clean_text(final.get("what_is_happening")),
        "likely_setting": clean_text(scene.get("likely_setting")),
        "reasoning": clean_text(scene.get("reasoning")),
        "uncertainty": "; ".join(str(x) for x in core.list_values(scene.get("uncertainty"))),
    }


def normalized_corrected_evidence(
    machine: dict[str, Any],
    corrected_turns: list[dict[str, Any]],
    corrected_transcripts: list[dict[str, Any]],
    corrected_sounds: list[dict[str, Any]],
    foreground: bool | None,
    background_speech: bool | None,
    languages: list[str],
    code_switching: bool | None,
) -> dict[str, Any]:
    evidence = copy.deepcopy(machine.get("fused_evidence") or {})
    evidence.setdefault("speech", {})
    evidence["speech"].update({
        "foreground": foreground,
        "background_speech": background_speech,
        "languages": languages,
        "code_switching": code_switching,
    })

    foreground_turns = [turn for turn in corrected_turns if str(turn.get("role") or "uncertain").casefold() == "foreground"]
    background_turns = [turn for turn in corrected_turns if str(turn.get("role") or "uncertain").casefold() == "background"]
    uncertain_turns = [turn for turn in corrected_turns if str(turn.get("role") or "uncertain").casefold() == "uncertain"]
    corrected_overlaps = recompute_overlap_intervals(corrected_turns)

    evidence["speech"]["prominent_speakers"] = len({turn["speaker"] for turn in foreground_turns if turn.get("speaker")})
    if background_turns and background_speech is None:
        evidence["speech"]["background_speech"] = True

    evidence["speaker_diarization"] = {
        "human_corrected": True,
        "exclusive_speaker_turns": corrected_turns,
        "foreground_turns": foreground_turns,
        "background_turns": background_turns,
        "uncertain_turns": uncertain_turns,
        "overlap_intervals": corrected_overlaps,
    }

    roles_by_speaker: dict[str, set[str]] = {}
    for turn in corrected_turns:
        speaker = clean_text(turn.get("speaker"))
        if speaker:
            roles_by_speaker.setdefault(speaker, set()).add(str(turn.get("role") or "uncertain").casefold())

    evidence_transcripts = []
    for raw in corrected_transcripts:
        row = copy.deepcopy(raw)
        speaker = clean_text(row.get("speaker"))
        roles = roles_by_speaker.get(speaker, {"uncertain"})
        role = "foreground" if "foreground" in roles else "background" if roles == {"background"} else "uncertain"
        row["role"] = role
        if role == "background":
            original_text = clean_text(row.get("transcript"))
            row["transcript"] = ""
            if original_text:
                row["lexical_text_suppressed_by_policy"] = True
        evidence_transcripts.append(row)

    evidence["speaker_transcripts"] = evidence_transcripts
    evidence["foreground_speaker_transcripts"] = [row for row in evidence_transcripts if row.get("role") == "foreground"]
    evidence["background_speaker_evidence"] = [
        {"speaker": row.get("speaker"), "role": "background"}
        for row in evidence_transcripts if row.get("role") == "background"
    ]

    evidence["background_events_human_review"] = corrected_sounds
    human_confirmed_sounds: list[dict[str, Any]] = []
    for row in corrected_sounds:
        if row.get("decision") != "accept" or not clean_text(row.get("reviewer_label")):
            continue
        label = clean_text(row.get("reviewer_label"))
        family, display, behavior = canonical_family(label)
        human_confirmed_sounds.append({
            "label": label,
            "category": family,
            "event_family": family,
            "behavior": behavior,
            "start_seconds": float(row.get("start_seconds") or 0.0),
            "end_seconds": float(row.get("end_seconds") or 0.0),
            "support_tier": "human_confirmed",
            "support_score": 1.0,
            "source": "human_review",
            "admitted_to_scene": True,
            "setting_evidence_eligible": True,
            "exact_event_duration_established": True,
            "localization_precision": "human_reviewed_interval",
        })
    evidence["scene_background_evidence"] = human_confirmed_sounds
    evidence["sound_candidates"] = [row["label"] for row in human_confirmed_sounds]

    corrected_interaction = summarize_speaker_interaction(
        {
            "speakers_detected": len({clean_text(turn.get("speaker")) for turn in corrected_turns if clean_text(turn.get("speaker"))}),
            "exclusive_speaker_turns": corrected_turns,
            "overlap_intervals": corrected_overlaps,
        },
        [
            {
                "speaker": row.get("speaker"),
                "transcript_hypothesis": row.get("transcript"),
                "languages": [item.strip() for item in clean_text(row.get("languages")).split(",") if item.strip()],
            }
            for row in evidence_transcripts if row.get("role") != "background"
        ],
        float(machine.get("analysed_duration_seconds") or 0.0),
    )
    corrected_interaction["human_corrected"] = True
    evidence["speaker_interaction"] = corrected_interaction

    foreground_speakers = sorted({clean_text(turn.get("speaker")) for turn in foreground_turns if clean_text(turn.get("speaker"))})
    background_speakers = sorted({clean_text(turn.get("speaker")) for turn in background_turns if clean_text(turn.get("speaker"))})
    uncertain_speakers = sorted({clean_text(turn.get("speaker")) for turn in uncertain_turns if clean_text(turn.get("speaker"))})

    foreground_semantics: list[dict[str, Any]] = []
    provisional_semantics: list[dict[str, Any]] = []
    for row in evidence_transcripts:
        text = clean_text(row.get("transcript"))
        if not text:
            continue
        semantic = {
            "speaker": row.get("speaker"),
            "role": row.get("role", "uncertain"),
            "languages": [item.strip() for item in clean_text(row.get("languages")).split(",") if item.strip()],
            "text_hypothesis": " ".join(text.split()[:90]),
        }
        if row.get("role") == "foreground":
            foreground_semantics.append(semantic)
        elif row.get("role") == "uncertain":
            provisional_semantics.append(semantic)

    if len(foreground_speakers) == 1:
        corrected_pattern = "single foreground speaker / monologue-like activity"
    elif len(foreground_speakers) >= 2:
        corrected_pattern = corrected_interaction.get("interaction_pattern") or "multi-speaker foreground conversation or discussion"
    else:
        corrected_pattern = "foreground speaker structure is uncertain"

    evidence["resolved_speech_scene"] = {
        "foreground_speakers": len(foreground_speakers),
        "background_speech_present": bool(background_speakers) if background_speech is None else bool(background_speech),
        "uncertain_speaker_count": len(uncertain_speakers),
        "interaction": corrected_pattern,
        "overlap_present": bool(corrected_overlaps),
        "overlap_interval_count": len(corrected_overlaps),
        "languages": languages,
        "code_switching": code_switching,
        "speaker_count_confidence": "human_corrected",
        "foreground_semantic_hypotheses": foreground_semantics,
        "provisional_semantic_hypotheses": provisional_semantics,
        "role_summary": {
            "foreground": len(foreground_speakers),
            "background": len(background_speakers),
            "uncertain": len(uncertain_speakers),
        },
        "policy": "Human-corrected foreground speech has lexical authority; corrected background speech has none.",
    }
    evidence["contextual_speech_resolution"] = {
        "status": "invalidated_by_human_correction",
        "utterances": [],
        "current_scene_observations": [],
        "raw_preserved": True,
        "policy": "Human transcript/role edits invalidate the previous machine contextual resolution; rerun it before Overview generation.",
    }
    evidence.pop("resolved_scene_state", None)
    evidence["human_review_policy"] = (
        "Human corrections override machine speaker/event labels for this review output. Rejected events "
        "must not be used as evidence; corrected overlaps are recomputed from corrected turns."
    )
    return evidence



def serialize_machine_for_json(machine: dict[str, Any]) -> dict[str, Any]:
    # Machine dict intentionally contains JSON-compatible structures only.
    return copy.deepcopy(machine)


def run_full_analysis(
    audio: np.ndarray,
    audio_name: str,
    adapter_text: str,
    explanation_language: str,
    indic_mode: str,
    max_new_tokens: int,
    diarization_model: str,
    diarization_cuda: bool,
    sound_threshold: float,
    background_multiscale: bool,
    background_batch_size: int,
    speaker_refinement_enabled: bool,
    speaker_similarity_threshold: float,
    sortformer_enabled: bool,
    sortformer_model: str,
    speaker_identity_enabled: bool,
    speaker_identity_threshold: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    stage_warnings: list[str] = []

    input_quality = core.measure_input_quality(audio)
    acoustics = core.measure_acoustics(audio)

    # 1) Primary diarization: pyannote establishes speech/speaker-change timing.
    try:
        diarization_pipeline = load_diarization_cached(diarization_model)
        diarization = run_loaded_pyannote_diarization(
            diarization_pipeline,
            audio,
            model_id=diarization_model,
            prefer_cuda=diarization_cuda,
        )
    except Exception as error:
        diarization = {
            "status": "failed",
            "error": str(error),
            "speakers_detected": 0,
            "speaker_labels": [],
            "speaker_turns": [],
            "exclusive_speaker_turns": [],
            "overlap_intervals": [],
        }
        stage_warnings.append(f"Diarization: {error}")

    raw_pyannote_turns = copy.deepcopy(diarization.get("exclusive_speaker_turns") or [])

    # 1b) Speaker identity consistency: WavLM re-clusters the pyannote turn boundaries.
    if speaker_refinement_enabled and raw_pyannote_turns:
        try:
            speaker_refinement = refine_pyannote_turns_with_embeddings(
                audio,
                raw_pyannote_turns,
                similarity_threshold=speaker_similarity_threshold,
                prefer_cuda=diarization_cuda,
            )
        except Exception as error:
            speaker_refinement = {
                "status": "failed",
                "error": str(error),
                "exclusive_speaker_turns": raw_pyannote_turns,
                "speakers_detected": diarization.get("speakers_detected", 0),
                "speaker_labels": diarization.get("speaker_labels", []),
            }
            stage_warnings.append(f"WavLM speaker refinement: {error}")
    else:
        speaker_refinement = {
            "status": "disabled" if not speaker_refinement_enabled else "skipped",
            "exclusive_speaker_turns": raw_pyannote_turns,
            "speakers_detected": diarization.get("speakers_detected", 0),
            "speaker_labels": diarization.get("speaker_labels", []),
            "source": "pyannote_only",
        }

    candidate_refined_turns = list(speaker_refinement.get("exclusive_speaker_turns") or raw_pyannote_turns)
    refinement_accepted = bool(speaker_refinement.get("resolution_accepted", True))
    refined_turns = candidate_refined_turns if refinement_accepted else raw_pyannote_turns
    diarization["raw_pyannote_exclusive_speaker_turns"] = raw_pyannote_turns
    diarization["raw_pyannote_speaker_count"] = len({clean_text(row.get("speaker")) for row in raw_pyannote_turns if clean_text(row.get("speaker"))})
    diarization["exclusive_speaker_turns"] = refined_turns
    diarization["speakers_detected"] = int(
        speaker_refinement.get("speakers_detected")
        if speaker_refinement.get("speakers_detected") is not None
        else len({clean_text(row.get("speaker")) for row in refined_turns if clean_text(row.get("speaker"))})
    )
    diarization["speaker_labels"] = list(
        speaker_refinement.get("speaker_labels")
        or sorted({clean_text(row.get("speaker")) for row in refined_turns if clean_text(row.get("speaker"))})
    )
    diarization["speaker_refinement"] = {
        key: value
        for key, value in speaker_refinement.items()
        if key != "exclusive_speaker_turns"
    }

    # 1c) Optional independent verifier. Its disagreement changes confidence, not the raw prompt.
    sortformer = run_sortformer_verification(
        audio,
        enabled=sortformer_enabled,
        prefer_cuda=diarization_cuda,
        model_id=sortformer_model,
    )
    diarizer_consensus = compare_diarizers(refined_turns, sortformer)
    if sortformer_enabled and sortformer.get("status") == "unavailable":
        stage_warnings.append(f"Sortformer verifier unavailable: {sortformer.get('error')}")

    # 2) ASR happens from compact original-waveform turns BEFORE the acoustic context split.
    # The final context residual is built only after prominence decides which speakers are truly foreground.
    split = {
        "method": "pending_prominence_first_context_residual",
        "limitation": "Context residual is constructed after foreground speaker prominence is known.",
    }
    speech_layer = np.zeros_like(audio, dtype=np.float32)
    background_layer = np.asarray(audio, dtype=np.float32).copy()

    # 3) Feed ASR compact turns cropped from the ORIGINAL waveform. This preserves phonetic detail
    # and avoids long zero gaps/spectral artifacts. Time-aligned stems are rebuilt after prominence.
    speaker_asr_audio = build_compact_speaker_asr_audio(audio, refined_turns)
    try:
        if speaker_asr_audio:
            speaker_transcripts = transcribe_compact_speaker_audio(
                speaker_asr_audio,
                core.run_whisper_expert,
            )
        else:
            fallback_whisper = core.run_whisper_expert(audio)
            detected_language = clean_text(fallback_whisper.get("detected_language"))
            fallback_languages = list(fallback_whisper.get("script_languages") or [])
            if detected_language in {"English", "Hindi", "Telugu"} and detected_language not in fallback_languages:
                fallback_languages.append(detected_language)
            speaker_transcripts = [
                {
                    "speaker": "UNASSIGNED_FOREGROUND",
                    "transcript_hypothesis": fallback_whisper.get("text_hypothesis", ""),
                    "languages": fallback_languages,
                    "whisper_status": fallback_whisper.get("status"),
                    "whisper_detected_language": detected_language or None,
                    "whisper_detected_language_code": fallback_whisper.get("detected_language_code"),
                    "role": "fallback ASR because diarization produced no speaker lane",
                }
            ] if clean_text(fallback_whisper.get("text_hypothesis")) else []
    except Exception as error:
        speaker_transcripts = []
        speaker_asr_audio = {}
        stage_warnings.append(f"Speaker transcription: {error}")

    # Initial prominence is only used to avoid wasting Indic ASR on clearly distant/background voices.
    prominence = score_speaker_prominence(audio, refined_turns, speaker_transcripts)

    clip_duration = len(audio) / SAMPLE_RATE

    # 4) Our trained DHVANI adapter stays central and supplies domain-aware audio evidence.
    bundle = core.load_model_bundle(adapter_text)
    raw_adapter = core.generate_adapter_evidence(bundle, audio, audio_name, max_new_tokens)
    parsed_adapter = core.parse_json_response(raw_adapter)
    adapter_evidence = core.normalize_adapter_evidence(parsed_adapter, raw_adapter)

    # 6) Route Hindi/Telugu checks per speaker, not once for the whole recording.
    routes = choose_per_speaker_indic_routes(
        speaker_transcripts,
        list(adapter_evidence.get("speech", {}).get("languages") or []),
        indic_mode,
    )
    for speaker, role_row in prominence.items():
        if role_row.get("role") == "background":
            routes[speaker] = []

    try:
        per_speaker_indic = core.run_indic_expert_for_speakers(speaker_asr_audio, routes, prefer_cuda=False)
    except Exception as error:
        per_speaker_indic = {}
        stage_warnings.append(f"Per-speaker IndicConformer: {error}")

    speaker_transcripts = resolve_multilingual_transcripts(
        speaker_transcripts,
        per_speaker_indic,
        list(adapter_evidence.get("speech", {}).get("languages") or []),
        indic_mode,
    )
    prominence = score_speaker_prominence(audio, refined_turns, speaker_transcripts)

    # 6b) Foreground-first acoustic architecture. Extract the prominent speech; analyse what remains.
    role_layers = build_foreground_context_layers(audio, refined_turns, prominence)
    speech_layer = role_layers["foreground_speech_layer"]
    background_layer = role_layers["context_residual_layer"]
    speaker_stems = build_speaker_stems(speech_layer, refined_turns)
    split.update({key: value for key, value in role_layers.items() if key not in {
        "foreground_speech_layer", "context_residual_layer", "background_speech_layer", "uncertain_speech_layer"
    }})

    # 6c) Efficient context-residual cascade. AST now listens to the world left after foreground
    # speech is suppressed, so background conversation and near-high environmental sounds can enrich the Overview.
    try:
        sound_bundle = core.load_sound_bundle()
        background_analysis = analyze_background_residual(
            background_layer,
            sound_bundle,
            min_score=sound_threshold,
            batch_size=background_batch_size,
            multiscale=background_multiscale,
            max_scene_events=5,
        )
    except Exception as error:
        background_analysis = {
            "status": "failed",
            "error": str(error),
            "windows": [],
            "raw_detections": [],
            "events": [],
            "scene_background_evidence": [],
            "efficiency": {},
        }
        stage_warnings.append(f"Background sound expert: {error}")

    sound_evidence = make_sound_summary(background_analysis, clip_duration)
    whisper_evidence = make_whisper_summary(speaker_transcripts)
    indic_evidence = aggregate_indic_evidence(per_speaker_indic)

    # Optional enrolled-voice identification is audit metadata only; it never enters Overview prose.
    speaker_identity = identify_known_speakers(
        audio,
        refined_turns,
        PROJECT_ROOT / "speaker_profiles",
        enabled=speaker_identity_enabled,
        threshold=speaker_identity_threshold,
        prefer_cuda=diarization_cuda,
    )

    resolved_speech_scene = build_resolved_speech_scene(
        diarization,
        speaker_transcripts,
        prominence,
        diarizer_consensus,
    )

    speaker_interaction = summarize_speaker_interaction(
        diarization,
        speaker_transcripts,
        clip_duration,
    )
    speaker_interaction["resolved_interaction"] = resolved_speech_scene.get("interaction")
    speaker_interaction["foreground_speaker_count"] = resolved_speech_scene.get("foreground_speakers")
    speaker_interaction["background_speech_present"] = resolved_speech_scene.get("background_speech_present")

    # 7) Fuse experts, then overwrite speaker/language facts with the already-resolved representation.
    evidence = core.fuse_expert_evidence(
        adapter_evidence,
        whisper_evidence,
        indic_evidence,
        sound_evidence,
        acoustics,
    )
    evidence["input_quality"] = input_quality
    evidence["immutable_pyannote_reference"] = {
        "speaker_count": diarization.get("raw_pyannote_speaker_count"),
        "exclusive_speaker_turns": raw_pyannote_turns,
        "policy": "Raw pyannote output is retained as an immutable safety reference; downstream refinement cannot erase it.",
    }
    evidence.setdefault("speech", {})
    if resolved_speech_scene.get("foreground_speakers", 0) > 0:
        evidence["speech"]["foreground"] = True
        evidence["speech"]["prominent_speakers"] = resolved_speech_scene["foreground_speakers"]
    if resolved_speech_scene.get("background_speech_present"):
        evidence["speech"]["background_speech"] = True
    if resolved_speech_scene.get("languages"):
        evidence["speech"]["languages"] = resolved_speech_scene["languages"]
    evidence["speech"]["code_switching"] = resolved_speech_scene.get("code_switching")

    evidence["speaker_diarization"] = {
        "speaker_count": diarization.get("speakers_detected"),
        "exclusive_speaker_turns": refined_turns,
        "overlap_intervals": diarization.get("overlap_intervals") or [],
        "speaker_count_confidence": resolved_speech_scene.get("speaker_count_confidence"),
    }
    evidence["speaker_interaction"] = speaker_interaction
    evidence["speaker_transcripts"] = speaker_transcripts  # audit only; compact reasoner strips this
    evidence["resolved_speech_scene"] = resolved_speech_scene
    evidence["scene_background_evidence"] = sound_evidence.get("scene_background_evidence") or []
    evidence["sound_candidates"] = [
        row.get("label") for row in evidence["scene_background_evidence"] if row.get("label")
    ]
    evidence["background_layer"] = {
        "separation_method": split.get("method"),
        "scene_evidence": evidence["scene_background_evidence"],
        "raw_candidate_count": len(background_analysis.get("events") or []),
        "limitation": split.get("limitation"),
    }
    # Build the reasoning scene graph only from admitted background events.
    # Audit-only classifier guesses must not leak back in through relationship text.
    evidence["audio_scene_graph"] = build_audio_scene_graph(
        diarization,
        speaker_transcripts,
        evidence["scene_background_evidence"],
    )
    audit_audio_scene_graph = build_audio_scene_graph(
        diarization,
        speaker_transcripts,
        background_analysis.get("events") or [],
    )

    # 8) Contextual lexical/semantic resolution. Raw ASR remains untouched for audit.
    # The already-loaded base Qwen gets a constrained text-only pass to resolve ambiguous words/roles
    # only when surrounding scene evidence strongly supports the interpretation.
    try:
        raw_context_resolution = core.generate_contextual_speech_resolution(
            bundle, evidence, max_new_tokens=min(max_new_tokens, 240)
        )
        contextual_speech_resolution = core.normalize_contextual_speech_resolution(
            raw_context_resolution, evidence
        )
    except Exception as error:
        raw_context_resolution = ""
        contextual_speech_resolution = {
            "status": "failed",
            "error": str(error),
            "utterances": [],
            "current_scene_observations": [],
            "raw_preserved": True,
        }
        stage_warnings.append(f"Contextual speech resolution: {error}")
    evidence["contextual_speech_resolution"] = contextual_speech_resolution

    # Resolve all perception into one canonical scene state before prose generation.
    # The final model verbalizes this state; it no longer arbitrates raw expert disagreements.
    evidence["resolved_scene_state"] = core.build_resolved_scene_state(evidence)

    try:
        raw_final = core.generate_final_reasoning(bundle, evidence, max_new_tokens, explanation_language)
        parsed_final = core.parse_final_reasoning_response(raw_final, evidence, explanation_language)
        parsed_final = core.enforce_evidence_boundaries(parsed_final, evidence, explanation_language)
    except Exception as error:
        stage_warnings.append(f"Final verbalization: {error}")
        raw_final = ""
        safe_paragraph = core.build_safe_scene_paragraph(evidence["resolved_scene_state"], explanation_language)
        parsed_final = core.enforce_evidence_boundaries(
            {"what_is_happening": safe_paragraph},
            evidence,
            explanation_language,
        )
        if isinstance(parsed_final, dict):
            parsed_final["_response_recovery"] = "final_generation_exception_safe_fallback"

    machine = {
        "created_at": datetime.now().astimezone().isoformat(),
        "audio_name": audio_name,
        "analysed_duration_seconds": round(len(audio) / SAMPLE_RATE, 3),
        "backbone": bundle["model_id"],
        "adapter_path": str(bundle["adapter_path"]),
        "method": (
            "pyannote-primary timing/count + conservative WavLM identity verification + optional Sortformer verification + "
            "compact-original-waveform per-speaker Whisper + routed Hindi/Telugu IndicConformer + prominence classification + "
            "foreground-speech suppression → context-residual background analysis + activity-gated multi-scale AST + temporal/category fusion + trained DHVANI LoRA evidence + contextual lexical/role resolution + compact base-Qwen scene reasoning"
        ),
        "trained_component": {
            "name": "DHVANI QLoRA",
            "adapter_path": str(bundle["adapter_path"]),
            "role": "our model trained on the constructed 5,000-example joint-supervision dataset",
        },
        "input_quality": input_quality,
        "diarization": diarization,
        "sortformer_verification": sortformer,
        "diarizer_consensus": diarizer_consensus,
        "speaker_prominence": prominence,
        "speaker_identity": speaker_identity,
        "resolved_speech_scene": resolved_speech_scene,
        "contextual_speech_resolution": contextual_speech_resolution,
        "raw_contextual_speech_resolution": raw_context_resolution,
        "resolved_scene_state": evidence.get("resolved_scene_state"),
        "layer_separation": {
            key: value for key, value in split.items() if key not in {"speech_layer", "background_layer"}
        },
        "speaker_transcripts": speaker_transcripts,
        "per_speaker_indic": per_speaker_indic,
        "background_analysis": background_analysis,
        "whisper_evidence": whisper_evidence,
        "indic_evidence": indic_evidence,
        "sound_evidence": sound_evidence,
        "adapter_evidence": adapter_evidence,
        "fused_evidence": evidence,
        "audio_scene_graph": evidence["audio_scene_graph"],
        "audit_audio_scene_graph": audit_audio_scene_graph,
        "stage_warnings": stage_warnings,
        "final_understanding": parsed_final,
        "raw_adapter_response": raw_adapter,
        "raw_final_response": raw_final,
    }
    arrays = {
        "original": audio,
        "speech_layer": speech_layer,
        "background_layer": background_layer,
        "context_residual_layer": background_layer,
        "background_speech_layer": role_layers.get("background_speech_layer", np.zeros_like(audio, dtype=np.float32)),
        "uncertain_speech_layer": role_layers.get("uncertain_speech_layer", np.zeros_like(audio, dtype=np.float32)),
        **{f"speaker::{speaker}": stem for speaker, stem in speaker_stems.items()},
    }
    return machine, arrays


def render_final_understanding(
    final: dict[str, Any] | None,
    machine: dict[str, Any] | None = None,
) -> None:
    if not isinstance(final, dict):
        st.warning("The final reasoner returned no usable scene description. Inspect raw output.")
        return

    machine = machine if isinstance(machine, dict) else {}
    paragraph = core.sanitize_scene_paragraph(final.get("what_is_happening"))
    scene_state = final.get("resolved_scene_state") if isinstance(final.get("resolved_scene_state"), dict) else {}
    if not scene_state:
        scene_state = machine.get("resolved_scene_state") if isinstance(machine.get("resolved_scene_state"), dict) else {}
    confidence = scene_state.get("confidence") or {}
    speaker_state = scene_state.get("speaker_structure") or {}
    setting = scene_state.get("setting") or {}
    selected_sounds = (machine.get("fused_evidence") or {}).get("scene_background_evidence") or []

    st.subheader("What DHVANI understands about the scene")
    if paragraph:
        st.write(paragraph)
    else:
        st.warning("No scene paragraph was produced. Inspect the raw final response.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Foreground speakers", speaker_state.get("foreground_speakers", 0))
    c2.metric("Background voices", "Detected" if speaker_state.get("background_speech_present") else "Not established")
    c3.metric("Understanding confidence", clean_text(confidence.get("overall_understanding")) or "low")
    c4.metric("Setting confidence", clean_text(confidence.get("setting")) or "low")

    languages = speaker_state.get("languages") or []
    if languages:
        st.caption("Languages: " + ", ".join(languages))
    if setting.get("allowed_to_name_specific_setting"):
        st.caption(
            "Setting inference is supported by resolved evidence: "
            + (clean_text(setting.get("hypothesis")) or "contextual setting")
            + "."
        )
    else:
        st.caption("The activity may be clear even though the exact physical setting is not established.")

    validation = final.get("overview_validation") if isinstance(final.get("overview_validation"), dict) else {}
    if validation.get("fallback_used"):
        st.caption("Reliability guard replaced an unsupported free-form Overview claim with a deterministic evidence-safe paragraph.")

    if selected_sounds:
        labels = ", ".join(f"{row.get('label')} ({row.get('support_tier')})" for row in selected_sounds)
        st.caption("Background evidence admitted into reasoning: " + labels)
    else:
        st.caption("No background sound crossed the scene-evidence gate; Overview relies primarily on resolved speech and speaker context.")



def init_review_state(machine: dict[str, Any]) -> None:
    defaults = machine_review_defaults(machine)
    st.session_state["review_defaults"] = defaults
    st.session_state["review_seed"] = machine.get("created_at")


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1380px; padding-top: 1.4rem; padding-bottom: 4rem;}
    [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22); padding: .65rem; border-radius: .7rem;}
    .proof-card {border: 1px solid rgba(128,128,128,.25); border-radius: .8rem; padding: 1rem; margin-bottom: 1rem;}
    .trained {border-left: 5px solid #22c55e; padding-left: .8rem;}
    .expert {border-left: 5px solid #3b82f6; padding-left: .8rem;}
    .human {border-left: 5px solid #f59e0b; padding-left: .8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("DHVANI — Layered Audio Review Studio")
st.caption(
    "20-second microphone/upload demo · speaker lanes · separated background evidence · "
    "trained DHVANI adapter · human correction · auditable export"
)

with st.sidebar:
    st.header("Inference configuration")
    adapter_text = st.text_input(
        "DHVANI trained LoRA folder",
        value=core.default_adapter_path(),
        placeholder=r".\weights\dhvani_balanced_alm_lora",
    )
    explanation_language = st.selectbox(
        "Explanation language",
        list(core.OUTPUT_LANGUAGE_INSTRUCTIONS),
        index=0,
    )
    indic_mode = st.selectbox("IndicConformer check", ["Auto", "Telugu", "Hindi", "Off"])
    max_new_tokens = st.slider("Reasoning tokens", 160, 480, 320, 32)
    diarization_model = st.text_input(
        "Diarization model",
        value=os.getenv("DHVANI_DIARIZATION_MODEL", DEFAULT_DIARIZATION_MODEL),
    )
    diarization_cuda = st.toggle("Use GPU for diarization", value=True)

    st.markdown("**Speaker accuracy upgrade**")
    speaker_refinement_enabled = st.toggle(
        "Verify pyannote speaker identities with WavLM",
        value=True,
        help="Pyannote remains primary. WavLM may merge IDs only with strong repeated voice evidence; short turns keep their pyannote identity.",
    )
    speaker_similarity_threshold = st.slider(
        "WavLM verification base similarity",
        0.70,
        0.94,
        0.82,
        0.01,
        help="Base similarity used by the conservative verifier. Cross-pyannote-ID merges still require a stricter threshold plus repeated clean segments from both IDs.",
    )
    sortformer_enabled = st.toggle(
        "Verify diarization with NVIDIA Sortformer",
        value=False,
        help="Optional second opinion. If NeMo is not installed, DHVANI continues with pyannote + WavLM.",
    )
    sortformer_model = st.text_input(
        "Sortformer model",
        value=os.getenv("DHVANI_SORTFORMER_MODEL", DEFAULT_SORTFORMER_MODEL),
        disabled=not sortformer_enabled,
    )
    speaker_identity_enabled = st.toggle(
        "Match enrolled speaker identities",
        value=True,
        help="Looks for reference audio in speaker_profiles/<Name>/*.wav. Identity is audit-only and never sent to the Overview reasoner.",
    )
    speaker_identity_threshold = st.slider(
        "Known-speaker match similarity",
        0.70,
        0.95,
        0.86,
        0.01,
        disabled=not speaker_identity_enabled,
    )

    sound_threshold = st.slider("Background candidate threshold", 0.05, 0.50, 0.10, 0.01)
    background_multiscale = st.toggle(
        "Multi-scale background event detection",
        value=True,
        help="Uses long windows for ambience and short windows only around transient energy changes.",
    )
    background_batch_size = st.slider(
        "Background AST batch size",
        1,
        16,
        8,
        1,
        help="Batches residual windows into fewer AST forward passes. Reduce if system RAM is tight.",
    )

    st.divider()
    st.markdown("**Trained artifact status**")
    if adapter_text.strip():
        try:
            proof = adapter_artifact_proof(adapter_text, compute_hash=False)
        except Exception as error:
            st.error(str(error))
        else:
            st.success("Adapter files found" if proof.get("ready") else "Adapter files not found")
            if proof.get("ready"):
                st.caption(f"Base: {proof.get('base_model_name_or_path') or TRAINING_PROOF['backbone']}")
                st.caption(f"Adapter size: {proof.get('adapter_weights_bytes', 0)/1024/1024:.1f} MB")

    if st.button("Unload all cached models", use_container_width=True):
        clear_all_caches()
        st.session_state.clear()
        st.success("Model caches cleared.")


CLIP_SESSION_KEYS = (
    "dhvani_machine",
    "dhvani_arrays",
    "dhvani_audio_name",
    "review_defaults",
    "review_seed",
    "base_ablation_raw",
    "base_ablation_parsed",
    "corrected_reasoning_raw",
    "corrected_reasoning",
)


def reset_clip_session() -> None:
    """Start a genuinely fresh recording without unloading cached models."""
    for session_key in CLIP_SESSION_KEYS:
        st.session_state.pop(session_key, None)

    st.session_state["recorder_generation"] = (
        int(st.session_state.get("recorder_generation", 0)) + 1
    )


if "recorder_generation" not in st.session_state:
    st.session_state["recorder_generation"] = 0


source = st.radio("Audio source", ["Record microphone", "Upload audio"], horizontal=True)
audio_value: Any = None
audio_name = ""

if source == "Record microphone":
    st.info(
        "Record an unseen clip. DHVANI analyses at most the first 20 seconds. "
        "For evaluation, do not reuse a clip that was part of training."
    )

    recorder_generation = int(st.session_state.get("recorder_generation", 0))

    if st.session_state.get("dhvani_machine") is not None:
        st.success(
            "The previous clip is still preserved below for review. "
            "Press the button when you are ready to record a different clip."
        )
        st.button(
            "🎙️ New 20-second recording",
            key="dhvani_new_recording_button",
            type="primary",
            use_container_width=True,
            on_click=reset_clip_session,
        )

    recorded = st.audio_input(
        "Record up to 20 seconds",
        sample_rate=SAMPLE_RATE,
        key=f"dhvani_microphone_{recorder_generation}",
    )

    if recorded is not None:
        audio_value = recorded
        audio_name = f"microphone_recording_{recorder_generation:03d}.wav"

        st.caption(
            "Recording captured. Analyse it below, or choose "
            "'Discard and record again' to create a fresh recorder."
        )

        st.button(
            "Discard and record again",
            key=f"dhvani_discard_recording_{recorder_generation}",
            use_container_width=True,
            on_click=reset_clip_session,
        )
else:
    uploaded = st.file_uploader(
        "Upload an audio clip",
        type=["wav", "flac", "ogg", "mp3", "m4a", "aac"],
    )
    if uploaded is not None:
        audio_value = uploaded
        audio_name = uploaded.name

if audio_value is not None:
    audio_bytes = audio_value.getvalue()
    st.audio(audio_bytes)
    analyse = st.button(
        "Analyse complete acoustic scene",
        type="primary",
        use_container_width=True,
        disabled=not bool(adapter_text.strip()),
    )
else:
    audio_bytes = b""
    analyse = False

if analyse:
    try:
        audio, duration, was_trimmed = core.decode_audio(audio_bytes)
        if was_trimmed:
            st.warning("The input exceeded 20 seconds; only the first 20 seconds were analysed.")

        with st.status("DHVANI is listening in layers…", expanded=True) as status:
            st.write("1/10 · pyannote speaker-change timing")
            st.write("2/10 · WavLM speaker-identity refinement + optional Sortformer verification")
            st.write("3/10 · Compact original-waveform speaker ASR")
            st.write("4/10 · Foreground/background prominence analysis")
            st.write("5/10 · Foreground speech suppression → context residual")
            st.write("6/10 · Context-residual background event fusion")
            st.write("7/10 · OUR TRAINED DHVANI QLoRA joint evidence")
            st.write("8/10 · Per-speaker Hindi/Telugu IndicConformer resolution")
            st.write("9/10 · Contextual lexical / entity-role resolution")
            st.write("10/10 · Resolved scene state → final scene paragraph")

            machine, arrays = run_full_analysis(
                audio=audio,
                audio_name=audio_name,
                adapter_text=adapter_text,
                explanation_language=explanation_language,
                indic_mode=indic_mode,
                max_new_tokens=max_new_tokens,
                diarization_model=diarization_model,
                diarization_cuda=diarization_cuda,
                sound_threshold=sound_threshold,
                background_multiscale=background_multiscale,
                background_batch_size=background_batch_size,
                speaker_refinement_enabled=speaker_refinement_enabled,
                speaker_similarity_threshold=speaker_similarity_threshold,
                sortformer_enabled=sortformer_enabled,
                sortformer_model=sortformer_model,
                speaker_identity_enabled=speaker_identity_enabled,
                speaker_identity_threshold=speaker_identity_threshold,
            )
            st.session_state["dhvani_machine"] = machine
            st.session_state["dhvani_arrays"] = arrays
            st.session_state["dhvani_audio_name"] = audio_name
            machine["recorder_generation"] = int(
                st.session_state.get("recorder_generation", 0)
            )
            init_review_state(machine)
            status.update(label="Layered analysis complete", state="complete", expanded=False)
    except Exception as error:
        st.error(str(error))
        with st.expander("Technical details"):
            st.exception(error)

machine = st.session_state.get("dhvani_machine")
arrays = st.session_state.get("dhvani_arrays")

if isinstance(machine, dict) and isinstance(arrays, dict):
    if machine.get("stage_warnings"):
        st.warning("Optional-stage warnings: " + " | ".join(machine["stage_warnings"]))

    tabs = st.tabs(
        [
            "Overview",
            "Speaker layers",
            "Background layers",
            "Trained adapter",
            "Human correction",
            "Defence / audit",
        ]
    )

    with tabs[0]:
        render_final_understanding(machine.get("final_understanding"), machine)
        st.divider()
        st.caption(
            "Overview intentionally hides speaker transcripts. DHVANI still uses per-speaker ASR "
            "internally for semantic understanding; detailed transcripts remain available in the "
            "Speaker layers and Human correction tabs for auditing."
        )

    with tabs[1]:
        st.subheader("Speaker diarization and speaker audio")
        st.caption(
            "pyannote provides the primary speaker-change/count hypothesis. WavLM conservatively verifies identity "
            "across those turns without inheriting short adjacent turns, and optional Sortformer acts as an independent verifier. "
            "Overlap remains explicitly auditable; this is not a claim of oracle source separation."
        )

        refinement = (machine.get("diarization") or {}).get("speaker_refinement") or {}
        consensus = machine.get("diarizer_consensus") or {}
        c1, c2, c3 = st.columns(3)
        c1.metric("Resolved speakers", (machine.get("diarization") or {}).get("speakers_detected", 0))
        c2.metric("Raw pyannote speakers", (machine.get("diarization") or {}).get("raw_pyannote_speaker_count", refinement.get("source_speaker_count", 0)))
        c3.metric("Diarizer agreement", consensus.get("agreement") or refinement.get("speaker_count_confidence") or "not checked")
        if refinement.get("speaker_count_changed"):
            accepted_merges = int(refinement.get("accepted_merge_count") or 0)
            st.warning(
                f"Automatic speaker-count change: {refinement.get('source_speaker_count')} → {refinement.get('speakers_detected')} "
                f"using {accepted_merges} strongly supported WavLM merge(s). Inspect merge evidence before accepting it."
            )
        if refinement.get("split_suspicions"):
            st.warning("WavLM found acoustically inconsistent turns inside a pyannote identity; DHVANI preserved pyannote and lowered confidence instead of auto-splitting.")
        if machine.get("sortformer_verification", {}).get("status") == "completed":
            st.caption(
                "Sortformer verifier: "
                f"{machine['sortformer_verification'].get('speakers_detected', 0)} speaker(s), "
                f"mapped temporal agreement={consensus.get('mapped_temporal_agreement', '—')}."
            )

        overlap = (machine.get("diarization") or {}).get("overlap_intervals") or []
        if overlap:
            st.warning(f"{len(overlap)} overlapping-speaker interval(s) detected; inspect them before accepting diarization.")
            st.dataframe(pd.DataFrame(overlap), use_container_width=True, hide_index=True)

        transcripts = {
            item.get("speaker"): item
            for item in machine.get("speaker_transcripts") or []
            if isinstance(item, dict)
        }
        contextual_rows = {
            row.get("speaker"): row
            for row in (machine.get("contextual_speech_resolution") or {}).get("utterances") or []
            if isinstance(row, dict) and row.get("speaker")
        }
        speaker_names = sorted(
            key.split("::", 1)[1]
            for key in arrays
            if key.startswith("speaker::")
        )
        if not speaker_names:
            st.info("No exclusive speaker lane was generated.")
        prominence = machine.get("speaker_prominence") or {}
        identity_matches = (machine.get("speaker_identity") or {}).get("matches") or {}
        for speaker in speaker_names:
            item = transcripts.get(speaker, {})
            identity_row = identity_matches.get(speaker) or {}
            role_row = prominence.get(speaker) or {}
            display_name = speaker
            if identity_row.get("status") == "matched" and identity_row.get("identity"):
                display_name += f" · {identity_row['identity']}"
            with st.expander(display_name, expanded=True):
                st.audio(wav_bytes(arrays[f"speaker::{speaker}"]))
                st.markdown("**Role:** " + (clean_text(role_row.get("role")) or "uncertain"))
                if identity_row.get("status") == "matched":
                    st.markdown(
                        "**Known-speaker match:** "
                        + f"{identity_row.get('identity')} (similarity {identity_row.get('similarity')})"
                    )
                st.markdown("**Resolved transcript hypothesis:** " + (clean_text(item.get("transcript_hypothesis")) or "—"))
                context_row = contextual_rows.get(speaker) or {}
                if context_row:
                    resolved_meaning = clean_text(context_row.get("resolved_meaning"))
                    raw_context_text = clean_text(context_row.get("raw_asr_hypothesis"))
                    if resolved_meaning and resolved_meaning != raw_context_text:
                        st.markdown("**Context-resolved meaning:** " + resolved_meaning)
                    accepted_ambiguities = [
                        row for row in context_row.get("ambiguities") or []
                        if isinstance(row, dict) and row.get("accepted")
                    ]
                    accepted_roles = [
                        row for row in context_row.get("entity_roles") or []
                        if isinstance(row, dict) and row.get("accepted")
                    ]
                    if accepted_ambiguities or accepted_roles:
                        with st.expander("Contextual ambiguity / role resolution", expanded=True):
                            for ambiguity in accepted_ambiguities:
                                role = clean_text(ambiguity.get("semantic_role"))
                                role_text = f" → {role}" if role else ""
                                st.write(
                                    f"{ambiguity.get('observed')} → {ambiguity.get('interpreted_as')}{role_text} "
                                    f"({ambiguity.get('confidence')})"
                                )
                                if ambiguity.get("evidence_spans"):
                                    st.caption("Context cues: " + " | ".join(str(x) for x in ambiguity.get("evidence_spans")))
                            for role_row in accepted_roles:
                                st.write(
                                    f"{role_row.get('mention')} → role: {role_row.get('role')} "
                                    f"({role_row.get('confidence')})"
                                )
                whisper_original = clean_text(item.get("whisper_transcript_hypothesis"))
                if whisper_original and whisper_original != clean_text(item.get("transcript_hypothesis")):
                    st.caption("Whisper hypothesis: " + whisper_original)
                st.markdown("**Languages:** " + (", ".join(item.get("languages") or []) or "unknown"))
                st.markdown("**Code switching:** " + ("Yes" if item.get("code_switching") else "No"))
                st.caption("ASR resolution: " + (clean_text(item.get("asr_resolution_source")) or "whisper"))
                if item.get("indic_hypotheses"):
                    with st.expander("IndicConformer hypotheses", expanded=False):
                        st.json(item.get("indic_hypotheses"))

        st.subheader("Machine speaker turns")
        turns = (machine.get("diarization") or {}).get("exclusive_speaker_turns") or []
        st.dataframe(pd.DataFrame(turns), use_container_width=True, hide_index=True)

    with tabs[2]:
        st.subheader("Foreground speech and context residual")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Foreground speech layer**")
            st.audio(wav_bytes(arrays["speech_layer"]))
        with c2:
            st.markdown("**Context residual: background voices + environmental sounds**")
            st.audio(wav_bytes(arrays["background_layer"]))

        extra_cols = st.columns(2)
        with extra_cols[0]:
            st.markdown("**Background conversation layer**")
            st.audio(wav_bytes(arrays.get("background_speech_layer", np.zeros_like(arrays["original"]))))
        with extra_cols[1]:
            st.markdown("**Uncertain / non-foreground speech layer**")
            st.audio(wav_bytes(arrays.get("uncertain_speech_layer", np.zeros_like(arrays["original"]))))

        sep = machine.get("layer_separation") or {}
        st.caption(
            f"Method: {sep.get('method')}. {sep.get('context_policy') or sep.get('limitation', '')}"
        )

        bg = machine.get("background_analysis") or {}
        efficiency = bg.get("efficiency") or {}
        if efficiency:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Windows classified", efficiency.get("windows_classified", 0))
            e2.metric("Windows skipped", efficiency.get("windows_skipped", 0))
            e3.metric("AST batch calls", efficiency.get("batched_forward_calls", 0))
            e4.metric("Admitted events", efficiency.get("scene_event_count", 0))
            if efficiency.get("single_window_fallback_calls"):
                st.caption(
                    "AST batching fell back to single-window inference for "
                    f"{efficiency.get('single_window_fallback_calls')} window(s) because the local feature extractor rejected batching."
                )

        admitted = bg.get("scene_background_evidence") or []
        if admitted:
            descriptions = [
                clean_text(row.get("narrative_description"))
                for row in admitted
                if isinstance(row, dict) and clean_text(row.get("narrative_description"))
            ]
            if descriptions:
                st.markdown("**What DHVANI hears in the background**")
                for description in descriptions:
                    st.markdown(f"- {description}")
            st.markdown("**Background evidence admitted into scene reasoning**")
            st.dataframe(pd.DataFrame(admitted), use_container_width=True, hide_index=True)

        events = bg.get("events") or []
        if not events:
            st.info("No background event candidate crossed the configured threshold.")
        else:
            st.subheader("Background event candidates")
            st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)
            for index, event in enumerate(events[:16]):
                with st.expander(
                    f"{index+1}. {event.get('label')} · "
                    f"{event.get('start_seconds')}–{event.get('end_seconds')} s · "
                    f"score {event.get('maximum_score')}",
                    expanded=False,
                ):
                    clip = event_clip(
                        arrays["background_layer"],
                        event.get("start_seconds", 0),
                        event.get("end_seconds", 0),
                    )
                    if clip.size:
                        st.audio(wav_bytes(clip))
                    st.caption(
                        "This is the residual-background interval around the candidate. "
                        "It may still contain more than one acoustic source."
                    )

    with tabs[3]:
        st.markdown('<div class="trained">', unsafe_allow_html=True)
        st.subheader("OUR TRAINED COMPONENT — DHVANI QLoRA")
        st.write(
            "The adapter below is the model trained on the generated 5,000-example "
            "joint speech/non-speech supervision set. The other experts are runtime checks."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        proof = adapter_artifact_proof(adapter_text, compute_hash=False)
        st.json(proof)

        c1, c2, c3 = st.columns(3)
        c1.metric("Training examples", "4,500")
        c2.metric("Validation loss", "0.1417")
        c3.metric("Locked-test loss", "0.1589")
        st.caption(
            "These are structured-generation losses, not WER/F1/DER/overall accuracy."
        )

        st.markdown("**Normalized DHVANI adapter evidence**")
        st.json(machine.get("adapter_evidence") or {})
        with st.expander("Raw trained-adapter response"):
            st.code(machine.get("raw_adapter_response", ""), language="json")

        if st.button("Run qualitative BASE vs LoRA ablation on this same audio"):
            try:
                bundle = core.load_model_bundle(adapter_text)
                raw_base = generate_base_audio_evidence(
                    bundle,
                    arrays["original"],
                    machine.get("audio_name", "audio.wav"),
                    max_new_tokens,
                )
                st.session_state["base_ablation_raw"] = raw_base
                st.session_state["base_ablation_parsed"] = core.parse_json_response(raw_base)
            except Exception as error:
                st.error(str(error))

        if "base_ablation_raw" in st.session_state:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Base Qwen — adapter disabled**")
                if st.session_state.get("base_ablation_parsed"):
                    st.json(st.session_state["base_ablation_parsed"])
                else:
                    st.code(st.session_state["base_ablation_raw"])
            with c2:
                st.markdown("**Qwen + trained DHVANI LoRA**")
                st.json(machine.get("adapter_evidence") or {})
            st.info(
                "This is a qualitative single-clip ablation. Do not turn it into a quantitative "
                "accuracy claim; the same unseen benchmark must be used for measured comparisons."
            )

    with tabs[4]:
        st.subheader("Human correction workspace")
        st.caption(
            "Machine output is preserved. Corrections are stored separately, so every accepted "
            "or rejected speaker/event decision remains auditable."
        )

        defaults = st.session_state.get("review_defaults") or machine_review_defaults(machine)
        reviewer = st.text_input("Reviewer name", key="reviewer_name")
        use_for = st.selectbox(
            "Review purpose",
            [
                "Development / error analysis",
                "Unseen evaluation candidate",
                "Future training candidate",
            ],
        )

        st.markdown("### 1. Correct speaker diarization")
        st.caption(
            "Set each turn's role explicitly. Background voices remain acoustic evidence but must not "
            "become foreground ASR targets. Edit speaker IDs/times, add missed turns, or delete false turns."
        )
        turn_df = pd.DataFrame(
            defaults["turn_rows"],
            columns=["speaker", "role", "start_seconds", "end_seconds"],
        )
        edited_turn_df = st.data_editor(
            turn_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"turn_editor_{st.session_state.get('review_seed')}",
            column_config={
                "speaker": st.column_config.TextColumn(required=True),
                "role": st.column_config.SelectboxColumn(
                    "Role",
                    options=["foreground", "background", "uncertain"],
                    required=True,
                    help=(
                        "Foreground = prominent/in-focus speech target. Background = audible voice "
                        "kept out of foreground transcript. Uncertain = needs reviewer judgment."
                    ),
                ),
                "start_seconds": st.column_config.NumberColumn(min_value=0.0, max_value=20.0, step=0.05),
                "end_seconds": st.column_config.NumberColumn(min_value=0.0, max_value=20.0, step=0.05),
            },
        )
        corrected_turns = normalize_turns(
            edited_turn_df.to_dict(orient="records"),
            machine.get("analysed_duration_seconds", 20.0),
        )

        corrected_stems = build_speaker_stems(arrays["speech_layer"], corrected_turns)
        if corrected_stems:
            st.markdown("**Corrected speaker lanes preview**")
            lane_cols = st.columns(min(3, max(1, len(corrected_stems))))
            for idx, (speaker, stem) in enumerate(sorted(corrected_stems.items())):
                with lane_cols[idx % len(lane_cols)]:
                    st.caption(speaker)
                    st.audio(wav_bytes(stem))

        st.markdown("### 2. Correct per-speaker transcript")
        st.caption(
            "Foreground speakers may carry transcript targets. If a speaker is marked background above, "
            "their lexical text is suppressed from final foreground evidence even if a machine ASR string exists."
        )
        transcript_df = pd.DataFrame(
            defaults["transcript_rows"],
            columns=["speaker", "transcript", "languages"],
        )
        edited_transcript_df = st.data_editor(
            transcript_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"transcript_editor_{st.session_state.get('review_seed')}",
        )
        corrected_transcripts = edited_transcript_df.fillna("").to_dict(orient="records")

        st.markdown("### 3. Correct background sounds")
        sound_df = pd.DataFrame(
            defaults["sound_rows"],
            columns=[
                "decision",
                "reviewer_label",
                "category",
                "start_seconds",
                "end_seconds",
                "machine_score",
                "reviewer_notes",
            ],
        )
        edited_sound_df = st.data_editor(
            sound_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"sound_editor_{st.session_state.get('review_seed')}",
            column_config={
                "decision": st.column_config.SelectboxColumn(options=DECISIONS, required=True),
                "start_seconds": st.column_config.NumberColumn(min_value=0.0, max_value=20.0, step=0.05),
                "end_seconds": st.column_config.NumberColumn(min_value=0.0, max_value=20.0, step=0.05),
                "machine_score": st.column_config.NumberColumn(disabled=True),
            },
        )
        corrected_sounds = edited_sound_df.fillna("").to_dict(orient="records")

        st.markdown("### 4. Correct foreground/background interpretation")
        c1, c2, c3 = st.columns(3)
        foreground_text = c1.selectbox(
            "Foreground speech",
            TRISTATE,
            index=TRISTATE.index(defaults["foreground"]),
        )
        background_text = c2.selectbox(
            "Background speech",
            TRISTATE,
            index=TRISTATE.index(defaults["background_speech"]),
        )
        code_text = c3.selectbox(
            "Code switching",
            TRISTATE,
            index=TRISTATE.index(defaults["code_switching"]),
        )
        corrected_languages = st.multiselect(
            "Languages present",
            ["Telugu", "Hindi", "English"],
            default=[x for x in defaults["languages"] if x in {"Telugu", "Hindi", "English"}],
        )

        what_text = st.text_area(
            "Corrected total interpretation",
            value=defaults["what_is_happening"],
            height=100,
        )
        setting_text = st.text_input("Supported setting (or 'uncertain')", value=defaults["likely_setting"])
        reasoning_text = st.text_area("Evidence relationship / reasoning", value=defaults["reasoning"], height=100)
        uncertainty_text = st.text_area("Uncertainty / unsupported details", value=defaults["uncertainty"], height=80)

        corrected_evidence = normalized_corrected_evidence(
            machine,
            corrected_turns,
            corrected_transcripts,
            corrected_sounds,
            tri_to_value(foreground_text),
            tri_to_value(background_text),
            corrected_languages,
            tri_to_value(code_text),
        )

        if st.button("Regenerate interpretation from corrected evidence", use_container_width=True):
            try:
                bundle = core.load_model_bundle(adapter_text)
                raw_corrected_context = core.generate_contextual_speech_resolution(
                    bundle, corrected_evidence, max_new_tokens=min(max_new_tokens, 240)
                )
                corrected_evidence["contextual_speech_resolution"] = core.normalize_contextual_speech_resolution(
                    raw_corrected_context, corrected_evidence
                )
                corrected_evidence["resolved_scene_state"] = core.build_resolved_scene_state(corrected_evidence)
                raw_corrected = core.generate_final_reasoning(
                    bundle,
                    corrected_evidence,
                    max_new_tokens,
                    explanation_language,
                )
                parsed_corrected = core.parse_final_reasoning_response(
                    raw_corrected,
                    corrected_evidence,
                    explanation_language,
                )
                parsed_corrected = core.enforce_evidence_boundaries(
                    parsed_corrected,
                    corrected_evidence,
                    explanation_language,
                )
                st.session_state["corrected_reasoning_raw"] = raw_corrected
                st.session_state["corrected_reasoning"] = parsed_corrected
                st.success("Regenerated from the corrected evidence.")
            except Exception as error:
                st.error(str(error))

        if st.session_state.get("corrected_reasoning"):
            st.markdown("**Regenerated scene paragraph**")
            regenerated = st.session_state["corrected_reasoning"]
            regenerated_paragraph = core.sanitize_scene_paragraph(
                regenerated.get("what_is_happening") if isinstance(regenerated, dict) else ""
            )
            if regenerated_paragraph:
                st.write(regenerated_paragraph)
            else:
                st.warning("The corrected-evidence reasoner produced no usable paragraph.")
            with st.expander("Regenerated audit object", expanded=False):
                st.json(regenerated)

        human_review = {
            "reviewed_at": datetime.now().astimezone().isoformat(),
            "reviewer": reviewer,
            "use_for": use_for,
            "speaker_turns": corrected_turns,
            "speaker_transcripts": corrected_transcripts,
            "background_sound_events": corrected_sounds,
            "foreground_speech": tri_to_value(foreground_text),
            "background_speech": tri_to_value(background_text),
            "languages_present": corrected_languages,
            "code_switching": tri_to_value(code_text),
            "corrected_interpretation": {
                "what_is_happening": what_text,
                "likely_setting": setting_text,
                "reasoning": reasoning_text,
                "uncertainty": uncertainty_text,
            },
            "regenerated_from_corrected_evidence": st.session_state.get("corrected_reasoning"),
            "review_policy": (
                "Human correction is stored separately from machine predictions. "
                "Rejected background candidates are not ground truth."
            ),
        }

        export_preview = {
            "schema_version": "dhvani_human_review_preview_1.0",
            "audio_name": machine.get("audio_name"),
            "machine_analysis": serialize_machine_for_json(machine),
            "human_review": human_review,
        }
        st.download_button(
            "Download corrected review JSON",
            data=json.dumps(export_preview, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
            file_name=f"dhvani_review_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )

        if st.button("Save full review session locally", type="primary", use_container_width=True):
            if not reviewer.strip():
                st.error("Enter the reviewer name before saving.")
            else:
                try:
                    saved = save_review_session(
                        project_root=PROJECT_ROOT,
                        audio_name=machine.get("audio_name", "audio.wav"),
                        original_audio=arrays["original"],
                        speech_layer=arrays["speech_layer"],
                        background_layer=arrays["background_layer"],
                        speaker_stems=corrected_stems,
                        machine_result=serialize_machine_for_json(machine),
                        human_review=human_review,
                    )
                    index_path = append_review_index(PROJECT_ROOT, saved["payload"])
                    st.success(f"Saved review session: {saved['folder']}")
                    st.caption(f"Review index: {index_path}")
                except Exception as error:
                    st.error(str(error))

        if use_for == "Unseen evaluation candidate":
            st.warning(
                "If this clip is later used to tune prompts/rules/model weights, stop calling it "
                "a locked test sample. Move it to development data."
            )

    with tabs[5]:
        st.subheader("Why this implementation is defensible")

        st.markdown("### Two expected deliverables")
        st.success("1. Joint speech + non-speech supervision dataset: 5,000 balanced examples.")
        st.success("2. AI model trained on that dataset: Qwen2.5-Omni-3B DHVANI 4-bit QLoRA.")

        st.markdown("### Training proof")
        st.json(TRAINING_PROOF)

        st.markdown("### Full inference architecture")
        st.dataframe(pd.DataFrame(judge_ready_architecture()), use_container_width=True, hide_index=True)

        st.markdown("### Claims the team can safely defend")
        for line in defense_lines():
            st.markdown(f"- {line}")

        st.markdown("### What this new review studio adds")
        st.write(
            "The original prototype was speaker-aware but did not fully expose timestamped diarization. "
            "This studio now makes the speaker lanes, residual background layer, candidate events, "
            "machine-vs-human corrections, and time relationships directly inspectable. "
            "That strengthens the demo without changing the scientific claim: the trained DHVANI adapter "
            "is the learned contribution; specialists improve reliability and auditability."
        )

        st.markdown("### Important limitation")
        st.warning(
            "Speaker stems are generated from exclusive diarization plus a speech-dominant spectral layer. "
            "They are useful for 20-second review and correction, but overlapping speakers are not claimed "
            "to be perfectly source-separated. Background event clips are time-isolated residual intervals, "
            "not guaranteed pure single-source stems."
        )

        with st.expander("Raw fused evidence supplied to final reasoning"):
            st.json(machine.get("fused_evidence") or {})
        with st.expander("Contextual lexical / role resolution"):
            st.json(machine.get("contextual_speech_resolution") or {})
        with st.expander("Raw contextual resolver response"):
            st.code(machine.get("raw_contextual_speech_resolution", ""), language="json")
        with st.expander("Raw final reasoner response"):
            st.code(machine.get("raw_final_response", ""), language="json")

st.divider()
st.caption(
    "DHVANI research prototype · Telugu / Hindi / English · candidate evidence remains uncertain until reviewed."
)
