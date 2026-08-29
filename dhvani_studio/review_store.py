from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .layered_audio import SAMPLE_RATE, event_clip, save_wav


def slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
    return value.strip("_") or "audio"


def session_id(audio_name: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{slug(Path(audio_name).stem)[:60]}"


def save_review_session(
    project_root: str | Path,
    audio_name: str,
    original_audio: np.ndarray,
    speech_layer: np.ndarray,
    background_layer: np.ndarray,
    speaker_stems: dict[str, np.ndarray],
    machine_result: dict[str, Any],
    human_review: dict[str, Any],
) -> dict[str, Any]:
    project_root = Path(project_root)
    sid = session_id(audio_name)
    destination = project_root / "review_sessions" / sid
    layers = destination / "layers"
    speakers = destination / "speakers"
    background_events_dir = destination / "background_events"
    destination.mkdir(parents=True, exist_ok=False)
    layers.mkdir(parents=True, exist_ok=True)
    speakers.mkdir(parents=True, exist_ok=True)
    background_events_dir.mkdir(parents=True, exist_ok=True)

    original_path = save_wav(destination / "original.wav", original_audio, SAMPLE_RATE)
    speech_path = save_wav(layers / "speech_layer.wav", speech_layer, SAMPLE_RATE)
    background_path = save_wav(layers / "background_residual.wav", background_layer, SAMPLE_RATE)

    speaker_paths: dict[str, str] = {}
    for speaker, stem in sorted(speaker_stems.items()):
        path = save_wav(speakers / f"{slug(speaker)}.wav", stem, SAMPLE_RATE)
        speaker_paths[speaker] = str(path.relative_to(destination))

    background_event_paths: list[dict[str, Any]] = []
    for index, event in enumerate((human_review or {}).get("background_sound_events") or []):
        if not isinstance(event, dict):
            continue
        try:
            start = float(event.get("start_seconds") or 0.0)
            end = float(event.get("end_seconds") or 0.0)
        except (TypeError, ValueError):
            continue
        clip = event_clip(background_layer, start, end)
        if clip.size == 0:
            continue
        label = slug(event.get("reviewer_label") or event.get("label") or f"event_{index:02d}")[:48]
        decision = slug(event.get("decision") or "uncertain")
        event_path = save_wav(
            background_events_dir / f"{index:02d}_{decision}_{label}.wav",
            clip,
            SAMPLE_RATE,
        )
        background_event_paths.append(
            {
                "index": index,
                "decision": event.get("decision"),
                "label": event.get("reviewer_label") or event.get("label"),
                "start_seconds": start,
                "end_seconds": end,
                "audio": str(event_path.relative_to(destination)),
            }
        )

    payload = {
        "schema_version": "dhvani_review_session_1.0",
        "session_id": sid,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_audio_name": audio_name,
        "audio": {
            "original": str(original_path.relative_to(destination)),
            "speech_layer": str(speech_path.relative_to(destination)),
            "background_layer": str(background_path.relative_to(destination)),
            "speaker_stems": speaker_paths,
            "background_event_clips": background_event_paths,
            "sample_rate_hz": SAMPLE_RATE,
            "maximum_demo_seconds": 20,
        },
        "machine_analysis": machine_result,
        "human_review": human_review,
        "provenance": {
            "machine_output_preserved": True,
            "human_review_stored_separately": True,
            "trained_adapter_modified": False,
        },
    }

    json_path = destination / "review.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return {
        "session_id": sid,
        "folder": str(destination),
        "json_path": str(json_path),
        "payload": payload,
    }


def append_review_index(project_root: str | Path, payload: dict[str, Any]) -> Path:
    root = Path(project_root)
    index_path = root / "review_sessions" / "review_index.jsonl"
    index_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "session_id": payload.get("session_id"),
        "created_at": payload.get("created_at"),
        "source_audio_name": payload.get("source_audio_name"),
        "reviewer": (payload.get("human_review") or {}).get("reviewer"),
        "use_for": (payload.get("human_review") or {}).get("use_for"),
        "review_json": f"{payload.get('session_id')}/review.json",
    }

    with index_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return index_path
