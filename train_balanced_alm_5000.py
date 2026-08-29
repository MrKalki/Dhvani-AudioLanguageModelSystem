"""Prepare 5,000 balanced audio-language examples and train DHVANI QLoRA.

This is deliberately standalone.  It does not import the old DHVANI
``dataset_utils.py`` or ``audio_io.py`` modules.  It asks for:

1. the corrected DHVANI JSON file,
2. the folder containing the matching DHVANI audio clips, and
3. an output folder.

The default 5,000-example pilot contains 20% human-corrected DHVANI examples,
30% FLEURS Telugu/Hindi/English speech, 30% ESC-50 environmental audio, and
20% speech-plus-background mixtures constructed from FLEURS and ESC-50.

Only the selected human annotation object is read from the DHVANI JSON.
Stored machine predictions are never used as training inputs or labels.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np


# Progress-display changes do not alter the prepared-data schema, so this stays
# compatible with manifests created by the original 1.0.0 trainer.
PROGRAM_VERSION = "1.0.0"
SAMPLE_RATE = 16_000
DEFAULT_TOTAL_EXAMPLES = 5_000
DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-3B"
SUPPORTED_AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"}
PARTITION_WEIGHTS = {"train": 0.90, "validation": 0.05, "test": 0.05}
SOURCE_WEIGHTS = {"dhvani": 0.20, "fleurs": 0.30, "esc50": 0.30, "mixture": 0.20}
FLEURS_LANGUAGES = {
    "te_in": "Telugu",
    "hi_in": "Hindi",
    "en_us": "English",
}

SYSTEM_PROMPT = """You are DHVANI, an audio-language understanding model.
Listen in layers before answering: (1) prominent foreground speech and its
meaning, (2) other speakers or background speech, (3) non-speech sounds, and
(4) relationships among those clues.  Infer a setting only when multiple clues
support it.  Do not turn distant voices into a foreground transcript.  Do not
copy a training scene or invent exact words.  Preserve Telugu in Telugu script,
Hindi in Devanagari, and English in Latin script.  Prefer a short reliable
excerpt over a forced word-for-word transcript.  Be concise, avoid repeated
phrases, and state uncertainty when evidence is ambiguous."""

INTEGRATED_INSTRUCTIONS = [
    "Listen to the complete clip. Separate foreground speech, background speech, and non-speech. Explain briefly what is happening and which clues support the scene.",
    "Analyse this audio in layers. Give the main speech meaning if reliable, the important background sounds, and a cautious combined scene inference.",
    "What is happening in this clip? Reason jointly from prominent voices and non-speech, without forcing a verbatim transcript or guessing unsupported details.",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def natural_key(text: str) -> list[Any]:
    return [int(piece) if piece.isdigit() else piece.casefold() for piece in re.split(r"(\d+)", text)]


def clean_path_input(value: str) -> Path:
    return Path(value.strip().strip('"').strip("'")).expanduser().resolve()


def ask_path(value: str | None, prompt: str, expect: str) -> Path:
    path = clean_path_input(value) if value else clean_path_input(input(prompt))
    if expect == "file" and not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if expect == "dir" and not path.is_dir():
        raise NotADirectoryError(f"Folder not found: {path}")
    if expect == "output":
        path.mkdir(parents=True, exist_ok=True)
    return path


def load_project_env() -> None:
    """Load a project-local .env without requiring python-dotenv."""
    candidates = [Path(__file__).resolve().parent / ".env", Path.cwd() / ".env"]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        for raw in candidate.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if name:
                os.environ.setdefault(name, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a balanced 5,000-example DHVANI pilot and train a Qwen2.5-Omni QLoRA adapter."
    )
    parser.add_argument("--dataset", help="Corrected DHVANI JSON file")
    parser.add_argument("--audio-dir", help="Folder containing the corrected clips")
    parser.add_argument("--output-dir", help="Folder for public cache, reports, checkpoints, and weights")
    parser.add_argument("--total-examples", type=int, default=DEFAULT_TOTAL_EXAMPLES)
    parser.add_argument("--model-id", default=os.getenv("ALM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--maximum-seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=int(os.getenv("DHVANI_SEED", "42")))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from the newest Trainer checkpoint")
    parser.add_argument(
        "--accept-research-licenses",
        action="store_true",
        help="Acknowledge the displayed source licenses without the interactive YES prompt",
    )
    args = parser.parse_args()
    if args.prepare_only and args.train_only:
        parser.error("--prepare-only and --train-only cannot be used together")
    if args.total_examples < 1_000:
        parser.error("--total-examples must be at least 1000 for the balanced recipe")
    if args.maximum_seconds <= 0:
        parser.error("--maximum-seconds must be positive")
    return args


def apportion(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    raw = {key: total * float(weight) / sum(weights.values()) for key, weight in weights.items()}
    result = {key: int(math.floor(value)) for key, value in raw.items()}
    remaining = total - sum(result.values())
    order = sorted(weights, key=lambda key: (raw[key] - result[key], key), reverse=True)
    for key in order[:remaining]:
        result[key] += 1
    return result


def build_quota_matrix(total: int) -> dict[str, dict[str, int]]:
    partition_totals = apportion(total, PARTITION_WEIGHTS)
    return {
        partition: apportion(partition_total, SOURCE_WEIGHTS)
        for partition, partition_total in partition_totals.items()
    }


def normalized_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def normalized_label(value: Any) -> str:
    text = normalized_text(value).casefold().replace("&", " and ")
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE).strip("_")
    aliases = {
        "random_noice": "unidentified_noise",
        "random_noise": "unidentified_noise",
        "room": "room_ambience",
        "classroom_background_noise": "classroom_ambience",
        "classroom_background": "classroom_ambience",
        "crowd": "crowd_voices",
        "distant_background_speech": "background_speech",
        "background_conversation": "background_speech",
        "music_or_singing": "music",
    }
    return aliases.get(text, text)


def unique_nonempty(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = normalized_text(value)
        if not text or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        result.append(text)
    return result


def compact_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def short_display_name(value: Any, fallback: str) -> str:
    """Return a console-safe source filename/identifier."""
    if isinstance(value, Mapping):
        value = value.get("path") or value.get("filename") or value.get("id")
    text = normalized_text(value) or fallback
    text = text.replace("\r", " ").replace("\n", " ")
    try:
        name = Path(text).name
    except (TypeError, ValueError, OSError):
        name = text
    return (name or text)[:88]


def live_progress(stage: str, current: int, total: int, filename: str, status: str) -> None:
    """Refresh one informative progress line without flooding the terminal."""
    percentage = (100.0 * current / total) if total else 0.0
    message = (
        f"  {stage}: {current:4d}/{total:<4d} "
        f"({percentage:6.2f}%) | {status:<9} | {filename}"
    )
    print("\r" + message[:158].ljust(158), end="", flush=True)


def finish_progress(message: str) -> None:
    print("\r" + message[:158].ljust(158), flush=True)


def load_audio(path: str | Path, maximum_seconds: float) -> np.ndarray:
    try:
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as error:
        raise RuntimeError("Install soundfile and scipy from requirements_balanced.txt") from error

    audio, sample_rate = sf.read(str(path), always_2d=False, dtype="float32")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError(f"No usable mono audio in {path}")
    if int(sample_rate) != SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, int(sample_rate) // divisor).astype(np.float32)
    maximum_samples = max(1, int(float(maximum_seconds) * SAMPLE_RATE))
    audio = audio[:maximum_samples]
    return np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def decode_audio_value(value: Any, maximum_seconds: float) -> np.ndarray:
    """Decode a datasets Audio value after decoding was disabled."""
    try:
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as error:
        raise RuntimeError("Install soundfile and scipy from requirements_balanced.txt") from error

    array: np.ndarray | None = None
    sample_rate: int | None = None
    if isinstance(value, Mapping):
        if value.get("array") is not None:
            array = np.asarray(value["array"], dtype=np.float32)
            sample_rate = int(value.get("sampling_rate") or SAMPLE_RATE)
        elif value.get("bytes") is not None:
            array, sample_rate = sf.read(io.BytesIO(value["bytes"]), always_2d=False, dtype="float32")
        elif value.get("path"):
            return load_audio(value["path"], maximum_seconds)
    elif isinstance(value, (str, Path)):
        return load_audio(value, maximum_seconds)
    elif hasattr(value, "get_all_samples"):
        decoded = value.get_all_samples()
        data = getattr(decoded, "data", decoded)
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        array = np.asarray(data, dtype=np.float32)
        sample_rate = int(getattr(decoded, "sample_rate", SAMPLE_RATE))

    if array is None or sample_rate is None:
        raise ValueError(f"Unsupported audio payload: {type(value).__name__}")
    if array.ndim == 2:
        array = array.mean(axis=0 if array.shape[0] <= 8 else 1)
    array = np.asarray(array, dtype=np.float32).reshape(-1)
    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        array = resample_poly(array, SAMPLE_RATE // divisor, sample_rate // divisor).astype(np.float32)
    array = array[: max(1, int(maximum_seconds * SAMPLE_RATE))]
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")


def disable_dataset_decoding(dataset: Any) -> Any:
    try:
        return dataset.decode(False)
    except (AttributeError, TypeError):
        from datasets import Audio

        return dataset.cast_column("audio", Audio(decode=False))


def source_records(document: Any) -> list[dict[str, Any]]:
    if isinstance(document, list):
        records = document
    elif isinstance(document, Mapping):
        records = next(
            (
                document[key]
                for key in ("recordings", "records", "data", "samples")
                if isinstance(document.get(key), list)
            ),
            None,
        )
    else:
        records = None
    if not isinstance(records, list) or not records:
        raise ValueError("Could not find a non-empty recordings/records/data list in the corrected JSON")
    return [dict(record) for record in records if isinstance(record, Mapping)]


def select_annotation(record: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    for key in ("training_annotation", "human_annotation_repaired", "human_annotation"):
        value = record.get(key)
        if isinstance(value, Mapping) and value:
            return dict(value), key
    raise ValueError(f"Record {record.get('clip_id') or record.get('file_name')} has no human annotation")


def index_audio_folder(audio_root: Path) -> tuple[dict[str, list[Path]], dict[str, Path]]:
    by_name: dict[str, list[Path]] = defaultdict(list)
    by_relative: dict[str, Path] = {}
    for path in audio_root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in SUPPORTED_AUDIO:
            continue
        by_name[path.name.casefold()].append(path.resolve())
        relative = path.relative_to(audio_root).as_posix().casefold()
        by_relative[relative] = path.resolve()
    if not by_relative:
        raise ValueError(f"No supported audio files found under {audio_root}")
    return by_name, by_relative


def resolve_record_audio(
    record: Mapping[str, Any], by_name: Mapping[str, list[Path]], by_relative: Mapping[str, Path]
) -> Path:
    relative = normalized_text(record.get("relative_path")).replace("\\", "/").casefold()
    if relative and relative in by_relative:
        return by_relative[relative]
    names = unique_nonempty(
        [record.get("file_name"), Path(relative).name if relative else "", record.get("clip_id")]
    )
    for name in names:
        candidates = [name]
        if not Path(name).suffix:
            candidates.extend(name + extension for extension in sorted(SUPPORTED_AUDIO))
        for candidate in candidates:
            matches = by_name.get(Path(candidate).name.casefold(), [])
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(
                    f"Ambiguous audio filename {candidate!r}; use relative_path in the JSON to disambiguate"
                )
    identity = record.get("clip_id") or record.get("file_name") or "<unknown>"
    raise FileNotFoundError(f"No matching audio found for record {identity}")


def annotation_evidence(record: Mapping[str, Any], annotation: Mapping[str, Any]) -> dict[str, Any]:
    turns = []
    metadata_phrases = (
        "individual speaker identification unreliable",
        "group conversation",
        "unintelligible",
        "partially unclear",
        "speaker unclear",
        "uncertain",
    )
    for raw_turn in annotation.get("speaker_turns") or []:
        if not isinstance(raw_turn, Mapping):
            continue
        text = normalized_text(raw_turn.get("text"))
        if not text or any(phrase in text.casefold() for phrase in metadata_phrases):
            continue
        turns.append(
            {
                "speaker": normalized_text(raw_turn.get("speaker")) or "UNKNOWN_FOREGROUND_SPEAKER",
                "text": text,
                "start": float(raw_turn.get("start_seconds") or 0.0),
                "end": float(raw_turn.get("end_seconds") or 0.0),
            }
        )
    contains_speech = bool(
        annotation.get("foreground_speech_present", annotation.get("contains_speech", bool(turns)))
    )
    transcript = normalized_text(annotation.get("transcript"))
    if transcript.startswith("[") and transcript.endswith("]"):
        transcript = ""
    languages = unique_nonempty(annotation.get("languages_present") or [])

    accepted_sounds: list[str] = []
    uncertain_sounds: list[str] = []
    sound_categories: list[str] = []
    for event in annotation.get("sound_events") or []:
        if not isinstance(event, Mapping):
            continue
        decision = normalized_text(event.get("decision")).casefold()
        label = normalized_label(event.get("label"))
        category = normalized_label(event.get("category"))
        if not label or decision == "reject":
            continue
        if decision == "accept":
            accepted_sounds.append(label)
            if category:
                sound_categories.append(category)
        elif decision == "uncertain":
            uncertain_sounds.append(label)
    accepted_sounds = unique_nonempty(accepted_sounds)
    uncertain_sounds = [item for item in unique_nonempty(uncertain_sounds) if item not in accepted_sounds]
    environments = unique_nonempty(normalized_label(item) for item in annotation.get("environment_tags") or [])

    foreground_labels = {
        turn["speaker"]
        for turn in turns
        if turn["speaker"] and "background" not in turn["speaker"].casefold()
    }
    group_foreground = any("group" in label.casefold() or "multiple" in label.casefold() for label in foreground_labels)
    speaker_count: int | str = len(foreground_labels)
    if group_foreground:
        speaker_count = "group_or_multiple"
    if not contains_speech:
        speaker_count = 0

    background_speech = any(
        "background_speech" in value or "crowd" in value or "murmur" in value
        for value in accepted_sounds + environments + sound_categories
    )
    excerpt_source = " ".join(turn["text"] for turn in turns) or transcript
    excerpt_words = excerpt_source.split()
    excerpt = " ".join(excerpt_words[:12])
    if len(excerpt_words) > 12:
        excerpt += "…"

    scene_description = normalized_text(annotation.get("scene_description"))
    semantic_hint = ""
    semantic_markers = (
        "explain", "discuss", "ask", "answer", "introduc", "teach", "talk about",
        "program", "development", "memory", "topic", "conversation", "interact",
    )
    environment_markers = (
        "audible", "ambience", "noise", "background", "reverber", "echo", "fan",
        "wind", "footstep", "music", "sound",
    )
    sentences = re.split(r"(?<=[.!?])\s+", scene_description)
    for sentence in sentences:
        lower = sentence.casefold()
        if any(marker in lower for marker in semantic_markers) and not all(
            marker in lower for marker in ("background", "conversation")
        ):
            semantic_hint = sentence[:260]
            break
    if not semantic_hint:
        for sentence in sentences:
            lower = sentence.casefold()
            if sentence and not any(marker in lower for marker in environment_markers):
                semantic_hint = sentence[:260]
                break

    return {
        "foreground_speech": contains_speech,
        "background_speech": background_speech,
        "languages": languages,
        "code_switching": bool(annotation.get("code_switch_detected", len(languages) > 1)),
        "speaker_count": speaker_count,
        "excerpt": excerpt if contains_speech else "",
        "accepted_sounds": accepted_sounds,
        "uncertain_sounds": uncertain_sounds,
        "environment": environments,
        "semantic_hint": semantic_hint,
        "scene_description": scene_description,
        "reviewer_notes": normalized_text(annotation.get("reviewer_notes")),
    }


def load_dhvani_records(dataset_path: Path, audio_root: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    document = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    records = source_records(document)
    by_name, by_relative = index_audio_folder(audio_root)
    prepared: list[dict[str, Any]] = []
    annotation_sources: Counter[str] = Counter()
    identities: set[str] = set()
    for index, record in enumerate(records):
        annotation, source = select_annotation(record)
        identity = normalized_text(record.get("clip_id") or record.get("file_name") or f"record_{index:05d}")
        if identity.casefold() in identities:
            raise ValueError(f"Duplicate DHVANI record identity: {identity}")
        identities.add(identity.casefold())
        path = resolve_record_audio(record, by_name, by_relative)
        prepared.append(
            {
                "record_id": identity,
                "file_name": normalized_text(record.get("file_name")) or path.name,
                "audio_path": str(path),
                "annotation_source": source,
                "evidence": annotation_evidence(record, annotation),
            }
        )
        annotation_sources[source] += 1
    return prepared, dict(annotation_sources)


def split_dhvani_records(records: Sequence[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        stem = Path(record["file_name"]).stem
        series = re.sub(r"(?:[_ -]?\d+)$", "", stem).casefold() or stem.casefold()
        by_series[series].append(record)

    blocks: list[list[dict[str, Any]]] = []
    for series in sorted(by_series):
        ordered = sorted(by_series[series], key=lambda item: natural_key(item["file_name"]))
        blocks.extend(ordered[index : index + 5] for index in range(0, len(ordered), 5))
    rng = random.Random(seed)
    rng.shuffle(blocks)
    # The model-level examples use a 90/5/5 split, but the smaller private
    # clip pool uses 80/10/10.  This leaves enough independent clips in the
    # domain validation/test partitions without changing the final 4,500/250/250
    # example totals.
    block_counts = apportion(len(blocks), {"train": 0.80, "validation": 0.10, "test": 0.10})
    if len(blocks) >= 3:
        block_counts["validation"] = max(1, block_counts["validation"])
        block_counts["test"] = max(1, block_counts["test"])
        block_counts["train"] = len(blocks) - block_counts["validation"] - block_counts["test"]
    result = {key: [] for key in PARTITION_WEIGHTS}
    cursor = 0
    for partition in ("train", "validation", "test"):
        chosen = blocks[cursor : cursor + block_counts[partition]]
        cursor += block_counts[partition]
        result[partition] = [record for block in chosen for record in block]
    if any(not result[key] for key in result):
        raise ValueError("Not enough independent DHVANI clip blocks to create train/validation/test partitions")
    return result


def evidence_relation(evidence: Mapping[str, Any]) -> str:
    sounds = evidence["accepted_sounds"]
    environments = evidence["environment"]
    clauses: list[str] = []
    if evidence["foreground_speech"] and evidence["background_speech"]:
        clauses.append("Prominent speech is separate from softer background voices.")
    elif evidence["foreground_speech"]:
        clauses.append("Prominent speech is the main foreground layer.")
    elif evidence["background_speech"]:
        clauses.append("Voices are present as background evidence, not a foreground transcript target.")
    else:
        clauses.append("No reliable foreground speech is established.")
    if sounds:
        clauses.append("The sound layer includes " + ", ".join(sounds[:4]) + ".")
    if len(sounds) >= 2 or (sounds and environments):
        clauses.append("The setting inference uses their co-occurrence, not any single sound alone.")
    else:
        clauses.append("The exact setting remains uncertain because the acoustic evidence is limited.")
    return " ".join(clauses)


def dhvani_answer(evidence: Mapping[str, Any], variant: int, include_scene: bool) -> str:
    common_speech = {
        "foreground": evidence["foreground_speech"],
        "background_speech": evidence["background_speech"],
        "languages": evidence["languages"],
        "code_switching": evidence["code_switching"],
        "prominent_speakers": evidence["speaker_count"],
    }
    if evidence["excerpt"]:
        common_speech["short_reliable_excerpt"] = evidence["excerpt"]
    if evidence["semantic_hint"]:
        common_speech["meaning_support"] = evidence["semantic_hint"]

    if variant == 0:
        answer = {
            "speech": common_speech,
            "background": {
                "confirmed_sounds": evidence["accepted_sounds"],
                "possible_sounds": evidence["uncertain_sounds"],
            },
            "scene": {
                "supported_context": evidence["environment"],
                "reasoning": evidence_relation(evidence),
            },
        }
    elif variant == 1:
        answer = {"speech_layer": common_speech, "note": "Meaning is prioritized over forced verbatim transcription."}
    elif variant == 2:
        answer = {
            "sound_layer": {
                "confirmed": evidence["accepted_sounds"],
                "uncertain": evidence["uncertain_sounds"],
                "background_speech": evidence["background_speech"],
            },
            "scene_constraint": "A sound label is supporting evidence, not proof of a setting by itself.",
        }
    elif variant == 3:
        answer = {
            "joint_reasoning": evidence_relation(evidence),
            "supported_context": evidence["environment"],
            "unsupported_details": "Exact people, location, and source of ambiguous sounds are not inferred without evidence.",
        }
    elif variant == 4:
        answer = {
            "reliable": {
                "foreground_speech": evidence["foreground_speech"],
                "languages": evidence["languages"],
                "confirmed_sounds": evidence["accepted_sounds"],
            },
            "uncertain": evidence["uncertain_sounds"],
            "policy": "Distant or unintelligible people remain background speech rather than invented transcript text.",
        }
    elif variant == 5:
        answer = {
            "human_scene_support": evidence["scene_description"] if include_scene else evidence_relation(evidence),
            "evidence": {
                "speech": common_speech,
                "sounds": evidence["accepted_sounds"],
                "context_tags": evidence["environment"],
            },
            "constraint": "This description teaches relations among clues; it is not a scene template to copy to unrelated audio.",
        }
    elif variant == 6:
        answer = {
            "interaction": {
                "prominent_speakers": evidence["speaker_count"],
                "foreground_speech": evidence["foreground_speech"],
                "languages": evidence["languages"],
                "short_evidence": evidence["excerpt"],
            },
            "background_is_separate": evidence["background_speech"],
            "note": "Speaker interaction is inferred from prominent turns, not from distant crowd voices.",
        }
    else:
        answer = {
            "observed_relations": evidence_relation(evidence),
            "context_candidates": evidence["environment"],
            "anti_template_check": (
                "Use these relations only when the live clip contains matching acoustic evidence; "
                "do not default to this recording's classroom, restaurant, room, or outdoor label."
            ),
        }
    return compact_json(answer)


def expand_dhvani_examples(
    partitions: Mapping[str, Sequence[dict[str, Any]]], quotas: Mapping[str, int], seed: int
) -> dict[str, list[dict[str, Any]]]:
    descriptions_seen: set[str] = set()
    scene_allowed: dict[str, bool] = {}
    for record in sorted((item for values in partitions.values() for item in values), key=lambda item: item["record_id"]):
        description = normalized_text(record["evidence"]["scene_description"]).casefold()
        allow = bool(description) and description not in descriptions_seen
        scene_allowed[record["record_id"]] = allow
        if description:
            descriptions_seen.add(description)

    output: dict[str, list[dict[str, Any]]] = {}
    task_names = [
        "integrated",
        "speech_layer",
        "sound_layer",
        "joint_relation",
        "uncertainty",
        "scene_support",
        "speaker_interaction",
        "anti_template",
    ]
    instructions = [
        INTEGRATED_INSTRUCTIONS[0],
        "Focus on the foreground speech layer. Identify languages, prominent speakers, and the meaning or a short reliable excerpt; do not transcribe background voices.",
        "Focus on non-speech and background layers. Separate confirmed from uncertain sounds and avoid guessing a location from one ambiguous sound.",
        "Explain the relationship between speech and non-speech evidence. What combined scene is supported, and what remains uncertain?",
        "Report only reliable audio evidence, then list uncertainties. Treat distant or unintelligible voices as background unless clearly prominent.",
        "Give a concise scene understanding supported by the human-audited speech, sound, and environment relations in this clip. Do not reuse it as a template for other clips.",
        "Describe the prominent speaker interaction, if any. Keep distant people separate as background evidence and use only a short reliable speech excerpt.",
        "Extract reusable relationships among the speech, sounds, and context, then state why this clip's setting must not become a default label for unrelated audio.",
    ]
    for partition, records in partitions.items():
        target = int(quotas[partition])
        ordered = list(records)
        random.Random(seed + stable_int(partition) % 10_000).shuffle(ordered)
        rows: list[dict[str, Any]] = []
        round_index = 0
        while len(rows) < target:
            for record_index, record in enumerate(ordered):
                if len(rows) >= target:
                    break
                variant = (round_index + record_index) % len(task_names)
                rows.append(
                    {
                        "sample_id": f"dhvani::{record['record_id']}::{task_names[variant]}",
                        "source": "dhvani",
                        "partition": partition,
                        "audio_path": record["audio_path"],
                        "instruction": instructions[variant],
                        "answer": dhvani_answer(
                            record["evidence"], variant, scene_allowed.get(record["record_id"], False)
                        ),
                        "group_id": f"dhvani::{record['record_id']}",
                        "metadata": {
                            "record_id": record["record_id"],
                            "annotation_source": record["annotation_source"],
                            "task": task_names[variant],
                            "stored_machine_fields_used": False,
                        },
                    }
                )
            round_index += 1
            if round_index > 20 and len(rows) < target:
                raise RuntimeError(f"Could not expand DHVANI {partition} to requested quota {target}")
        output[partition] = rows
    return output


def dataset_stream(dataset_id: str, config: str | None, split: str, token: str | None) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("Install datasets from requirements_balanced.txt") from error
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if token:
        kwargs["token"] = token
    dataset = load_dataset(dataset_id, config, **kwargs) if config else load_dataset(dataset_id, **kwargs)
    return disable_dataset_decoding(dataset)


def save_dataset_audio(row: Mapping[str, Any], path: Path, maximum_seconds: float) -> bool:
    """Save one public audio row and return True only when a new WAV was written."""
    if path.is_file() and path.stat().st_size > 100:
        return False
    if "audio" not in row:
        raise ValueError("Public dataset row has no audio column")
    write_wav(path, decode_audio_value(row["audio"], maximum_seconds))
    return True


def prepare_fleurs(
    cache_root: Path,
    quotas: Mapping[str, int],
    maximum_seconds: float,
    token: str | None,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    output = {partition: [] for partition in quotas}
    split_names = {"train": "train", "validation": "validation", "test": "test"}
    language_weights = {key: 1.0 for key in FLEURS_LANGUAGES}
    for partition, quota in quotas.items():
        per_language = apportion(int(quota), language_weights)
        for config, language in FLEURS_LANGUAGES.items():
            needed = per_language[config]
            print(f"FLEURS {partition}/{language}: preparing {needed} clips...")
            stream = dataset_stream("google/fleurs", config, split_names[partition], token)
            candidates: list[dict[str, Any]] = []
            seen_digests: set[str] = set()
            for index, row in enumerate(stream):
                transcript = normalized_text(row.get("transcription") or row.get("raw_transcription"))
                if not transcript:
                    continue
                raw_id = normalized_text(row.get("id") or row.get("path") or f"{config}_{index}")
                digest = hashlib.sha1(f"{config}|{partition}|{raw_id}|{transcript}".encode("utf-8")).hexdigest()[:16]
                source_name = short_display_name(
                    row.get("path") or row.get("audio"),
                    f"{config}_{raw_id}",
                )
                if digest in seen_digests:
                    live_progress(
                        f"FLEURS {partition}/{language}",
                        len(candidates),
                        needed,
                        source_name,
                        "duplicate",
                    )
                    continue
                audio_path = cache_root / "fleurs" / partition / config / f"{digest}.wav"
                next_number = min(len(candidates) + 1, needed)
                was_cached = audio_path.is_file() and audio_path.stat().st_size > 100
                live_progress(
                    f"FLEURS {partition}/{language}",
                    next_number,
                    needed,
                    source_name,
                    "cached" if was_cached else "writing",
                )
                try:
                    save_dataset_audio(row, audio_path, maximum_seconds)
                except Exception as error:
                    print()
                    print(f"  Skipping one unreadable FLEURS row: {error}")
                    continue
                # Mark a row as seen only after its audio was successfully
                # validated/written.  A corrupt first occurrence must not
                # prevent a later usable copy from filling the quota.
                seen_digests.add(digest)
                answer = compact_json(
                    {
                        "speech": {
                            "foreground": True,
                            "languages": [language],
                            "prominent_speakers": 1,
                            "meaning_or_content": transcript,
                        },
                        "background": {"confirmed_sounds": []},
                        "scene": {
                            "reasoning": "A clear foreground utterance is supported; no unrelated setting is inferred from speech alone."
                        },
                    }
                )
                candidates.append(
                    {
                        "sample_id": f"fleurs::{config}::{partition}::{digest}",
                        "source": "fleurs",
                        "partition": partition,
                        "audio_path": str(audio_path.resolve()),
                        "instruction": random.Random(seed + stable_int(digest)).choice(INTEGRATED_INSTRUCTIONS),
                        "answer": answer,
                        "group_id": f"fleurs::{config}::{partition}::{raw_id}",
                        "metadata": {
                            "dataset": "google/fleurs",
                            "config": config,
                            "language": language,
                            "task": "foreground_speech_understanding",
                        },
                    }
                )
                if len(candidates) >= needed:
                    break
            if len(candidates) < needed:
                print()
                raise RuntimeError(
                    f"FLEURS {config}/{partition} yielded {len(candidates)} usable rows; {needed} were required"
                )
            finish_progress(
                f"  FLEURS {partition}/{language}: {needed}/{needed} prepared successfully."
            )
            output[partition].extend(candidates[:needed])
    return output


def esc_partition(row: Mapping[str, Any]) -> str:
    try:
        fold = int(row.get("fold"))
    except (TypeError, ValueError):
        identifier = normalized_text(row.get("filename") or row.get("src_file") or row.get("audio"))
        percentile = stable_int(identifier) % 100
        return "train" if percentile < 90 else "validation" if percentile < 95 else "test"
    if fold in (1, 2, 3):
        return "train"
    if fold == 4:
        return "validation"
    return "test"


def prepare_esc50(
    cache_root: Path,
    quotas: Mapping[str, int],
    maximum_seconds: float,
    token: str | None,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    print("ESC-50: scanning the 2,000-row stream and preserving official folds...")
    stream = dataset_stream("ashraq/esc50", None, "train", token)
    pools: dict[str, list[dict[str, Any]]] = {partition: [] for partition in quotas}
    seen: set[str] = set()
    for index, row in enumerate(stream):
        partition = esc_partition(row)
        label = normalized_label(row.get("category") or row.get("label") or row.get("target"))
        if not label:
            continue
        raw_id = normalized_text(row.get("filename") or row.get("src_file") or f"esc50_{index}")
        identity = f"{partition}|{raw_id}"
        if identity in seen:
            continue
        seen.add(identity)
        digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]
        audio_path = cache_root / "esc50" / partition / f"{digest}.wav"
        source_name = short_display_name(
            row.get("filename") or row.get("src_file") or row.get("audio"), raw_id
        )
        was_cached = audio_path.is_file() and audio_path.stat().st_size > 100
        live_progress(
            f"ESC-50 {partition}",
            min(index + 1, 2_000),
            2_000,
            f"{source_name} [{label}]",
            "cached" if was_cached else "writing",
        )
        try:
            save_dataset_audio(row, audio_path, maximum_seconds)
        except Exception as error:
            print()
            print(f"  Skipping one unreadable ESC-50 row: {error}")
            continue
        pools[partition].append(
            {
                "raw_id": raw_id,
                "digest": digest,
                "label": label,
                "audio_path": str(audio_path.resolve()),
            }
        )

    finish_progress(
        f"  ESC-50: scanned {len(seen)}/2000 rows; usable pools: "
        + ", ".join(f"{key}={len(value)}" for key, value in pools.items())
    )

    output = {partition: [] for partition in quotas}
    for partition, quota in quotas.items():
        pool = pools[partition]
        if not pool:
            raise RuntimeError(f"ESC-50 produced no usable {partition} audio")
        rng = random.Random(seed + stable_int(f"esc50::{partition}"))
        rng.shuffle(pool)
        for index in range(int(quota)):
            item = pool[index % len(pool)]
            variant = index // len(pool)
            if variant % 2 == 0:
                instruction = (
                    "Listen for non-speech. Identify the reliable sound event and explain what can and cannot be inferred about the scene."
                )
                reasoning = (
                    f"The reliable acoustic event is {item['label']}. This sound alone does not prove a specific location; additional co-occurring clues would be needed."
                )
                task = "sound_identification"
            else:
                instruction = (
                    "Does this clip establish foreground speech or a complete setting? Report the sound evidence and remain cautious about unsupported context."
                )
                reasoning = (
                    f"No foreground speech target is established. The confirmed sound is {item['label']}; the broader setting remains uncertain from this isolated event."
                )
                task = "sound_scene_constraint"
            output[partition].append(
                {
                    "sample_id": f"esc50::{partition}::{item['digest']}::{variant}",
                    "source": "esc50",
                    "partition": partition,
                    "audio_path": item["audio_path"],
                    "instruction": instruction,
                    "answer": compact_json(
                        {
                            "speech": {"foreground": False},
                            "background": {"confirmed_sounds": [item["label"]]},
                            "scene": {"reasoning": reasoning, "setting": "uncertain"},
                        }
                    ),
                    "group_id": f"esc50::{partition}::{item['raw_id']}",
                    "metadata": {
                        "dataset": "ashraq/esc50",
                        "label": item["label"],
                        "task": task,
                    },
                }
            )
    return output


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))


def make_mixture(
    speech_path: str,
    background_path: str,
    output_path: Path,
    snr_db: float,
    maximum_seconds: float,
    seed: int,
) -> bool:
    if output_path.is_file() and output_path.stat().st_size > 100:
        return False
    speech = load_audio(speech_path, maximum_seconds)
    background = load_audio(background_path, maximum_seconds)
    if speech.size == 0 or background.size == 0:
        raise ValueError("Cannot mix empty audio")
    target_length = min(max(speech.size, SAMPLE_RATE), int(maximum_seconds * SAMPLE_RATE))
    speech = speech[:target_length]
    if speech.size < target_length:
        speech = np.pad(speech, (0, target_length - speech.size))
    repeats = int(math.ceil((target_length + background.size) / max(1, background.size)))
    tiled = np.tile(background, repeats)
    rng = random.Random(seed)
    start = rng.randrange(0, max(1, tiled.size - target_length + 1))
    background = tiled[start : start + target_length]
    speech_rms = rms(speech)
    background_rms = rms(background)
    if speech_rms < 1e-6:
        raise ValueError("Speech component is silent")
    target_background_rms = speech_rms / (10.0 ** (float(snr_db) / 20.0))
    background = background * (target_background_rms / max(background_rms, 1e-6))
    mixed = speech + background
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    write_wav(output_path, mixed.astype(np.float32))
    return True


def prepare_mixtures(
    cache_root: Path,
    quotas: Mapping[str, int],
    fleurs: Mapping[str, Sequence[dict[str, Any]]],
    esc50: Mapping[str, Sequence[dict[str, Any]]],
    maximum_seconds: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    output = {partition: [] for partition in quotas}
    snrs = (-5.0, 0.0, 5.0, 10.0)
    for partition, quota in quotas.items():
        speech_pool = list({row["audio_path"]: row for row in fleurs[partition]}.values())
        sound_pool = list({row["audio_path"]: row for row in esc50[partition]}.values())
        if not speech_pool or not sound_pool:
            raise RuntimeError(f"Cannot create {partition} mixtures without both speech and sound pools")
        rng = random.Random(seed + stable_int(f"mixture::{partition}"))
        rng.shuffle(speech_pool)
        rng.shuffle(sound_pool)
        for index in range(int(quota)):
            speech = speech_pool[index % len(speech_pool)]
            sound = sound_pool[(index * 17 + 3) % len(sound_pool)]
            snr_db = snrs[index % len(snrs)]
            mix_id = hashlib.sha1(
                f"{partition}|{speech['sample_id']}|{sound['sample_id']}|{snr_db}|{index}".encode("utf-8")
            ).hexdigest()[:16]
            audio_path = cache_root / "mixtures" / partition / f"{mix_id}.wav"
            was_cached = audio_path.is_file() and audio_path.stat().st_size > 100
            speech_name = Path(speech["audio_path"]).name
            sound_name = Path(sound["audio_path"]).name
            live_progress(
                f"Mixtures {partition}",
                index + 1,
                int(quota),
                f"{audio_path.name} <- {speech_name} + {sound_name}",
                "cached" if was_cached else "mixing",
            )
            make_mixture(
                speech["audio_path"],
                sound["audio_path"],
                audio_path,
                snr_db,
                maximum_seconds,
                seed + index,
            )
            speech_answer = json.loads(speech["answer"])
            sound_answer = json.loads(sound["answer"])
            output[partition].append(
                {
                    "sample_id": f"mixture::{partition}::{mix_id}",
                    "source": "mixture",
                    "partition": partition,
                    "audio_path": str(audio_path.resolve()),
                    "instruction": INTEGRATED_INSTRUCTIONS[index % len(INTEGRATED_INSTRUCTIONS)],
                    "answer": compact_json(
                        {
                            "speech": speech_answer["speech"],
                            "background": sound_answer["background"],
                            "scene": {
                                "reasoning": (
                                    "Foreground speech and the environmental sound overlap as separate layers. "
                                    "The sound supports context but does not change the words or prove a specific location."
                                ),
                                "setting": "uncertain_without_additional_clues",
                            },
                        }
                    ),
                    "group_id": f"mixture::{partition}::{mix_id}",
                    "metadata": {
                        "dataset": "synthetic_fleurs_plus_esc50",
                        "speech_component": speech["sample_id"],
                        "sound_component": sound["sample_id"],
                        "sound_label": sound["metadata"]["label"],
                        "snr_db": snr_db,
                        "task": "joint_speech_sound_reasoning",
                    },
                }
            )
        finish_progress(
            f"  Mixtures {partition}: {int(quota)}/{int(quota)} prepared successfully."
        )
    return output


def manifest_paths(output_root: Path) -> tuple[Path, Path]:
    prepared_root = output_root / "prepared_5000"
    return prepared_root, prepared_root / "balanced_dataset_manifest.jsonl"


def manifest_is_reusable(
    manifest_path: Path,
    metadata_path: Path,
    dataset_path: Path,
    audio_root: Path,
    total_examples: int,
) -> bool:
    if not manifest_path.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        metadata.get("program_version") == PROGRAM_VERSION
        and metadata.get("total_examples") == total_examples
        and Path(metadata.get("corrected_json", "")) == dataset_path
        and Path(metadata.get("dhvani_audio_root", "")) == audio_root
    )


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not Path(row["audio_path"]).is_file():
            raise FileNotFoundError(f"Manifest line {line_number} audio is missing: {row['audio_path']}")
        rows.append(row)
    return rows


def write_manifest(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def confirm_source_licenses(noninteractive: bool) -> None:
    print("\n" + "=" * 80)
    print("PUBLIC DATA AND MODEL LICENSE NOTICE")
    print("=" * 80)
    print("FLEURS: CC BY 4.0")
    print("ESC-50: Creative Commons Attribution-NonCommercial (CC BY-NC)")
    print("Qwen2.5-Omni-3B: Qwen Research License")
    print("This recipe is intended for research/prototype use. Review every license before")
    print("commercial distribution, and retain the generated source_and_license_report.json.")
    if noninteractive:
        return
    answer = input("Type YES to download/use these sources for this research prototype: ").strip()
    if answer != "YES":
        raise RuntimeError("License acknowledgement was not accepted; no public data was prepared")


def prepare_balanced_dataset(
    dataset_path: Path,
    audio_root: Path,
    output_root: Path,
    total_examples: int,
    maximum_seconds: float,
    token: str | None,
    seed: int,
    force_rebuild: bool,
    accept_licenses: bool,
) -> list[dict[str, Any]]:
    prepared_root, manifest_path = manifest_paths(output_root)
    metadata_path = prepared_root / "preparation_report.json"
    if not force_rebuild and manifest_is_reusable(
        manifest_path, metadata_path, dataset_path, audio_root, total_examples
    ):
        print(f"Reusing prepared manifest: {manifest_path}")
        rows = read_manifest(manifest_path)
        if len(rows) != total_examples:
            raise ValueError(f"Reusable manifest has {len(rows)} rows, expected {total_examples}")
        return rows

    confirm_source_licenses(accept_licenses)
    quota_matrix = build_quota_matrix(total_examples)
    source_quotas = {
        source: {partition: quota_matrix[partition][source] for partition in quota_matrix}
        for source in SOURCE_WEIGHTS
    }
    print("\nBalanced quotas:")
    for partition in quota_matrix:
        print(f"  {partition}: {quota_matrix[partition]} (total {sum(quota_matrix[partition].values())})")

    dhvani_records, annotation_sources = load_dhvani_records(dataset_path, audio_root)
    dhvani_partitions = split_dhvani_records(dhvani_records, seed)
    dhvani_rows = expand_dhvani_examples(dhvani_partitions, source_quotas["dhvani"], seed)
    cache_root = prepared_root / "public_audio_cache"
    fleurs_rows = prepare_fleurs(cache_root, source_quotas["fleurs"], maximum_seconds, token, seed)
    esc_rows = prepare_esc50(cache_root, source_quotas["esc50"], maximum_seconds, token, seed)
    mixture_rows = prepare_mixtures(
        cache_root,
        source_quotas["mixture"],
        fleurs_rows,
        esc_rows,
        maximum_seconds,
        seed,
    )

    rows: list[dict[str, Any]] = []
    for partition in ("train", "validation", "test"):
        partition_rows = (
            dhvani_rows[partition]
            + fleurs_rows[partition]
            + esc_rows[partition]
            + mixture_rows[partition]
        )
        random.Random(seed + stable_int(partition)).shuffle(partition_rows)
        rows.extend(partition_rows)

    if len(rows) != total_examples:
        raise RuntimeError(f"Preparation produced {len(rows)} examples, expected exactly {total_examples}")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        duplicates = [key for key, count in Counter(sample_ids).items() if count > 1]
        raise RuntimeError(f"Duplicate sample IDs were generated: {duplicates[:5]}")
    split_groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split_groups[row["group_id"]].add(row["partition"])
    leakage = [group for group, partitions in split_groups.items() if len(partitions) > 1]
    if leakage:
        raise RuntimeError(f"Split leakage detected for groups: {leakage[:5]}")

    write_manifest(manifest_path, rows)
    report = {
        "created_at": utc_now(),
        "program_version": PROGRAM_VERSION,
        "corrected_json": str(dataset_path),
        "dhvani_audio_root": str(audio_root),
        "corrected_record_count": len(dhvani_records),
        "annotation_sources": annotation_sources,
        "total_examples": total_examples,
        "quota_matrix": quota_matrix,
        "actual_by_partition": dict(Counter(row["partition"] for row in rows)),
        "actual_by_source": dict(Counter(row["source"] for row in rows)),
        "stored_machine_json_used_as_input": False,
        "manifest_is_annotation_source": False,
        "split_policy": (
            "DHVANI contiguous five-clip blocks; FLEURS official splits; ESC-50 official folds; "
            "synthetic components restricted to the same partition"
        ),
        "anti_bias_policy": {
            "dhvani_share": SOURCE_WEIGHTS["dhvani"],
            "raw_scene_description_used_at_most_once_per_unique_description": True,
            "isolated_sound_does_not_imply_setting": True,
            "background_speech_is_not_foreground_transcript": True,
        },
    }
    metadata_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    license_report = {
        "created_at": utc_now(),
        "notice": "Research/prototype recipe; independently review all licenses before other use.",
        "sources": [
            {
                "name": "Private human-corrected DHVANI data",
                "url": None,
                "license": "User-controlled/private; not redistributed by this program",
            },
            {
                "name": "FLEURS",
                "url": "https://huggingface.co/datasets/google/fleurs",
                "license": "CC BY 4.0",
            },
            {
                "name": "ESC-50",
                "url": "https://huggingface.co/datasets/ashraq/esc50",
                "license": "Creative Commons Attribution-NonCommercial",
            },
            {
                "name": "Qwen2.5-Omni-3B",
                "url": "https://huggingface.co/Qwen/Qwen2.5-Omni-3B",
                "license": "Qwen Research License",
            },
        ],
    }
    (prepared_root / "source_and_license_report.json").write_text(
        json.dumps(license_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared exactly {len(rows)} examples: {manifest_path}")
    return rows


class ListDataset:
    def __init__(self, rows: Sequence[dict[str, Any]]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


class AudioInstructionCollator:
    """Batch-size-one collator that masks all tokens before the target answer."""

    def __init__(self, processor: Any, maximum_seconds: float):
        self.processor = processor
        self.maximum_seconds = maximum_seconds

    @staticmethod
    def conversation(row: Mapping[str, Any], include_answer: bool) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": row["audio_path"]},
                    {"type": "text", "text": row["instruction"]},
                ],
            },
        ]
        if include_answer:
            messages.append({"role": "assistant", "content": row["answer"]})
        return messages

    def __call__(self, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if len(rows) != 1:
            raise ValueError("This 12 GB GPU recipe requires per-device batch size 1")
        row = rows[0]
        audio = load_audio(row["audio_path"], self.maximum_seconds)
        full_text = self.processor.apply_chat_template(
            self.conversation(row, include_answer=True), tokenize=False, add_generation_prompt=False
        )
        prompt_text = self.processor.apply_chat_template(
            self.conversation(row, include_answer=False), tokenize=False, add_generation_prompt=True
        )
        full = self.processor(text=full_text, audio=[audio], padding=True, return_tensors="pt")
        prompt = self.processor(text=prompt_text, audio=[audio], padding=True, return_tensors="pt")
        labels = full["input_ids"].clone()
        prompt_length = min(prompt["input_ids"].shape[1], labels.shape[1])
        labels[:, :prompt_length] = -100
        labels[full["attention_mask"] == 0] = -100
        if not bool((labels != -100).any()):
            raise RuntimeError(f"No assistant tokens remained for {row['sample_id']}")
        full["labels"] = labels
        full["use_audio_in_video"] = False
        return dict(full)


def load_trainable_model(model_id: str) -> Any:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig, Qwen2_5OmniThinkerForConditionalGeneration

    if "labels" not in inspect.signature(Qwen2_5OmniThinkerForConditionalGeneration.forward).parameters:
        raise RuntimeError(
            "This Transformers build cannot train the Qwen2.5-Omni Thinker because forward() "
            "has no labels argument. Install the versions in requirements_balanced.txt."
        )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quantization,
        device_map={"": 0},
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.visual = None
    gc.collect()
    torch.cuda.empty_cache()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
            ],
        ),
    )
    model.print_trainable_parameters()
    return model


def newest_checkpoint(checkpoint_root: Path) -> str | None:
    checkpoints = [
        path for path in checkpoint_root.glob("checkpoint-*") if path.is_dir() and path.name.split("-")[-1].isdigit()
    ]
    if not checkpoints:
        return None
    return str(max(checkpoints, key=lambda path: int(path.name.split("-")[-1])))


def train_adapter(
    rows: Sequence[dict[str, Any]],
    output_root: Path,
    model_id: str,
    epochs: float,
    learning_rate: float,
    gradient_accumulation: int,
    maximum_seconds: float,
    seed: int,
    resume: bool,
) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this QLoRA recipe. The selected Python must report "
            "torch.cuda.is_available() == True. Do not replace your CUDA torch with a CPU wheel."
        )
    try:
        from transformers import Qwen2_5OmniProcessor, Trainer, TrainingArguments
    except ImportError as error:
        raise RuntimeError("Install the versions in requirements_balanced.txt") from error

    partitions = {
        partition: [row for row in rows if row["partition"] == partition]
        for partition in ("train", "validation", "test")
    }
    if any(not values for values in partitions.values()):
        raise ValueError("Prepared dataset is missing a train, validation, or test partition")

    print("\n" + "=" * 80)
    print("DHVANI BALANCED AUDIO-LANGUAGE QLoRA TRAINING")
    print("=" * 80)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
    print(
        "Examples:", len(partitions["train"]), "train /",
        len(partitions["validation"]), "validation /",
        len(partitions["test"]), "locked test",
    )
    print("Backbone:", model_id)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    weights_root = output_root / "weights"
    checkpoint_root = output_root / "checkpoints"
    adapter_root = weights_root / "dhvani_balanced_alm_lora"
    weights_root.mkdir(parents=True, exist_ok=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(model_id, token=os.getenv("HF_TOKEN") or None)
    processor.tokenizer.padding_side = "right"
    collator = AudioInstructionCollator(processor, maximum_seconds)
    model = load_trainable_model(model_id)
    arguments = TrainingArguments(
        output_dir=str(checkpoint_root),
        num_train_epochs=float(epochs),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(gradient_accumulation),
        learning_rate=float(learning_rate),
        warmup_ratio=0.08,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        report_to=[],
        optim="paged_adamw_8bit",
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=ListDataset(partitions["train"]),
        eval_dataset=ListDataset(partitions["validation"]),
        data_collator=collator,
    )
    checkpoint = newest_checkpoint(checkpoint_root) if resume else None
    if resume and checkpoint:
        print("Resuming from:", checkpoint)
    elif resume:
        print("--resume was requested, but no checkpoint exists; starting normally.")
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    validation_metrics = trainer.evaluate(ListDataset(partitions["validation"]))
    locked_test_metrics = trainer.evaluate(
        ListDataset(partitions["test"]), metric_key_prefix="locked_test"
    )
    model.save_pretrained(adapter_root, safe_serialization=True)
    processor.save_pretrained(adapter_root)
    report = {
        "finished_at": utc_now(),
        "program_version": PROGRAM_VERSION,
        "backbone": model_id,
        "method": "4-bit QLoRA on the Qwen2.5-Omni Thinker",
        "adapter_path": str(adapter_root.resolve()),
        "example_counts": {key: len(value) for key, value in partitions.items()},
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "training_metrics": train_result.metrics,
        "validation_metrics": validation_metrics,
        "locked_test_metrics": locked_test_metrics,
        "test_was_used_for_selection": False,
        "production_consolidation_performed": False,
        "note": (
            "The exported adapter is the validation-selected adapter. The locked test was evaluated "
            "once and was not folded back into training."
        ),
    }
    (weights_root / "balanced_alm_training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("LoRA weights:", adapter_root)
    print("Report:", weights_root / "balanced_alm_training_report.json")
    print("Locked test metrics were measured but never trained on.")
    print("=" * 80)

    del trainer, model, processor
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    load_project_env()
    args = parse_args()
    dataset_path = ask_path(args.dataset, "Path to corrected DHVANI JSON: ", "file")
    audio_root = ask_path(args.audio_dir, "Path to folder containing the matching audio clips: ", "dir")
    output_root = ask_path(args.output_dir, "Output folder for prepared data and weights: ", "output")
    prepared_root, manifest_path = manifest_paths(output_root)

    print("\n" + "=" * 80)
    print("DHVANI BALANCED 5K TRAINER")
    print("Diverse speech + environmental audio + joint mixtures + human-corrected DHVANI")
    print("=" * 80)
    print("Corrected JSON:", dataset_path)
    print("Source audio:", audio_root)
    print("Output:", output_root)
    print("Target examples:", args.total_examples)
    print("The JSON's stored machine predictions will not be used as labels or inputs.")

    if args.train_only:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"--train-only requires an existing prepared manifest at {manifest_path}"
            )
        rows = read_manifest(manifest_path)
        if len(rows) != args.total_examples:
            raise ValueError(
                f"Manifest has {len(rows)} rows but --total-examples is {args.total_examples}"
            )
    else:
        rows = prepare_balanced_dataset(
            dataset_path=dataset_path,
            audio_root=audio_root,
            output_root=output_root,
            total_examples=args.total_examples,
            maximum_seconds=args.maximum_seconds,
            token=os.getenv("HF_TOKEN") or None,
            seed=args.seed,
            force_rebuild=args.force_rebuild,
            accept_licenses=args.accept_research_licenses,
        )
    if args.prepare_only:
        print("Preparation complete. Re-run with --train-only to start model training.")
        return
    train_adapter(
        rows=rows,
        output_root=output_root,
        model_id=args.model_id,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        gradient_accumulation=args.gradient_accumulation,
        maximum_seconds=args.maximum_seconds,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user. Prepared files and Trainer checkpoints remain reusable.")
        raise SystemExit(130)
    except Exception as error:
        print("\nTRAINING STOPPED:", error, file=sys.stderr)
        print("Fix the message above, then rerun with --resume if a checkpoint exists.", file=sys.stderr)
        raise
