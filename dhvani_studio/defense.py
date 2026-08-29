from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

TRAINING_PROOF = {
    "backbone": "Qwen/Qwen2.5-Omni-3B",
    "method": "4-bit QLoRA on the Qwen2.5-Omni Thinker",
    "dataset_examples": 5000,
    "split": {
        "train": 4500,
        "validation": 250,
        "locked_test": 250,
    },
    "source_composition": {
        "dhvani_domain_supervision": 1000,
        "fleurs_multilingual_speech": 1500,
        "esc50_environmental_sound": 1500,
        "fleurs_esc50_joint_mixtures": 1000,
    },
    "human_corrected_real_recordings": 195,
    "training": {
        "epochs": 1,
        "gpu": "RTX 3060",
        "train_loss": 2.9524288664490883,
        "validation_loss": 0.1416727602481842,
        "locked_test_loss": 0.15891815721988678,
        "locked_test_used_for_selection": False,
    },
    "lora": {
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "target_projections": ["q", "k", "v", "o", "gate", "up", "down"],
        "quantization": "4-bit NF4 with double quantization",
    },
    "scope": {
        "languages": ["Telugu", "Hindi", "English"],
        "maximum_audio_seconds": 20,
        "sample_rate_hz": 16000,
    },
    "claim_boundary": (
        "Validation and locked-test values are structured-generation losses. "
        "They are not WER, sound-event F1, diarization error rate, or overall accuracy."
    ),
}


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def adapter_artifact_proof(adapter_path: str | Path, compute_hash: bool = False) -> dict[str, Any]:
    path = Path(adapter_path).expanduser().resolve()
    config_path = path / "adapter_config.json"
    weights_path = path / "adapter_model.safetensors"
    proof: dict[str, Any] = {
        "adapter_path": str(path),
        "adapter_config_present": config_path.is_file(),
        "adapter_weights_present": weights_path.is_file(),
        "ready": config_path.is_file() and weights_path.is_file(),
    }

    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as error:
            proof["adapter_config_error"] = str(error)
        else:
            proof["base_model_name_or_path"] = config.get("base_model_name_or_path")
            proof["peft_type"] = config.get("peft_type")
            proof["r"] = config.get("r")
            proof["lora_alpha"] = config.get("lora_alpha")
            proof["lora_dropout"] = config.get("lora_dropout")
            proof["target_modules"] = config.get("target_modules")

    if weights_path.is_file():
        proof["adapter_weights_bytes"] = weights_path.stat().st_size
        if compute_hash:
            proof["adapter_weights_sha256"] = sha256_file(weights_path)

    return proof


def judge_ready_architecture() -> list[dict[str, str]]:
    return [
        {
            "component": "DHVANI QLoRA",
            "ownership": "OUR TRAINED COMPONENT",
            "role": "Joint speech/sound/relationship evidence learned from the constructed 5,000-example dataset.",
        },
        {
            "component": "pyannote Community-1",
            "ownership": "RUNTIME EVIDENCE EXPERT",
            "role": "Timestamped speaker diarization and editable speaker lanes.",
        },
        {
            "component": "Whisper",
            "ownership": "RUNTIME EVIDENCE EXPERT",
            "role": "Multilingual ASR hypothesis and per-speaker transcription cross-check.",
        },
        {
            "component": "IndicConformer",
            "ownership": "RUNTIME EVIDENCE EXPERT",
            "role": "Native-script Telugu/Hindi speech cross-check.",
        },
        {
            "component": "AudioSet AST",
            "ownership": "RUNTIME EVIDENCE EXPERT",
            "role": "Ranked background sound candidates on the residual-background layer.",
        },
        {
            "component": "Base Qwen reasoner",
            "ownership": "FUSION/REASONING",
            "role": "Reconciles normalized evidence with the adapter disabled to reduce training-template repetition.",
        },
        {
            "component": "Human review",
            "ownership": "QUALITY CONTROL",
            "role": "Corrects speaker lanes, event labels, and final interpretation; preserves an auditable record.",
        },
    ]


def defense_lines() -> list[str]:
    return [
        "Expected artifact 1: a joint speech/non-speech training dataset — delivered as a 5,000-example balanced supervision set.",
        "Expected artifact 2: an AI model trained on that generated dataset — delivered as the DHVANI Qwen2.5-Omni-3B QLoRA adapter.",
        "195 refers to real-world human-corrected recordings; 5,000 refers to training examples, not 5,000 manually recorded clips.",
        "The trained adapter remains a first-class inference stage. Specialist models are reliability checks, not a replacement for the trained contribution.",
        "Background voices are acoustic evidence and are not automatically promoted into foreground transcript.",
        "Sound labels remain candidates until human review or independent evidence supports them.",
        "The final scene explanation must state uncertainty when the evidence does not justify a specific setting.",
    ]
