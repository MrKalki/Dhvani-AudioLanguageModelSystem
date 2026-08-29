"""Run the trained DHVANI Qwen2.5-Omni LoRA on a file or microphone clip.

The program intentionally performs one end-to-end audio-language inference:
the Qwen2.5-Omni Thinker listens to the waveform and the trained DHVANI LoRA
steers its joint speech, sound, and scene reasoning.  No training JSON or
stored scene description is loaded during inference.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


SAMPLE_RATE = 16_000
DEFAULT_SECONDS = 20.0
DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-3B"
SUPPORTED_AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"}

SYSTEM_PROMPT = """You are DHVANI, an audio-language understanding model.
Listen in layers before answering: (1) prominent foreground speech and its
meaning, (2) other speakers or background speech, (3) non-speech sounds, and
(4) relationships among those clues. Infer a setting only when multiple clues
support it. Do not turn distant voices into a foreground transcript. Do not
copy a training scene or invent exact words. Preserve Telugu in Telugu script,
Hindi in Devanagari, and English in Latin script. Prefer a short reliable
excerpt over a forced word-for-word transcript. Be concise, avoid repeated
phrases, and state uncertainty when evidence is ambiguous."""

USER_INSTRUCTION = """Listen to the complete clip and return one compact JSON
object with the keys speech, background, and scene. Separate prominent
foreground speech from background voices. Describe speech meaning or give only
a short reliable excerpt; do not force a word-for-word transcript. Report
confirmed and possible non-speech sounds separately. Infer a setting only from
multiple mutually supporting clues, explain that relationship briefly, and
state uncertainty. Do not reuse or imitate a remembered training scene."""


def configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def load_project_env() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name:
            os.environ.setdefault(name, value)


def clean_path(value: str) -> Path:
    return Path(value.strip().strip('"').strip("'")).expanduser().resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the trained DHVANI audio-language adapter."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--audio", help="Path to an audio file")
    source.add_argument("--mic", action="store_true", help="Record from the microphone")
    parser.add_argument("--adapter", help="Folder containing adapter_config.json")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--results-dir", help="Folder in which inference JSON files are saved")
    args = parser.parse_args()
    if not 1.0 <= args.seconds <= 20.0:
        parser.error("--seconds must be between 1 and 20")
    if not 32 <= args.max_new_tokens <= 768:
        parser.error("--max-new-tokens must be between 32 and 768")
    return args


def resolve_adapter(argument: str | None) -> Path:
    candidates: list[Path] = []
    if argument:
        candidates.append(clean_path(argument))
    if os.getenv("DHVANI_ADAPTER_PATH"):
        candidates.append(clean_path(os.environ["DHVANI_ADAPTER_PATH"]))
    project_root = Path(__file__).resolve().parent
    candidates.extend(
        [
            project_root / "weights" / "dhvani_balanced_alm_lora",
            project_root / "dhvani_balanced_alm_lora",
            project_root / "fusion_model" / "dhvani_balanced_alm_lora",
        ]
    )
    for candidate in candidates:
        if (candidate / "adapter_config.json").is_file() and (
            candidate / "adapter_model.safetensors"
        ).is_file():
            return candidate.resolve()

    entered = input("Path to dhvani_balanced_alm_lora folder: ")
    candidate = clean_path(entered)
    required = [candidate / "adapter_config.json", candidate / "adapter_model.safetensors"]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Adapter folder is missing {', '.join(missing)}: {candidate}"
        )
    return candidate


def load_audio(path: Path, maximum_seconds: float) -> tuple[np.ndarray, float]:
    try:
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as error:
        raise RuntimeError("Install soundfile and scipy in the selected Python environment") from error

    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    if path.suffix.casefold() not in SUPPORTED_AUDIO:
        raise ValueError(f"Unsupported audio extension: {path.suffix}")

    audio, sample_rate = sf.read(str(path), always_2d=False, dtype="float32")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError(f"No usable mono audio in {path}")
    if int(sample_rate) != SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), SAMPLE_RATE)
        audio = resample_poly(
            audio, SAMPLE_RATE // divisor, int(sample_rate) // divisor
        ).astype(np.float32)
    audio = audio[: int(maximum_seconds * SAMPLE_RATE)]
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    duration = audio.size / SAMPLE_RATE
    return audio, duration


def record_microphone(seconds: float, destination: Path) -> Path:
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError as error:
        raise RuntimeError(
            "Microphone mode requires sounddevice. Install it with: python -m pip install sounddevice"
        ) from error

    destination.parent.mkdir(parents=True, exist_ok=True)
    device = sd.query_devices(kind="input")
    print(f"Microphone: {device['name']}")
    input("Press Enter, then start speaking...")
    recording = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    for remaining in range(int(math.ceil(seconds)), 0, -1):
        print(f"Recording... {remaining:02d}s remaining", end="\r", flush=True)
        time.sleep(min(1.0, seconds))
    sd.wait()
    print(" " * 45, end="\r")
    sf.write(str(destination), recording[:, 0], SAMPLE_RATE, subtype="PCM_16")
    print("Recorded:", destination)
    return destination


def resolve_audio(args: argparse.Namespace) -> Path:
    project_root = Path(__file__).resolve().parent
    if args.mic:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return record_microphone(args.seconds, project_root / "recordings" / f"mic_{stamp}.wav")
    if args.audio:
        return clean_path(args.audio)
    entered = input(f"Audio path, or type MIC to record {args.seconds:g} seconds: ").strip()
    if entered.casefold() == "mic":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return record_microphone(args.seconds, project_root / "recordings" / f"mic_{stamp}.wav")
    return clean_path(entered)


def model_id_from_adapter(adapter_path: Path) -> str:
    config = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    return str(config.get("base_model_name_or_path") or DEFAULT_MODEL)


def load_model(adapter_path: Path) -> tuple[Any, Any, Any]:
    try:
        import torch
        from peft import PeftModel
        from transformers import (
            BitsAndBytesConfig,
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )
    except ImportError as error:
        raise RuntimeError("Install the same requirements used by the balanced trainer") from error

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run this with the CUDA Python environment used for training."
        )

    model_id = model_id_from_adapter(adapter_path)
    token = os.getenv("HF_TOKEN") or None
    print("GPU:", torch.cuda.get_device_name(0))
    print("Backbone:", model_id)
    print("Adapter:", adapter_path)
    print("Loading the 4-bit backbone and trained LoRA...")

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    processor = Qwen2_5OmniProcessor.from_pretrained(model_id, token=token)
    base_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_id,
        token=token,
        quantization_config=quantization,
        device_map={"": 0},
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    # This prototype is audio-only, so the unused vision tower can be released.
    base_model.visual = None
    base_model.config.use_cache = True
    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=False,
        autocast_adapter_dtype=False,
    )
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return torch, processor, model


def move_inputs(inputs: Any, torch: Any, device: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in dict(inputs).items():
        if torch.is_tensor(value):
            if value.is_floating_point():
                moved[key] = value.to(device=device, dtype=torch.float16)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    moved["use_audio_in_video"] = False
    return moved


def generate_understanding(
    audio: np.ndarray,
    audio_path: Path,
    processor: Any,
    model: Any,
    torch: Any,
    max_new_tokens: int,
) -> str:
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": str(audio_path)},
                {"type": "text", "text": USER_INSTRUCTION},
            ],
        },
    ]
    text = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=text, audio=[audio], padding=True, return_tensors="pt")
    prompt_length = int(inputs["input_ids"].shape[1])
    device = next(model.parameters()).device
    model_inputs = move_inputs(inputs, torch, device)

    print("Analysing speech, sounds, and their relationships...")
    with torch.inference_mode():
        generated = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.03,
        )
    sequences = generated.sequences if hasattr(generated, "sequences") else generated
    new_tokens = sequences[:, prompt_length:]
    response = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    if not response:
        raise RuntimeError("The model generated an empty response")
    return response


def parse_json_response(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def display_value(value: Any) -> str:
    if value is None or value == "" or value == []:
        return "not established"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "none"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def first_value(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, "", []):
            return mapping[key]
    return None


def print_understanding(parsed: dict[str, Any] | None, raw: str) -> None:
    print("\n" + "=" * 80)
    print("DHVANI AUDIO UNDERSTANDING")
    print("=" * 80)
    if parsed is None:
        print(raw)
        print("=" * 80)
        return

    speech = parsed.get("speech") or parsed.get("speech_layer") or {}
    background = parsed.get("background") or parsed.get("sound_layer") or {}
    scene = parsed.get("scene") or {}
    if isinstance(speech, dict):
        print("Foreground speech:", display_value(first_value(speech, "foreground", "foreground_speech")))
        print("Background speech:", display_value(first_value(speech, "background_speech")))
        print("Languages:", display_value(first_value(speech, "languages")))
        print("Code switching:", display_value(first_value(speech, "code_switching")))
        print("Prominent speakers:", display_value(first_value(speech, "prominent_speakers", "speaker_count")))
        meaning = first_value(
            speech,
            "meaning_or_content",
            "meaning_support",
            "short_reliable_excerpt",
            "short_evidence",
        )
        if meaning is not None:
            print("Speech meaning/evidence:", display_value(meaning))
    if isinstance(background, dict):
        print("Confirmed sounds:", display_value(first_value(background, "confirmed_sounds", "confirmed")))
        print("Possible sounds:", display_value(first_value(background, "possible_sounds", "uncertain")))
    if isinstance(scene, dict):
        context = first_value(scene, "supported_context", "setting")
        if context is not None:
            print("Supported context:", display_value(context))
        reasoning = first_value(scene, "reasoning")
        if reasoning is not None:
            print("Joint reasoning:", display_value(reasoning))
        uncertainty = first_value(scene, "uncertainty")
        if uncertainty is not None:
            print("Uncertainty:", display_value(uncertainty))

    print("\nModel JSON:")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
    print("=" * 80)


def save_result(
    results_dir: Path,
    audio_path: Path,
    adapter_path: Path,
    duration: float,
    raw: str,
    parsed: dict[str, Any] | None,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = results_dir / f"dhvani_result_{stamp}.json"
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "audio_path": str(audio_path),
        "analysed_duration_seconds": round(duration, 3),
        "adapter_path": str(adapter_path),
        "raw_model_response": raw,
        "understanding": parsed,
    }
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def main() -> None:
    configure_console()
    load_project_env()
    args = parse_args()
    adapter_path = resolve_adapter(args.adapter)
    audio_path = resolve_audio(args)
    audio, duration = load_audio(audio_path, args.seconds)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))
    print(f"Audio: {audio_path}")
    print(f"Analysed duration: {duration:.2f}s | RMS level: {rms:.6f}")
    if rms < 1e-4:
        print("Warning: the clip is extremely quiet; understanding may be unreliable.")

    torch, processor, model = load_model(adapter_path)
    raw = generate_understanding(
        audio=audio,
        audio_path=audio_path,
        processor=processor,
        model=model,
        torch=torch,
        max_new_tokens=args.max_new_tokens,
    )
    parsed = parse_json_response(raw)
    print_understanding(parsed, raw)
    results_dir = clean_path(args.results_dir) if args.results_dir else Path(__file__).resolve().parent / "results"
    saved = save_result(results_dir, audio_path, adapter_path, duration, raw, parsed)
    print("Saved result:", saved)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
        raise SystemExit(130)
    except Exception as error:
        print(f"\nPROTOTYPE STOPPED: {error}", file=sys.stderr)
        raise
