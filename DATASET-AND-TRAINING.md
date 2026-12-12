# Dhvani dataset and training

## What we built

We collected 200 real recordings and retained 195 after excluding five unresolved clips. The review checked speech content and speaker roles, language and code-switching, and background events. The training pipeline uses human-reviewed annotations as supervision. It reads the reviewed annotation object even when the JSON also contains earlier machine predictions.

| Source | Examples | What it contributes |
| --- | ---: | --- |
| Dhvani team recordings | 1,000 | Supervision derived from 195 reviewed clips, including how speech and sounds relate |
| Google FLEURS | 1,500 | Multilingual speech examples |
| ESC-50 | 1,500 | Environmental sound examples |
| FLEURS and ESC-50 mixtures | 1,000 | Controlled examples with speech and background sound together |
| Total | 5,000 | 4,500 training, 250 validation, 250 locked test |

The trainer prepared the sources and mixtures by split. We kept the validation-selected adapter and evaluated the locked test once without folding it back into training. The [training report](balanced_alm_training_report.json) records structured-generation losses of 2.9524 (train), 0.1417 (validation) and 0.1589 (test). These metrics measure the training objective. They provide no estimate of word error rate, speaker diarization accuracy, or sound event detection accuracy.

## Run the trainer with your own recordings

The original reviewed WAVs and corrected annotations are unavailable in this repository. The published adapter can be used for inference via the [app setup](README.md#run-locally). To train on a new collection, use a CUDA-enabled PyTorch and torchaudio environment and install the training requirements:

~~~powershell
python -m pip install -r requirements_balanced.txt
python train_balanced_alm_5000.py --dataset data/reviewed.json --audio-dir data/clips --output-dir output
~~~

The trainer prompts for acknowledgement of its source licenses. Use `--prepare-only` to build the training manifests without running the model.

The corrected JSON can contain a list directly or wrap it in `recordings`. This synthetic example shows the input shape. Use matching audio files and a unique clip ID for each record.

~~~json
{
  "recordings": [{
    "clip_id": "example_001",
    "file_name": "example_001.wav",
    "human_annotation": {
      "foreground_speech_present": true,
      "transcript": "Could you close the door?",
      "languages_present": ["English"],
      "speaker_turns": [{
        "speaker": "speaker_1",
        "text": "Could you close the door?",
        "start_seconds": 0.4,
        "end_seconds": 1.8
      }],
      "sound_events": [{
        "label": "door",
        "category": "domestic",
        "decision": "accept"
      }],
      "scene_description": "One person speaks, followed by a door sound."
    }
  }]
}
~~~

The loader resolves `relative_path` or a unique audio filename. If the record carries multiple annotation objects, it prefers `training_annotation`, then `human_annotation_repaired`, then `human_annotation`. Source preparation, source quotas, and training arguments are implemented in [the trainer](train_balanced_alm_5000.py).

## Model and data sources

**Built with Qwen.** The 4-bit QLoRA adapter was trained for one epoch on the Qwen2.5-Omni-3B Thinker backbone. The published files include the adapter and its configuration. The base model downloads separately.

- [Qwen2.5-Omni-3B model and research license](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE)
- [FLEURS speech dataset](https://huggingface.co/datasets/google/fleurs)
- [ESC-50 sound dataset](https://github.com/karolpiczak/ESC-50)

Read each upstream source's terms before using its data or weights for another purpose.
