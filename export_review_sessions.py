from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate DHVANI human-review sessions into one JSON/JSONL evaluation ledger."
    )
    parser.add_argument("--sessions", default="review_sessions")
    parser.add_argument("--out", default="review_sessions_export.json")
    parser.add_argument(
        "--purpose",
        default=None,
        help="Optional exact Review purpose filter, e.g. 'Unseen evaluation candidate'.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    sessions_root = Path(args.sessions).resolve()
    out = Path(args.out).resolve()
    rows = []

    for review_path in sorted(sessions_root.glob("*/review.json")):
        try:
            data = json.loads(review_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print("Skipping unreadable:", review_path, exc)
            continue
        review = data.get("human_review") or {}
        if args.purpose and review.get("use_for") != args.purpose:
            continue
        rows.append(
            {
                "session_id": data.get("session_id"),
                "created_at": data.get("created_at"),
                "source_audio_name": data.get("source_audio_name"),
                "reviewer": review.get("reviewer"),
                "use_for": review.get("use_for"),
                "review_json": str(review_path),
                "audio": data.get("audio"),
                "human_review": review,
                "machine_summary": {
                    "adapter_used": bool((data.get("machine_analysis") or {}).get("adapter_artifact")),
                    "warnings": (data.get("machine_analysis") or {}).get("stage_warnings") or [],
                },
            }
        )

    payload = {
        "schema_version": "dhvani_review_export_1.0",
        "session_count": len(rows),
        "purpose_filter": args.purpose,
        "sessions": rows,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    jsonl = out.with_suffix(".jsonl")
    with jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    print("Sessions exported:", len(rows))
    print("JSON:", out)
    print("JSONL:", jsonl)


if __name__ == "__main__":
    main()
