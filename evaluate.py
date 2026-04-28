"""CLI entrypoint: benchmark baseline vs improved TTS on test sentences.

Usage (from project root)::

    python evaluate.py
    python evaluate.py --voice deep_voice --limit 5
    python evaluate.py --input test_data/test_sentences.txt --out outputs/results.csv

Produces:
    outputs/evaluation_results.csv    (per-sentence rows)
    outputs/evaluation_summary.csv    (mode-level aggregates)
    outputs/samples/*.wav             (first 2 pairs baseline/improved for spot-check)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

import soundfile as sf

from src.evaluator import WhisperTranscriber, benchmark
from src.tts_engine import SpeechT5Engine, VOICE_PRESETS


def _load_sentences(path: Path) -> List[str]:
    lines: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            lines.append(line)
    return lines


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AudioBookAI evaluation harness")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("test_data/test_sentences.txt"),
        help="Path to newline-delimited test sentences.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSVs and sample audio.",
    )
    parser.add_argument(
        "--voice",
        default="narrator_female",
        choices=sorted(VOICE_PRESETS.keys()),
        help="Narrator voice.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of sentences (useful for smoke tests).",
    )
    parser.add_argument(
        "--save-samples",
        type=int,
        default=2,
        help="How many sentences to save baseline+improved audio for.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    if not args.input.exists():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2

    sentences = _load_sentences(args.input)
    if args.limit is not None:
        sentences = sentences[: args.limit]
    if not sentences:
        print("ERROR: no sentences loaded.", file=sys.stderr)
        return 2

    print(f"Loaded {len(sentences)} test sentences from {args.input}")
    print(f"Voice: {args.voice}")
    print("Loading models (this can take ~1 minute on first run)...\n")

    engine = SpeechT5Engine()
    transcriber = WhisperTranscriber()

    report = benchmark(
        engine=engine,
        texts=sentences,
        transcriber=transcriber,
        voice=args.voice,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = args.out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    details = report.to_dataframe()
    summary = report.summary()

    details_path = args.out_dir / "evaluation_results.csv"
    summary_path = args.out_dir / "evaluation_summary.csv"
    details.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n================= Per-sentence results =================")
    with_short = details[["mode", "wer", "rtf", "audio_seconds", "num_chunks", "text"]].copy()
    with_short["text"] = with_short["text"].str.slice(0, 60) + "..."
    print(with_short.to_string(index=False))

    print("\n================= Mode-level summary =================")
    print(summary.to_string(index=False))

    # Regenerate a couple of sentences and save .wav files for the GitHub repo.
    print(f"\nSaving {args.save_samples} baseline/improved audio pairs to {samples_dir}/")
    for i, text in enumerate(sentences[: args.save_samples], 1):
        for mode in ("baseline", "improved"):
            result = engine.synthesize(text, voice=args.voice, preprocess=(mode == "improved"))
            out_path = samples_dir / f"sent{i:02d}_{mode}_{args.voice}.wav"
            sf.write(out_path, result.audio, result.sample_rate)
            print(f"  {out_path}  ({result.duration_seconds:.2f}s)")

    print("\nDone.")
    print(f"  details -> {details_path}")
    print(f"  summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
