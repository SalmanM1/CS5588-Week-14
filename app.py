"""AudioBookAI: Gradio demo app.

Tabs:
    1. "Create Audiobook"  - main flow (paste text, pick voice, listen)
    2. "Compare Modes"     - side-by-side baseline vs improved + WER
    3. "Evaluation"        - run the benchmark from the UI
    4. "About"             - project description + AI disclosure

Run::

    python app.py

Opens on http://127.0.0.1:7860 by default.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Tuple


# ---------------------------------------------------------------------------
# Load .env BEFORE any Hugging Face library import so HF_TOKEN / HF_HOME /
# HF_HUB_ENABLE_HF_TRANSFER are in os.environ when transformers and
# huggingface_hub first initialize. Tiny hand-rolled parser -- no extra
# dependency.
# ---------------------------------------------------------------------------
def _load_dotenv(path: Path) -> int:
    if not path.is_file():
        return 0
    loaded = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or not value:
            continue
        # Don't clobber real environment variables the user already set.
        if key in os.environ and os.environ[key]:
            continue
        os.environ[key] = value
        loaded += 1
    return loaded


_DOTENV_COUNT = _load_dotenv(Path(__file__).parent / ".env")

# Mirror HF_TOKEN into the older variable name that some library versions
# still look at, so either works no matter which transformers/hub release
# the student has installed.
if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGINGFACE_HUB_TOKEN"):
    os.environ["HUGGINGFACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]


import gradio as gr
import numpy as np
import pandas as pd

from src.evaluator import WhisperTranscriber, benchmark, compute_wer
from src.summarizer import Summarizer
from src.tts_engine import DEFAULT_VOICE, VOICE_PRESETS, SpeechT5Engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("audiobookai")

if _DOTENV_COUNT:
    logger.info(".env loaded: %d variable(s) applied to os.environ", _DOTENV_COUNT)
if os.environ.get("HF_TOKEN"):
    masked = os.environ["HF_TOKEN"]
    masked = masked[:4] + "..." + masked[-4:] if len(masked) > 10 else "***"
    logger.info("Hugging Face auth: using HF_TOKEN (%s)", masked)
else:
    logger.info(
        "Hugging Face auth: no HF_TOKEN set. Downloads will use the anonymous "
        "rate limit. Paste a token into .env for faster/resumable downloads."
    )

# ---------------------------------------------------------------------------
# Lazily-constructed singletons so the first request triggers model downloads
# but subsequent ones are snappy.
# ---------------------------------------------------------------------------
_ENGINE: SpeechT5Engine | None = None
_TRANSCRIBER: WhisperTranscriber | None = None
_SUMMARIZER: Summarizer | None = None


def get_engine() -> SpeechT5Engine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = SpeechT5Engine()
    return _ENGINE


def get_transcriber() -> WhisperTranscriber:
    global _TRANSCRIBER
    if _TRANSCRIBER is None:
        _TRANSCRIBER = WhisperTranscriber()
    return _TRANSCRIBER


def get_summarizer() -> Summarizer:
    global _SUMMARIZER
    if _SUMMARIZER is None:
        _SUMMARIZER = Summarizer()
    return _SUMMARIZER


VOICE_CHOICES = [
    (f"{name}  -  {cfg['description']}", name) for name, cfg in VOICE_PRESETS.items()
]


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


def _format_metrics(
    synth_seconds: float,
    audio_seconds: float,
    rtf: float,
    num_chunks: int,
    wer_score: float | None,
) -> str:
    wer_str = f"{wer_score * 100:.1f}%" if wer_score is not None else "n/a"
    return (
        f"**Synthesis time:** {synth_seconds:.2f}s  \n"
        f"**Audio duration:** {audio_seconds:.2f}s  \n"
        f"**Real-time factor:** {rtf:.2f}x (lower is faster)  \n"
        f"**Chunks synthesized:** {num_chunks}  \n"
        f"**Round-trip WER:** {wer_str}"
    )


def create_audiobook(
    text: str,
    voice: str,
    use_preprocessing: bool,
    summarize_first: bool,
    summary_ratio: float,
    run_whisper: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[
    Tuple[int, np.ndarray],  # audio
    str,  # processed text
    str,  # transcript
    str,  # metrics markdown
]:
    if not text or not text.strip():
        raise gr.Error("Please paste some text to narrate.")

    progress(0.0, desc="Starting...")

    working_text = text
    if summarize_first:
        progress(0.1, desc="Summarizing with distilbart...")
        working_text = get_summarizer().summarize(text, ratio=summary_ratio)

    progress(0.35, desc="Synthesizing speech (SpeechT5)...")
    engine = get_engine()
    result = engine.synthesize(working_text, voice=voice, preprocess=use_preprocessing)

    # What the TTS *actually* saw: the concatenated chunks after normalization
    # (or the raw text, if the user disabled preprocessing). Using this as the
    # WER reference is the fair thing to do -- otherwise we'd penalize the
    # improved path for correctly pronouncing "1865" as "eighteen sixty-five"
    # when the raw reference still says "1865".
    spoken_text = " ".join(result.chunks).strip() or working_text

    transcript = ""
    wer_score = None
    if run_whisper:
        progress(0.8, desc="Transcribing with Whisper for round-trip WER...")
        transcript = get_transcriber().transcribe(result.audio, result.sample_rate)
        wer_score = compute_wer(spoken_text, transcript)

    progress(1.0, desc="Done.")
    metrics = _format_metrics(
        result.synthesis_seconds,
        result.duration_seconds,
        result.real_time_factor,
        result.num_chunks,
        wer_score,
    )
    return (
        (result.sample_rate, result.audio),
        spoken_text,
        transcript or "_(skipped)_",
        metrics,
    )


def compare_modes(
    text: str,
    voice: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[
    Tuple[int, np.ndarray],
    Tuple[int, np.ndarray],
    str,
    str,
    str,
]:
    if not text or not text.strip():
        raise gr.Error("Please paste some text to narrate.")

    engine = get_engine()
    transcriber = get_transcriber()

    progress(0.0, desc="Baseline synthesis...")
    baseline = engine.synthesize(text, voice=voice, preprocess=False)
    progress(0.3, desc="Baseline transcription...")
    baseline_tx = transcriber.transcribe(baseline.audio, baseline.sample_rate)
    baseline_ref = " ".join(baseline.chunks).strip() or text
    baseline_wer = compute_wer(baseline_ref, baseline_tx)

    progress(0.55, desc="Improved synthesis...")
    improved = engine.synthesize(text, voice=voice, preprocess=True)
    progress(0.85, desc="Improved transcription...")
    improved_tx = transcriber.transcribe(improved.audio, improved.sample_rate)
    improved_ref = " ".join(improved.chunks).strip() or text
    improved_wer = compute_wer(improved_ref, improved_tx)

    progress(1.0, desc="Done.")

    comparison = (
        "| Metric | Baseline (raw) | Improved (normalized + chunked) |\n"
        "|---|---|---|\n"
        f"| Round-trip WER | **{baseline_wer * 100:.1f}%** | **{improved_wer * 100:.1f}%** |\n"
        f"| Synthesis time | {baseline.synthesis_seconds:.2f}s | {improved.synthesis_seconds:.2f}s |\n"
        f"| Audio duration | {baseline.duration_seconds:.2f}s | {improved.duration_seconds:.2f}s |\n"
        f"| RTF | {baseline.real_time_factor:.2f}x | {improved.real_time_factor:.2f}x |\n"
        f"| Chunks | {baseline.num_chunks} | {improved.num_chunks} |\n"
    )
    delta = (baseline_wer - improved_wer) * 100
    comparison += f"\n**WER delta:** {delta:+.1f} percentage points (positive = improved is better)\n"

    return (
        (baseline.sample_rate, baseline.audio),
        (improved.sample_rate, improved.audio),
        baseline_tx,
        improved_tx,
        comparison,
    )


def run_benchmark(
    voice: str,
    limit: int,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    test_path = Path("test_data/test_sentences.txt")
    if not test_path.exists():
        raise gr.Error(f"Test data file missing: {test_path}")

    with test_path.open("r", encoding="utf-8") as f:
        sentences = [
            line.strip()
            for line in f
            if line.strip() and not line.strip().startswith("#")
        ]
    if limit > 0:
        sentences = sentences[:limit]

    progress(0.05, desc=f"Benchmarking {len(sentences)} sentences...")
    report = benchmark(
        engine=get_engine(),
        texts=sentences,
        transcriber=get_transcriber(),
        voice=voice,
    )
    progress(1.0, desc="Done.")

    details = report.to_dataframe()
    summary = report.summary()

    try:
        baseline_wer = summary.loc[summary["mode"] == "baseline", "mean_wer"].values[0]
        improved_wer = summary.loc[summary["mode"] == "improved", "mean_wer"].values[0]
        delta_pp = (baseline_wer - improved_wer) * 100
        headline = (
            f"### Benchmark headline\n"
            f"- **Mean WER (baseline):** {baseline_wer * 100:.1f}%\n"
            f"- **Mean WER (improved):** {improved_wer * 100:.1f}%\n"
            f"- **Absolute improvement:** {delta_pp:+.1f} percentage points\n"
            f"- **Sentences evaluated:** {len(sentences)}"
        )
    except (KeyError, IndexError):
        headline = "### Benchmark complete (see tables below)."

    return details, summary, headline


def load_sample_book() -> str:
    path = Path("test_data/sample_book.txt")
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

ABOUT_MD = """
# AudioBookAI
**An AI-powered audiobook creator built for the CS 5588 Week 14 challenge (Foundation Models for Speech, Music, and Sound AI).**

## What it does
Paste any text -- a book chapter, article, lecture notes, or a short story -- and AudioBookAI narrates it with a chosen voice. A Whisper round-trip step automatically measures how intelligible the narration is.

## Pipeline
1. **(Optional) Summarization** - `sshleifer/distilbart-cnn-12-6` produces a short summary for "preview mode".
2. **Text normalization** - expand numbers ("2026" -> "twenty twenty-six"), currency, abbreviations ("Dr." -> "Doctor"), acronyms, punctuation.
3. **Sentence-aware chunking** - splits long text into <=400-char pieces so SpeechT5 doesn't silently truncate.
4. **TTS synthesis** - `microsoft/speecht5_tts` + HiFi-GAN vocoder, using CMU Arctic x-vectors for voice identity.
5. **Evaluation** - `openai/whisper-small` transcribes the output; we compute WER against the input and real-time factor.

## Why it matters
Audiobooks, screen-readers, and accessibility tools need natural, intelligible synthesis on consumer hardware. This project shows a measurable quality lift from preprocessing alone -- no fine-tuning, no GPU.

## AI Tools Disclosure (required by the rubric)
- **Cursor / Claude**: pair-programming assistant for scaffolding, text-normalization rules, and Gradio UI.
- **Hugging Face**: pretrained models (SpeechT5, HiFi-GAN, Whisper, DistilBART, CMU Arctic x-vectors).
- **ChatGPT / Claude** (optional): idea brainstorming for scope and metrics.

Everything runs on CPU. No GPU required.
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AudioBookAI") as demo:
        gr.Markdown(
            "# AudioBookAI\n"
            "**Turn any text into a narrated audiobook.** "
            "Uses SpeechT5 for synthesis and Whisper for automatic quality evaluation. "
            "All models run on CPU."
        )

        with gr.Tabs():
            # --------------- Tab 1: Create Audiobook --------------------
            with gr.Tab("Create Audiobook"):
                with gr.Row():
                    with gr.Column(scale=2):
                        text_in = gr.Textbox(
                            label="Text to narrate",
                            placeholder="Paste a book chapter, article, or passage...",
                            lines=12,
                            value=load_sample_book(),
                        )
                        with gr.Row():
                            voice_dd = gr.Dropdown(
                                choices=VOICE_CHOICES,
                                value=DEFAULT_VOICE,
                                label="Narrator voice",
                            )
                            preprocess_chk = gr.Checkbox(
                                value=True,
                                label="Improved preprocessing",
                                info="Expand numbers/abbreviations + chunk long text.",
                            )
                        with gr.Row():
                            summarize_chk = gr.Checkbox(
                                value=False,
                                label="Summarize first (Preview mode)",
                                info="Uses distilBART to shorten long inputs before narration.",
                            )
                            summary_ratio = gr.Slider(
                                minimum=0.1,
                                maximum=0.6,
                                value=0.3,
                                step=0.05,
                                label="Summary length ratio",
                            )
                        whisper_chk = gr.Checkbox(
                            value=True,
                            label="Run Whisper round-trip (quality check)",
                            info="Transcribes the audio back to text and reports WER.",
                        )
                        generate_btn = gr.Button("Generate audiobook", variant="primary")
                    with gr.Column(scale=1):
                        audio_out = gr.Audio(label="Narration", type="numpy")
                        metrics_md = gr.Markdown("_Metrics will appear here after generation._")
                with gr.Accordion("Processed text (what the TTS actually saw)", open=False):
                    processed_out = gr.Textbox(label="Processed text", lines=6, interactive=False)
                with gr.Accordion("Whisper transcription of the output", open=False):
                    transcript_out = gr.Textbox(label="Transcript", lines=4, interactive=False)

                generate_btn.click(
                    create_audiobook,
                    inputs=[
                        text_in,
                        voice_dd,
                        preprocess_chk,
                        summarize_chk,
                        summary_ratio,
                        whisper_chk,
                    ],
                    outputs=[audio_out, processed_out, transcript_out, metrics_md],
                )

            # --------------- Tab 2: Compare modes -----------------------
            with gr.Tab("Compare Modes"):
                gr.Markdown(
                    "Run the **same input** through baseline (raw) and improved "
                    "(normalized + chunked) modes. Whisper transcribes both outputs "
                    "and reports WER so you can *hear* and *measure* the difference."
                )
                compare_text = gr.Textbox(
                    label="Text",
                    value=(
                        "Dr. Smith met Mr. Jones on St. Patrick's Day in 2026. "
                        "The book cost $24.99 and was 15% off. NASA and the API "
                        "team celebrated with approximately 3 kg of cake."
                    ),
                    lines=5,
                )
                compare_voice = gr.Dropdown(
                    choices=VOICE_CHOICES,
                    value=DEFAULT_VOICE,
                    label="Voice",
                )
                compare_btn = gr.Button("Run comparison", variant="primary")
                with gr.Row():
                    baseline_audio = gr.Audio(label="Baseline (raw)", type="numpy")
                    improved_audio = gr.Audio(label="Improved (normalized + chunked)", type="numpy")
                with gr.Row():
                    baseline_tx = gr.Textbox(label="Baseline transcript (Whisper)", lines=3)
                    improved_tx = gr.Textbox(label="Improved transcript (Whisper)", lines=3)
                comparison_md = gr.Markdown()

                compare_btn.click(
                    compare_modes,
                    inputs=[compare_text, compare_voice],
                    outputs=[baseline_audio, improved_audio, baseline_tx, improved_tx, comparison_md],
                )

            # --------------- Tab 3: Full benchmark ----------------------
            with gr.Tab("Evaluation"):
                gr.Markdown(
                    "Run the full benchmark over `test_data/test_sentences.txt`. "
                    "Produces per-sentence rows and an aggregate summary. "
                    "For the 5-minute class demo, keep the limit small (3-5) unless "
                    "you pre-warmed the models."
                )
                eval_voice = gr.Dropdown(
                    choices=VOICE_CHOICES, value=DEFAULT_VOICE, label="Voice"
                )
                eval_limit = gr.Slider(
                    minimum=1, maximum=20, value=5, step=1, label="Sentence limit"
                )
                eval_btn = gr.Button("Run benchmark", variant="primary")
                eval_headline = gr.Markdown()
                eval_summary = gr.Dataframe(label="Summary", interactive=False)
                eval_details = gr.Dataframe(label="Per-sentence detail", interactive=False, wrap=True)

                eval_btn.click(
                    run_benchmark,
                    inputs=[eval_voice, eval_limit],
                    outputs=[eval_details, eval_summary, eval_headline],
                )

            # --------------- Tab 4: About -------------------------------
            with gr.Tab("About"):
                gr.Markdown(ABOUT_MD)

    return demo


def main() -> None:
    demo = build_ui()
    demo.queue()  # so progress bars actually update
    demo.launch(
        server_name="127.0.0.1",
        inbrowser=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
