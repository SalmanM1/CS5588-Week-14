# AudioBookAI

**An AI-powered audiobook creator** for the CS 5588 Week 14 Hands-On Challenge
(*Foundation Models for Speech, Music, and Sound AI*, Spring 2026).

Paste any text — a book chapter, article, lecture notes, a short story — and
AudioBookAI narrates it with your chosen voice. A Whisper round-trip step
automatically measures how intelligible the narration is, so you can *hear*
and *prove* the quality lift of the preprocessing pipeline.

Everything runs on **CPU**. No GPU required. First run downloads ~2 GB of
model weights; subsequent runs are fast.

---

## Quickstart

```bash
# 1. Create and activate a virtual env (recommended)
python -m venv .venv
.\.venv\Scripts\activate        # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Gradio demo
python app.py
```

The app opens at <http://127.0.0.1:7860>. The first generation will take a
minute or two as it downloads SpeechT5, HiFi-GAN, Whisper-small, and
DistilBART from Hugging Face. After that, each sentence takes ~3–5 s.

### Run the benchmark from the command line

```bash
python evaluate.py                      # 10 sentences, default voice
python evaluate.py --voice deep_voice   # different narrator
python evaluate.py --limit 3            # quick smoke test
```

Outputs land in `outputs/`:
- `evaluation_results.csv` – per-sentence rows (WER, RTF, transcript)
- `evaluation_summary.csv` – aggregate by mode
- `samples/*.wav` – a few baseline/improved audio pairs

---

## What it does (pipeline)

```
 user text
    │
    ├── (optional) summarize  ──►  sshleifer/distilbart-cnn-12-6
    │
    ├── normalize text        ──►  num2words, abbreviation dict, punctuation
    │
    ├── sentence-aware chunk  ──►  <= 400 chars/chunk
    │
    ├── synthesize            ──►  microsoft/speecht5_tts + speecht5_hifigan
    │                              + CMU Arctic x-vector (voice identity)
    │
    ├── audio concat (with ~0.25 s pauses)
    │
    └── Whisper round-trip    ──►  openai/whisper-small
                                   → WER vs. input (automated quality score)
```

### Models used
| Role | Model | Size | Why |
|---|---|---|---|
| TTS | [`microsoft/speecht5_tts`](https://huggingface.co/microsoft/speecht5_tts) | ~600 MB | Explicitly listed in the assignment. CPU-friendly. |
| Vocoder | [`microsoft/speecht5_hifigan`](https://huggingface.co/microsoft/speecht5_hifigan) | ~50 MB | Pairs with SpeechT5. |
| Speaker embeddings | [`Matthijs/cmu-arctic-xvectors`](https://huggingface.co/datasets/Matthijs/cmu-arctic-xvectors) | tiny | Six curated voices. |
| Summarizer | [`sshleifer/distilbart-cnn-12-6`](https://huggingface.co/sshleifer/distilbart-cnn-12-6) | ~300 MB | Preview mode. |
| Evaluator | [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) | ~480 MB | Round-trip intelligibility scoring. |

---

## Baseline vs improved (the evaluation story)

The *baseline* path sends raw text straight into SpeechT5. This is roughly
what a one-line "hello world" integration looks like — and it has three
visible failure modes:

| Failure mode | Baseline behavior | Our fix |
|---|---|---|
| Long input | SpeechT5 silently truncates past its token budget | Sentence-aware chunking + audio stitching |
| Numbers, currency, acronyms | "$24.99" → "dollar twenty four ninety nine", "2026" → "two thousand twenty six" or worse | Text normalization via `num2words`, abbreviation dict, acronym spelling |
| Missing pauses | No prosody cues between sentences | Punctuation normalization + 0.25 s silence between chunks |

We measure all three with **round-trip Word Error Rate**: generate audio with
SpeechT5, transcribe it with Whisper, compare the transcript to the original
input. Lower WER = more intelligible narration.

### Example result (fill in after running `python evaluate.py`)

| Mode | Mean WER | Median WER | Mean RTF | n |
|---|---|---|---|---|
| baseline | … | … | … | 10 |
| improved | … | … | … | 10 |

*(`outputs/evaluation_summary.csv` after running the benchmark.)*

---

## Voices

| voice id | description |
|---|---|
| `narrator_female` | Clear, neutral female narrator (SLT). |
| `narrator_male` | Warm male narrator (BDL). |
| `storyteller_warm` | Warm, measured storytelling voice (CLB). |
| `deep_voice` | Deeper male voice, good for drama (RMS). |
| `accented_male` | Lightly accented male voice (KSP). |
| `bright_female` | Brighter, younger-sounding female voice. |

All voices use the same SpeechT5 model with different speaker x-vectors from
CMU Arctic.

---

## Project structure

```
.
├── app.py                       # Gradio UI entrypoint
├── evaluate.py                  # CLI benchmark (baseline vs improved)
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── text_processing.py       # normalization + chunking
│   ├── tts_engine.py            # SpeechT5 + voice presets
│   ├── summarizer.py            # optional distilBART preview mode
│   └── evaluator.py             # Whisper round-trip, WER, RTF
├── test_data/
│   ├── test_sentences.txt       # 10 stress-test sentences
│   └── sample_book.txt          # Alice in Wonderland opening (public domain)
└── outputs/                     # generated at runtime (audio + CSVs)
```

No training was performed. No user data leaves the machine as everything is local inference.