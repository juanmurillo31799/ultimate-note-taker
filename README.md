# Lecture Transcription Pipeline

> GPU-accelerated audio transcription for lecture recordings, with fully automated AI note generation and Notion publishing.

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Code style](https://img.shields.io/badge/code%20style-ruff-orange)
![CUDA](https://img.shields.io/badge/GPU-CUDA%2012-76b900?logo=nvidia&logoColor=white)
![Claude](https://img.shields.io/badge/AI-Claude%20API-blueviolet)
![Notion](https://img.shields.io/badge/output-Notion-black?logo=notion)

---

## What It Does

This two-stage pipeline takes raw lecture recordings and produces structured study notes published directly to Notion — with zero manual steps after the initial run.

**Stage 1 — Transcription (`transcribe.py`):**
Discovers multi-part WAV recordings, transcribes them with GPU-accelerated [faster-whisper](https://github.com/SYSTRAN/faster-whisper), injects `[MM:SS]` timestamp markers every 2 minutes, and concatenates all parts into a single transcript per lecture.

**Stage 2 — Note Generation (`generate_notes.py`):**
Sends each transcript together with the lecture slide PDF and an exam study guide to the Claude API. Claude returns structured JSON — key concepts, exam-flagged topics, a lecture timeline, and potential exam questions — which is then published as a formatted Notion page via the Notion API.

---

## Pipeline Architecture

```
 inputs/audios/                inputs/slides/          inputs/study_guide/
 LectureXPartY.wav  ──┐        lecture_N.pdf  ──┐      exam_guide.txt  ──┐
                       │                         │                        │
                       ▼                         │                        │
          ┌────────────────────────┐             │                        │
          │    transcribe.py       │             │                        │
          │                        │             │                        │
          │  • File discovery      │             │                        │
          │  • RMS normalisation   │             │                        │
          │  • faster-whisper CUDA │             │                        │
          │  • Timestamp injection │             │                        │
          │  • Part concatenation  │             │                        │
          └────────────┬───────────┘             │                        │
                       │                         │                        │
                       ▼                         │                        │
          outputs/transcripts/                   │                        │
          lecture_N.txt          ────────────────┴────────────────────────┘
                       │                         │
                       └────────────┬────────────┘
                                    ▼
                       ┌────────────────────────┐
                       │   generate_notes.py    │
                       │                        │
                       │  • PDF text extraction │
                       │  • Claude API call     │
                       │  • JSON → Notion blocks│
                       │  • Notion API publish  │
                       └────────────┬───────────┘
                                    │
                                    ▼
                          ┌─────────────────────┐
                          │   Notion Database   │
                          │                     │
                          │  Lecture N — Topic  │
                          │  ─────────────────  │
                          │  Key Concepts       │
                          │  Exam Topics (TK/TU)│
                          │  Lecture Timeline   │
                          │  Exam Questions     │
                          │  ⚠️ Emphasis        │
                          └─────────────────────┘
```

---

## Features

- **GPU-accelerated transcription** — faster-whisper with CUDA float16; ~4× faster than the original OpenAI Whisper library
- **Automatic CPU fallback** — switches to int8 compute on CUDA out-of-memory; works on any hardware
- **RMS volume normalisation** — corrects quiet microphone recordings with a gain cap to prevent distortion
- **Timestamped output** — `[MM:SS]` markers every 2 minutes so any concept can be located in the recording instantly
- **Multi-part lecture support** — discovers and concatenates `LectureXPartY.wav` files automatically
- **Idempotent** — skips already-processed lectures; safe to re-run after failures
- **AI note generation** — Claude synthesises transcript + slides + exam guide into structured study notes
- **Direct Notion publishing** — creates formatted pages via the Notion API; no copy-paste required
- **Dry-run mode** — preview what would be processed without calling any API

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Transcription engine | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2) |
| GPU acceleration | CUDA 12, cuBLAS |
| Audio decoding | [PyAV](https://github.com/PyAV-Org/PyAV) (FFmpeg bindings) |
| PDF extraction | [pypdf](https://github.com/py-pdf/pypdf) |
| AI note generation | [Anthropic Claude API](https://docs.anthropic.com) (`claude-sonnet-4-6`) |
| Knowledge management | [Notion API](https://developers.notion.com) |

---

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA 12 *(optional — falls back to CPU int8 automatically)*
- Anthropic API key — [console.anthropic.com](https://console.anthropic.com)
- Notion integration token + database ID — [notion.so/my-integrations](https://www.notion.so/my-integrations)

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/your-username/lecture-transcription-pipeline.git
cd lecture-transcription-pipeline
```

**2. Create a virtual environment and install dependencies**
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. (Optional) Install CUDA 12 GPU packages**
```bash
pip install nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12
```

**4. Configure API keys**
```bash
cp .env.example .env
# Edit .env and fill in ANTHROPIC_API_KEY, NOTION_API_KEY, NOTION_DATABASE_ID
```

**5. Add your lecture files**
- Place WAV recordings in `inputs/audios/` using the naming convention `LectureXPartY.wav`
  (e.g. `Lecture1Part1.wav`, `Lecture1Part2.wav`, `Lecture2Part1.wav`)
- Place slide PDFs in `inputs/slides/` named `lecture_N.pdf` (e.g. `lecture_1.pdf`)
- Replace `inputs/study_guide/exam_guide_template.txt` with your actual exam guide,
  saved as `inputs/study_guide/exam_guide.txt`

---

## Usage

### Stage 1 — Transcription

```bash
# Transcribe all pending lectures
python scripts/transcribe.py

# Preview detected files without transcribing
python scripts/transcribe.py --dry-run

# Transcribe specific lectures only
python scripts/transcribe.py --lectures 1 3 5

# Disable volume normalisation
python scripts/transcribe.py --no-normalize
```

### Stage 2 — Note Generation

```bash
# Generate notes for all available transcripts and publish to Notion
python scripts/generate_notes.py

# Preview what would be processed without calling any API
python scripts/generate_notes.py --dry-run

# Process a specific lecture
python scripts/generate_notes.py --lectures 2
```

---

## File Naming Convention

Audio files must match the pattern `LectureXPartY.wav` (case-insensitive):

```
inputs/audios/
├── Lecture1Part1.wav    # Lecture 1, first recording segment
├── Lecture1Part2.wav    # Lecture 1, second recording segment
├── Lecture2Part1.wav    # Lecture 2, first recording segment
└── ...
```

Single-part lectures work too: `Lecture3Part1.wav` produces `outputs/transcripts/lecture_3.txt`.

---

## Sample Output

The following is an excerpt from a generated transcript (see [`docs/sample_output.txt`](docs/sample_output.txt) for the full example):

```
# Lecture 3 Transcript

--- Part 1 ---

[00:00]
Welcome back. Today we continue with optimization for neural networks.
Last week we derived the backpropagation equations — today we apply them to real training dynamics.

[02:00]
The fundamental challenge with vanilla gradient descent is that computing the exact gradient
requires a full pass over the training set. For a dataset of a million examples, that is expensive.

[04:00]
Mini-batch SGD is the practical middle ground: we sample a batch of 32 to 256 examples,
estimate the gradient, and update the weights...
```

---

## Performance

Benchmarks on a mid-range consumer GPU (RTX 3060, 12 GB VRAM):

| Lecture length | Parts | Transcription time |
|---------------|-------|-------------------|
| ~55 min | 1 | ~3 min |
| ~1h 50 min | 2 | ~7 min |
| ~2h 30 min | 2 | ~9 min |

faster-whisper is approximately 4× faster than the original `openai-whisper` library at equivalent accuracy. Note generation via the Claude API takes ~20–40 seconds per lecture depending on transcript length.

---

## Project Structure

```
lecture-transcription-pipeline/
├── .env.example                      # API key template
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── scripts/
│   ├── transcribe.py                 # Stage 1: audio → timestamped transcript
│   └── generate_notes.py             # Stage 2: transcript → Claude API → Notion
├── inputs/
│   ├── audios/                       # Place LectureXPartY.wav files here
│   ├── slides/                       # Place lecture_N.pdf files here
│   └── study_guide/
│       └── exam_guide_template.txt   # Replace with your exam guide
├── outputs/
│   └── transcripts/                  # Generated by transcribe.py
└── docs/
    ├── architecture.md               # Design decisions and pipeline diagram
    ├── ai_notes_workflow.md          # Claude + Notion integration details
    └── sample_output.txt             # Example transcript output
```

---

## Documentation

- [Architecture & Design Decisions](docs/architecture.md) — why each technical choice was made
- [AI Notes Workflow](docs/ai_notes_workflow.md) — Claude prompt design and Notion page structure

---

## License

MIT — see [LICENSE](LICENSE).
