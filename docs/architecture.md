# Architecture & Design Decisions

This document explains how the pipeline is structured and, more importantly, *why* each design choice was made.

---

## Full Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│  inputs/                                                            │
│  ├── audios/   LectureXPartY.wav  (multi-part per lecture)          │
│  ├── slides/   lecture_N.pdf      (one PDF per lecture)             │
│  └── study_guide/exam_guide.txt   (topic classifications: TK / TU) │
└─────────────┬────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────┐
│   scripts/transcribe.py     │  Stage 1 — audio → text
│                             │
│   • Discover LectureXPartY  │
│   • RMS volume normalisation│
│   • faster-whisper (CUDA)   │
│   • [MM:SS] timestamp inject│
│   • Concatenate parts       │
└─────────────┬───────────────┘
              │
              ▼
┌──────────────────────────────┐
│  outputs/transcripts/        │
│  lecture_N.txt               │  timestamped plain text
└─────────────┬────────────────┘
              │
              │  +  inputs/slides/lecture_N.pdf   (extracted via pypdf)
              │  +  inputs/study_guide/exam_guide.txt
              │
              ▼
┌─────────────────────────────┐
│  scripts/generate_notes.py  │  Stage 2 — text → structured notes
│                             │
│  • Build prompt (3 sources) │
│  • Claude API (sonnet-4-6)  │
│  • Parse JSON response      │
│  • Build Notion blocks      │
│  • Notion API (create page) │
└─────────────┬───────────────┘
              │
              ▼
┌──────────────────────────────────────────┐
│  Notion Database                         │
│  ┌────────────────────────────────────┐  │
│  │ Lecture N — <Topic>                │  │
│  │ ─────────────────────────────────  │  │
│  │ ## Key Concepts                    │  │
│  │ ## Exam-Flagged Topics             │  │
│  │ ## Lecture Timeline                │  │
│  │ ## Potential Exam Questions        │  │
│  │ ⚠️ Topics Emphasised in Lecture    │  │
│  └────────────────────────────────────┘  │
└──────────────────────────────────────────┘
```

---

## Stage 1 Design Decisions

### Why faster-whisper instead of OpenAI's original Whisper?

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) re-implements Whisper using [CTranslate2](https://github.com/OpenNMT/CTranslate2), a C++ inference engine optimised for transformer models. In practice this gives:

- ~4× faster transcription speed compared to the original `openai-whisper` library
- ~50 % lower VRAM usage at equivalent model size (medium model needs ~3 GB in float16 vs ~5 GB)
- Int8 quantisation support, which enables GPU transcription on cards with only 1.5 GB VRAM

The accuracy of the medium model is identical between the two implementations — the weights are the same; only the inference path differs.

### Why float16 with int8 fallback?

Float16 is the fastest compute type on modern NVIDIA GPUs (Tensor Core acceleration). However, 3 GB of VRAM is not universally available. The script loads in float16 and catches any `RuntimeError` mentioning "out of memory" or "cuda", then reloads in int8. This makes the pipeline functional on both high-end workstations and budget laptops with a GT 1630, with zero manual configuration.

The retry happens at two points: model load and per-file transcription. This covers the case where the model fits in VRAM but a particularly long audio file fills the remaining memory during inference.

### Why RMS normalisation over peak normalisation?

Peak normalisation sets the loudest sample to 1.0. For lecture recordings this is often a brief noise spike (chair scrape, desk knock), which leaves the actual speech much quieter than expected.

RMS (root-mean-square) energy targets the *average* signal power, which correlates with perceived loudness. The pipeline:
1. Computes the RMS of the entire decoded audio array.
2. Derives a linear gain: `gain = target_rms / rms`.
3. Clips the gain to a maximum of 20×, preventing extreme amplification of near-silent recordings.
4. Clips the amplified signal to ±1.0 to avoid integer overflow on export.

The 20× cap was chosen empirically: it is high enough to correct very quiet microphones, but low enough to avoid turning background noise into a wall of static.

### Why `while` instead of `if` for timestamp injection?

```python
while segment.start >= next_marker_at:
    lines.append(f"\n[{fmt_time(time_offset + next_marker_at)}]")
    next_marker_at += TIMESTAMP_INTERVAL
```

faster-whisper groups audio into variable-length segments. A single segment may span more than one 2-minute boundary (e.g., a 5-minute segment of continuous speech). Using `if` would emit only one marker per segment; using `while` correctly emits all missed markers before appending the segment text.

### Why PyAV (python-av) for audio decoding?

PyAV exposes FFmpeg's decoder and resampler directly. Advantages over alternatives:

| Library | WAV | MP3 | M4A | Resampling | Float32 output |
|---------|-----|-----|-----|------------|----------------|
| PyAV    | ✓   | ✓   | ✓   | Built-in   | ✓ |
| librosa | ✓   | ✓   | ✓   | Via SciPy  | ✓ |
| soundfile | ✓ | ✗   | ✗   | External   | ✓ |

PyAV handles any format FFmpeg supports without extra system dependencies, and its `AudioResampler` converts to 16 kHz mono (as required by Whisper) in a single pass over the stream.

### `condition_on_previous_text=True` — tradeoff

Setting this to `True` feeds each segment's decoded text back as context for the next segment. This dramatically improves transcription of sentences that span segment boundaries (Whisper's default segment length is ~30 s).

The downside: if Whisper misrecognises a word and that word is grammatically implausible, the error can propagate into the next segment ("hallucination chains"). `vad_filter=True` mitigates this by stripping long silences before transcription, which is the most common trigger for hallucinations.

### Why skip already-transcribed lectures?

The pipeline takes ~7 minutes per 2-hour lecture on a mid-range GPU. A partial failure (power cut, OOM, keyboard interrupt) should not require re-processing already-finished lectures. The skip check (`out_path.exists()`) makes the script idempotent: running it twice produces the same result as running it once.

---

## Stage 2 Design Decisions

### Why have Claude return JSON instead of markdown?

The Notion API requires block objects — not markdown text. If Claude returned markdown, the script would need to parse headings, bullets, and tables back into block schema. JSON eliminates that step entirely: the response is `json.loads()`-ed directly into the block builder.

The system prompt instructs Claude to return **only** the JSON object with no fences or explanation. A `try/except json.JSONDecodeError` surfaces any deviation clearly.

### Why three input sources?

Each document covers a different aspect of the lecture:

| Source | What it contributes |
|--------|-------------------|
| Transcript | Spoken explanations, examples, and emphasis that slides omit |
| Slide PDF | Visual structure, equation references, and topic ordering |
| Study guide | Which concepts are exam-relevant and at what depth |

Transcript alone produces notes that include off-topic discussion and miss slide-only content. Slides alone miss the instructor's verbal elaborations. The study guide grounds both — without it, Claude cannot distinguish a key examinable concept from background context.

### Why check for an existing Notion page before creating?

The Notion API has no built-in upsert. Without the existence check, re-running the script after a partial failure would create duplicate pages. The check queries the database by title before each create, making the pipeline idempotent.

### Why chunk Notion block creation at 100 blocks?

The Notion API rejects requests with more than 100 child blocks in a single call. The script appends additional blocks in subsequent calls if the generated notes exceed this limit, which can happen for long lectures with many timeline entries.
