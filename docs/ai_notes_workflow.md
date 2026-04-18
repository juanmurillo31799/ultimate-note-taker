# AI Note Generation Workflow

This document describes Stage 2 of the pipeline: how lecture transcripts, slide content, and a study guide are combined and sent to Claude to produce structured Notion pages.

---

## Overview

Stage 1 (`transcribe.py`) converts lecture audio into timestamped text. Stage 2 (`generate_notes.py`) synthesises that text with the lecture slides and an exam study guide, calls the Anthropic API, and publishes the result to Notion.

```
Transcript + Slides + Study Guide
           │
           ▼
     Claude API (claude-sonnet-4-6)
           │
           ▼
     Structured JSON Notes
           │
           ▼
     Notion API → New Page
```

---

## Inputs per Lecture

| Input | Path | Purpose |
|-------|------|---------|
| Transcript | `outputs/transcripts/lecture_N.txt` | Spoken explanations, examples, instructor emphasis |
| Slide deck | `inputs/slides/lecture_N.pdf` | Visual structure, equation references, topic ordering |
| Study guide | `inputs/study_guide/exam_guide.txt` | Exam-relevant topics and depth (TK / TU classification) |

Each source fills gaps that the others leave. The transcript alone includes off-topic discussion and misses slide-only content. Slides alone omit verbal elaboration. The study guide grounds both — without it, Claude cannot distinguish an examinable concept from background context.

---

## The Claude Prompt

The system prompt instructs Claude to return a single JSON object. Using JSON (not markdown) avoids a parsing step because the Notion API expects block objects, not prose.

**System prompt (excerpt):**
```
You are a study assistant that converts lecture materials into structured notes.

Produce a JSON object with the following keys:
{
  "title": "Lecture N — <inferred topic in 5 words or fewer>",
  "key_concepts": [{"term": "...", "definition": "1-2 sentences from the lecture"}],
  "exam_topics": [{"classification": "TK|TU", "topic": "...", "note": "..."}],
  "timeline": [{"timestamp": "[MM:SS]", "topic": "brief description"}],
  "potential_exam_questions": ["Question 1?", ...],
  "emphasis": ["Topic the lecturer returned to most often"]
}

Rules:
- Return ONLY the JSON — no markdown fences, no explanation.
- exam_topics: only include topics that appear in the study guide.
- potential_exam_questions: exactly 5 questions.
- emphasis: 2-3 topics the lecturer spent >5 minutes on or revisited.
```

**User message structure:**
```
## Transcript
<full timestamped transcript>

## Slide Content
<text extracted from PDF via pypdf>

## Exam Study Guide
<contents of exam_guide.txt>
```

---

## Notion Page Structure

Each generated page contains the following sections:

| Section | Notion block type | Content |
|---------|------------------|---------|
| Title | Page title | `Lecture N — <Topic>` |
| Key Concepts | `heading_2` + `bulleted_list_item` | Term: definition (sourced from spoken lecture) |
| Exam-Flagged Topics | `heading_2` + `bulleted_list_item` | `[TK]` or `[TU]` tag + what to know |
| Lecture Timeline | `heading_2` + `bulleted_list_item` | `[MM:SS]  Topic shift description` |
| Potential Exam Questions | `heading_2` + `bulleted_list_item` | 5 likely exam questions |
| Topics Emphasised | `callout` (⚠️) | Concepts the lecturer stressed most |

The `[MM:SS]` timestamps in the timeline link directly back to the transcript, so any concept that needs clarification can be located in the original recording in seconds.

---

## Idempotency

Before creating a page, the script queries the Notion database for a page whose title matches the one Claude would generate. If a match is found, the lecture is skipped. This means the script can be re-run after a partial failure without creating duplicate pages.

---

## Setup

1. Create a Notion integration at [notion.so/my-integrations](https://www.notion.so/my-integrations).
2. Share the target database with the integration.
3. Copy the database ID from its URL: `notion.so/<workspace>/<DATABASE_ID>?v=...`
4. Fill in `.env`:
   ```
   ANTHROPIC_API_KEY=...
   NOTION_API_KEY=...
   NOTION_DATABASE_ID=...
   ```

---

## Potential Enhancements

The current pipeline automates everything from audio to Notion. A few directions for further development:

- **Automatic slide matching** — infer the lecture number from the slide filename automatically when naming conventions vary.
- **Multi-language support** — `transcribe.py` accepts a `--language` flag; `generate_notes.py` could pass the language to Claude for non-English courses.
- **Incremental updates** — instead of checking by title, store Notion page IDs in a local JSON manifest so lectures can be updated (not just created) after re-transcription.
- **Batch API** — for large courses (10+ lectures), the Anthropic Batch API can process all note generation requests in parallel at reduced cost.

<!-- Add a screenshot of a sample Notion page here (blur any personal data) -->
