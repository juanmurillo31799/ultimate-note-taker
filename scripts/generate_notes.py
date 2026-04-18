"""
Lecture Note Generation Pipeline — Stage 2
===========================================
Reads lecture transcripts produced by Stage 1, combines them with the
corresponding slide PDFs and the exam study guide, then calls the Anthropic
API to generate structured notes and publishes them as Notion pages.

Prerequisites
-------------
1. Run ``scripts/transcribe.py`` first to produce transcripts.
2. Place slide PDFs in ``inputs/slides/`` named ``lecture_N.pdf``
   (e.g. ``lecture_1.pdf``, ``lecture_2.pdf``).
3. Place your exam/study guide at ``inputs/study_guide/exam_guide.txt``.
4. Copy ``.env.example`` to ``.env`` and fill in the three API keys.

How it works
------------
For each ``outputs/transcripts/lecture_N.txt``:

1. **Collect context** — read the transcript, extract text from the matching
   PDF with pypdf, and read the study guide.
2. **Generate notes** — send all three documents to Claude (claude-sonnet-4-6)
   with a structured system prompt.  Claude returns a JSON object whose keys
   map directly to Notion block types, avoiding an extra parsing step.
3. **Publish to Notion** — create a new page in the configured database using
   the Notion API, converting the JSON into rich Notion blocks (headings,
   bullet lists, tables, callouts).
4. **Idempotency** — the script queries the database for an existing page with
   a matching title before creating a new one, so re-runs are safe.

Usage
-----
    # Generate notes for all available transcripts
    python scripts/generate_notes.py

    # Preview what would be processed without calling any API
    python scripts/generate_notes.py --dry-run

    # Process specific lectures only
    python scripts/generate_notes.py --lectures 1 3
"""

__version__ = "1.0.0"

import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

TRANSCRIPTS_DIR = Path("outputs/transcripts")
SLIDES_DIR = Path("inputs/slides")
STUDY_GUIDE_PATH = Path("inputs/study_guide/exam_guide.txt")

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a study assistant that converts lecture materials into structured notes.

You will receive three inputs:
1. A timestamped lecture transcript
2. The text extracted from the lecture slide deck (may be sparse — slides are visual)
3. An exam study guide that classifies topics as TK (To Know) or TU (To Understand)

Your task is to produce a JSON object with the following keys:

{
  "title": "Lecture N — <inferred topic in 5 words or fewer>",
  "key_concepts": [
    {"term": "...", "definition": "1–2 sentences from the lecture, not the slides"}
  ],
  "exam_topics": [
    {"classification": "TK|TU", "topic": "...", "note": "what to know/understand"}
  ],
  "timeline": [
    {"timestamp": "[MM:SS]", "topic": "brief description of what is covered"}
  ],
  "potential_exam_questions": [
    "Question 1?",
    "Question 2?"
  ],
  "emphasis": [
    "Topic the lecturer spent the most time on (signal: repeated explanations, examples)"
  ]
}

Rules:
- Return ONLY the JSON object — no markdown fences, no explanation.
- key_concepts: include every term explicitly defined in the lecture (min 5, max 20).
- exam_topics: only include topics that appear in the study guide.
- timeline: one entry per major topic shift; use the [MM:SS] markers from the transcript.
- potential_exam_questions: exactly 5 questions, phrased as a student would see them.
- emphasis: list 2–3 topics. A topic qualifies if the lecturer returned to it more than once
  or spent more than 5 minutes explaining it.
- Be concise. Do not paraphrase filler or off-topic conversation.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_env() -> dict[str, str]:
    """Load API keys from .env and return them as a dict."""
    load_dotenv()
    keys = {
        "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),
        "notion": os.getenv("NOTION_API_KEY", ""),
        "notion_db": os.getenv("NOTION_DATABASE_ID", ""),
    }
    missing = [k for k, v in keys.items() if not v]
    if missing:
        print(
            "ERROR: Missing environment variables. "
            "Copy .env.example to .env and fill in:\n"
            + "\n".join(f"  {k}" for k in missing)
        )
        sys.exit(1)
    return keys


def extract_pdf_text(pdf_path: Path) -> str:
    """Return plain text extracted from all pages of a PDF."""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("WARNING: pypdf not installed — slide context will be empty.")
        return ""

    if not pdf_path.exists():
        return ""

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def discover_transcripts(
    transcripts_dir: Path,
    lecture_filter: list[int] | None = None,
) -> list[tuple[int, Path]]:
    """
    Return a sorted list of (lecture_number, path) for all available transcripts.
    Optionally filter to specific lecture numbers.
    """
    pattern = re.compile(r"lecture_(\d+)\.txt", re.IGNORECASE)
    results = []
    for path in sorted(transcripts_dir.glob("lecture_*.txt")):
        match = pattern.match(path.name)
        if match:
            num = int(match.group(1))
            if lecture_filter is None or num in lecture_filter:
                results.append((num, path))
    return results


def page_exists(notion_client, database_id: str, title: str) -> bool:
    """Return True if a Notion page with this exact title already exists."""
    response = notion_client.databases.query(
        database_id=database_id,
        filter={
            "property": "title",
            "title": {"equals": title},
        },
    )
    return len(response.get("results", [])) > 0


def build_notion_blocks(notes: dict) -> list[dict]:
    """
    Convert the structured notes dict into Notion API block objects.
    See: https://developers.notion.com/reference/block
    """
    blocks = []

    def heading2(text: str) -> dict:
        return {
            "object": "block",
            "type": "heading_2",
            "heading_2": {"rich_text": [{"type": "text", "text": {"content": text}}]},
        }

    def bullet(text: str) -> dict:
        return {
            "object": "block",
            "type": "bulleted_list_item",
            "bulleted_list_item": {
                "rich_text": [{"type": "text", "text": {"content": text}}]
            },
        }

    def callout(text: str, emoji: str = "⚠️") -> dict:
        return {
            "object": "block",
            "type": "callout",
            "callout": {
                "rich_text": [{"type": "text", "text": {"content": text}}],
                "icon": {"type": "emoji", "emoji": emoji},
            },
        }

    def divider() -> dict:
        return {"object": "block", "type": "divider", "divider": {}}

    # ── Key Concepts ──────────────────────────────────────────────────────────
    blocks.append(heading2("Key Concepts"))
    for item in notes.get("key_concepts", []):
        blocks.append(bullet(f"{item['term']}: {item['definition']}"))

    blocks.append(divider())

    # ── Exam-Flagged Topics ───────────────────────────────────────────────────
    blocks.append(heading2("Exam-Flagged Topics"))
    for item in notes.get("exam_topics", []):
        tag = item.get("classification", "")
        topic = item.get("topic", "")
        note = item.get("note", "")
        blocks.append(bullet(f"[{tag}] {topic} — {note}"))

    blocks.append(divider())

    # ── Lecture Timeline ──────────────────────────────────────────────────────
    blocks.append(heading2("Lecture Timeline"))
    for entry in notes.get("timeline", []):
        ts = entry.get("timestamp", "")
        topic = entry.get("topic", "")
        blocks.append(bullet(f"{ts}  {topic}"))

    blocks.append(divider())

    # ── Potential Exam Questions ──────────────────────────────────────────────
    blocks.append(heading2("Potential Exam Questions"))
    for q in notes.get("potential_exam_questions", []):
        blocks.append(bullet(q))

    blocks.append(divider())

    # ── Topics the Lecturer Emphasised ───────────────────────────────────────
    blocks.append(heading2("Topics Emphasised in Lecture"))
    for item in notes.get("emphasis", []):
        blocks.append(callout(item))

    return blocks


def generate_notes(
    anthropic_client,
    transcript: str,
    slide_text: str,
    study_guide: str,
) -> dict:
    """
    Call the Claude API and return parsed notes as a dict.
    Raises ValueError if the model returns invalid JSON.
    """
    user_content = (
        "## Transcript\n\n"
        + transcript
        + "\n\n## Slide Content\n\n"
        + (slide_text or "(no slides provided)")
        + "\n\n## Exam Study Guide\n\n"
        + (study_guide or "(no study guide provided)")
    )

    response = anthropic_client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )

    raw = response.content[0].text.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Claude returned invalid JSON: {exc}\n\nRaw response:\n{raw}") from exc


def publish_to_notion(
    notion_client,
    database_id: str,
    notes: dict,
) -> str:
    """
    Create a Notion page from structured notes and return the page URL.
    """
    title = notes.get("title", "Lecture Notes")
    blocks = build_notion_blocks(notes)

    # Notion API accepts max 100 blocks per request; chunk if needed.
    page = notion_client.pages.create(
        parent={"database_id": database_id},
        properties={
            "title": {
                "title": [{"type": "text", "text": {"content": title}}]
            }
        },
        children=blocks[:100],
    )
    page_id = page["id"]

    # Append remaining blocks if the notes were large.
    for i in range(100, len(blocks), 100):
        notion_client.blocks.children.append(
            block_id=page_id,
            children=blocks[i : i + 100],
        )

    return page.get("url", f"https://notion.so/{page_id.replace('-', '')}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate structured Notion notes from lecture transcripts via Claude.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/generate_notes.py               # process all transcripts
  python scripts/generate_notes.py --dry-run     # preview without calling APIs
  python scripts/generate_notes.py --lectures 2  # process lecture 2 only
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be processed without calling any API.",
    )
    parser.add_argument(
        "--lectures",
        nargs="+",
        type=int,
        metavar="N",
        help="Process only the specified lecture numbers.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    transcripts = discover_transcripts(TRANSCRIPTS_DIR, args.lectures)
    if not transcripts:
        print("No transcripts found in", TRANSCRIPTS_DIR)
        print("Run scripts/transcribe.py first.")
        sys.exit(0)

    print(f"Found {len(transcripts)} transcript(s): {[n for n, _ in transcripts]}\n")

    if args.dry_run:
        for lec_num, path in transcripts:
            pdf = SLIDES_DIR / f"lecture_{lec_num}.pdf"
            print(f"  Lecture {lec_num}:")
            print(f"    Transcript : {path}")
            print(f"    Slides     : {pdf} {'(found)' if pdf.exists() else '(not found)'}")
        print(f"  Study guide: {STUDY_GUIDE_PATH} {'(found)' if STUDY_GUIDE_PATH.exists() else '(not found)'}")
        print("\nDry run complete — no APIs were called.")
        return

    keys = load_env()

    import anthropic
    from notion_client import Client as NotionClient

    anthropic_client = anthropic.Anthropic(api_key=keys["anthropic"])
    notion_client = NotionClient(auth=keys["notion"])
    database_id = keys["notion_db"]

    study_guide = STUDY_GUIDE_PATH.read_text(encoding="utf-8") if STUDY_GUIDE_PATH.exists() else ""
    if not study_guide:
        print("WARNING: Study guide not found — exam topic flagging will be skipped.\n")

    for lec_num, transcript_path in transcripts:
        print(f"=== Lecture {lec_num} ===")

        transcript = transcript_path.read_text(encoding="utf-8")
        slide_text = extract_pdf_text(SLIDES_DIR / f"lecture_{lec_num}.pdf")

        print("  Generating notes via Claude API ...", flush=True)
        try:
            notes = generate_notes(anthropic_client, transcript, slide_text, study_guide)
        except (ValueError, Exception) as exc:
            print(f"  ERROR generating notes for lecture {lec_num}: {exc}")
            continue

        title = notes.get("title", f"Lecture {lec_num}")

        if page_exists(notion_client, database_id, title):
            print(f"  Skipping — Notion page already exists: '{title}'")
            continue

        print(f"  Publishing to Notion: '{title}' ...", flush=True)
        try:
            url = publish_to_notion(notion_client, database_id, notes)
            print(f"  Created → {url}\n")
        except Exception as exc:
            print(f"  ERROR publishing lecture {lec_num} to Notion: {exc}\n")
            continue

    print("All done.")


if __name__ == "__main__":
    main()
