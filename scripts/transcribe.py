"""
Lecture Transcription Pipeline — Stage 1
=========================================
Transcribes multi-part lecture WAV recordings into timestamped text files using
faster-whisper with CUDA GPU acceleration.

Pipeline overview
-----------------
1. Discover all ``LectureXPartY.wav`` files in ``inputs/audios/``.
2. Group files by lecture number and sort by part number.
3. For each lecture without an existing transcript:
   a. Optionally normalise audio volume via RMS gain (useful for quiet mics).
   b. Transcribe each part with faster-whisper (medium model, CUDA float16).
   c. Inject ``[MM:SS]`` timestamp markers every ~2 minutes so the reader can
      jump directly to any point in the original recording.
   d. Concatenate all parts into a single ``outputs/transcripts/lecture_N.txt``.

GPU memory strategy
-------------------
The script loads the model once in float16 (fastest, needs ~3 GB VRAM).  If a
CUDA out-of-memory error is raised — either during model load or during
transcription of a specific file — it automatically retries with int8 compute
type (~1.5 GB VRAM).  This makes the pipeline functional on both high-end and
budget GPUs without any manual configuration.

RMS normalisation
-----------------
Some recordings are captured at very low gain.  Rather than peak-normalise
(which compresses dynamics), the script targets a root-mean-square (RMS) energy
level and applies a linear gain.  Gain is capped at 20× to prevent extreme
distortion on near-silent passages.  Lectures that need this treatment are
listed in ``NORMALIZE_LECTURES``.

Usage
-----
    # Transcribe all pending lectures
    python scripts/transcribe.py

    # Preview detected files without transcribing
    python scripts/transcribe.py --dry-run

    # Transcribe specific lecture numbers only
    python scripts/transcribe.py --lectures 1 3 5

    # Skip volume normalisation for all lectures
    python scripts/transcribe.py --no-normalize
"""

__version__ = "1.0.0"

import argparse
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & tunable constants
# ---------------------------------------------------------------------------

AUDIOS_DIR = Path("inputs/audios")
OUTPUTS_DIR = Path("outputs/transcripts")

TIMESTAMP_INTERVAL = 120  # seconds between [MM:SS] markers

# Lecture numbers whose audio needs a volume boost before transcription.
# Add a lecture index here if the recording is too quiet to transcribe reliably.
# The script will apply RMS-based gain automatically (see load_audio_normalized).
NORMALIZE_LECTURES: set[int] = set()

TARGET_RMS = 0.1   # desired RMS energy level (0.0–1.0); raise to 0.15 if still quiet
MAX_GAIN = 20.0    # hard cap on gain multiplier — prevents extreme distortion


# ---------------------------------------------------------------------------
# CUDA / Windows setup
# ---------------------------------------------------------------------------

def configure_cuda_paths() -> None:
    """
    Add CUDA 12 DLL directories to PATH so ctranslate2 can locate them.

    The ``nvidia-cublas-cu12`` and ``nvidia-cuda-nvrtc-cu12`` pip packages
    install their DLLs inside site-packages.  On Windows these are not on PATH
    by default, which causes an import error.  This function scans all
    site-packages roots and appends any matching ``nvidia/<pkg>/bin`` directories.

    Also sets KMP_DUPLICATE_LIB_OK to suppress the duplicate OpenMP runtime
    warning that appears when mixing Anaconda and pip packages on Windows.
    """
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    import site
    for sp in site.getsitepackages():
        for subdir in ("nvidia/cublas/bin", "nvidia/cuda_nvrtc/bin"):
            dll_path = os.path.join(sp, subdir.replace("/", os.sep))
            if os.path.isdir(dll_path) and dll_path not in os.environ.get("PATH", ""):
                os.environ["PATH"] = dll_path + os.pathsep + os.environ.get("PATH", "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt_time(seconds: float) -> str:
    """Format a duration in seconds as MM:SS."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m:02d}:{s:02d}"


def load_audio_normalized(
    wav_path: Path,
    target_rms: float = TARGET_RMS,
    max_gain: float = MAX_GAIN,
    sample_rate: int = 16000,
) -> tuple[object, float]:
    """
    Decode an audio file to a float32 numpy array at 16 kHz mono and apply
    RMS-based gain normalisation.

    Parameters
    ----------
    wav_path:
        Path to the audio file (WAV, MP3, M4A — anything PyAV can open).
    target_rms:
        Desired RMS energy level after normalisation (0.0–1.0).
    max_gain:
        Upper bound on the gain multiplier.  Prevents extreme amplification of
        near-silent recordings.
    sample_rate:
        Output sample rate in Hz.  faster-whisper expects 16 000 Hz.

    Returns
    -------
    audio : numpy.ndarray
        Normalised float32 audio array.
    duration : float
        Audio duration in seconds.
    """
    import av
    import numpy as np

    chunks = []
    container = av.open(str(wav_path))
    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="mono", rate=sample_rate
    )
    for frame in container.decode(audio=0):
        frame.pts = None
        for resampled in resampler.resample(frame):
            chunks.append(resampled.to_ndarray()[0])
    for resampled in resampler.resample(None):   # flush resampler
        chunks.append(resampled.to_ndarray()[0])
    container.close()

    audio = np.concatenate(chunks).astype(np.float32)
    duration = len(audio) / sample_rate

    rms = float(np.sqrt(np.mean(audio**2)))
    if rms > 0:
        gain = min(target_rms / rms, max_gain)
        if gain > 1.1:
            print(
                f"    [volume boost: {gain:.1f}x  (original RMS: {rms:.4f})]",
                flush=True,
            )
        audio = np.clip(audio * gain, -1.0, 1.0)

    return audio, duration


def load_model(compute_type: str = "float16"):
    """Load the faster-whisper medium model on CUDA with the given compute type."""
    from faster_whisper import WhisperModel

    print(f"Loading faster-whisper model (medium, cuda, {compute_type}) ...", flush=True)
    return WhisperModel("medium", device="cuda", compute_type=compute_type)


def transcribe_file(
    model,
    wav_path: Path,
    time_offset: float = 0.0,
    normalize: bool = False,
) -> tuple[list[str], float]:
    """
    Transcribe a single audio file and return timestamped text lines.

    Parameters
    ----------
    model:
        A loaded ``faster_whisper.WhisperModel`` instance.
    wav_path:
        Path to the audio file to transcribe.
    time_offset:
        Seconds to add to every timestamp.  Used to produce absolute timestamps
        when concatenating multiple parts of the same lecture.
    normalize:
        If True, decode the audio and apply RMS gain before passing to Whisper.
        Otherwise the file path is passed directly (faster, but skips normalisation).

    Returns
    -------
    lines:
        List of strings alternating between ``[MM:SS]`` markers and transcript text.
    duration:
        Duration of this audio file in seconds.
    """
    print(f"  Transcribing: {wav_path.name} ...", flush=True)
    t0 = time.time()

    if normalize:
        audio_input, audio_duration = load_audio_normalized(wav_path)
    else:
        audio_input = str(wav_path)
        audio_duration = None   # will be read from Whisper's info object

    segments, info = model.transcribe(
        audio_input,
        beam_size=5,
        language="en",
        condition_on_previous_text=True,  # improves coherence across segment boundaries
        vad_filter=True,                  # skip silent passages to reduce hallucinations
    )

    lines: list[str] = []
    # Threshold for the next timestamp injection (relative to this file's start).
    next_marker_at = 0.0

    for segment in segments:
        # Use a while-loop (not if) so that a single segment spanning multiple
        # 2-minute boundaries correctly emits all intermediate markers.
        while segment.start >= next_marker_at:
            absolute_time = time_offset + next_marker_at
            lines.append(f"\n[{fmt_time(absolute_time)}]")
            next_marker_at += TIMESTAMP_INTERVAL

        lines.append(segment.text.strip())

    duration = audio_duration if audio_duration is not None else info.duration
    elapsed = time.time() - t0
    print(f"    Done in {elapsed:.1f}s  (audio length: {fmt_time(duration)})", flush=True)
    return lines, duration


def discover_lectures(
    audios_dir: Path,
) -> dict[int, list[tuple[int, Path]]]:
    """
    Scan *audios_dir* for files matching ``LectureXPartY.wav`` (case-insensitive).

    Returns
    -------
    dict mapping lecture_number → [(part_number, Path), ...] sorted by part_number.
    """
    pattern = re.compile(r"[Ll]ecture(\d+)[Pp]art(\d+)", re.IGNORECASE)
    lectures: dict[int, list[tuple[int, Path]]] = defaultdict(list)

    for wav in sorted(audios_dir.glob("*.wav")):
        match = pattern.search(wav.stem)
        if not match:
            print(f"WARNING: Skipping unrecognised filename: {wav.name}")
            continue
        lec_num = int(match.group(1))
        part_num = int(match.group(2))
        lectures[lec_num].append((part_num, wav))

    for lec_num in lectures:
        lectures[lec_num].sort(key=lambda x: x[0])

    return dict(sorted(lectures.items()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe lecture WAV files to timestamped text using faster-whisper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/transcribe.py                   # transcribe all pending lectures
  python scripts/transcribe.py --dry-run         # preview detected files only
  python scripts/transcribe.py --lectures 2 4    # transcribe lectures 2 and 4
  python scripts/transcribe.py --no-normalize    # skip RMS volume boost
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print detected lecture files and exit without transcribing.",
    )
    parser.add_argument(
        "--lectures",
        nargs="+",
        type=int,
        metavar="N",
        help="Process only the specified lecture numbers (e.g. --lectures 1 3 5).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable RMS volume normalisation for all lectures.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    configure_cuda_paths()
    args = parse_args()

    lectures = discover_lectures(AUDIOS_DIR)
    if not lectures:
        print("No WAV files found in", AUDIOS_DIR)
        sys.exit(1)

    # Filter to requested lecture numbers if --lectures was given.
    if args.lectures:
        missing = set(args.lectures) - set(lectures)
        if missing:
            print(f"WARNING: Lectures not found: {sorted(missing)}")
        lectures = {k: v for k, v in lectures.items() if k in args.lectures}
        if not lectures:
            print("No matching lectures found.")
            sys.exit(1)

    print(f"Found {len(lectures)} lecture(s): {list(lectures.keys())}\n")

    if args.dry_run:
        for lec_num, parts in lectures.items():
            print(f"  Lecture {lec_num}:")
            for part_num, path in parts:
                print(f"    Part {part_num}: {path}")
        print("\nDry run complete — no files were transcribed.")
        return

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load model once; retry with int8 on CUDA out-of-memory.
    compute_type = "float16"
    try:
        model = load_model(compute_type)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() or "cuda" in str(exc).lower():
            print(f"CUDA OOM with {compute_type}, retrying with int8 ...")
            compute_type = "int8"
            model = load_model(compute_type)
        else:
            raise
    print()

    for lec_num, parts in lectures.items():
        out_path = OUTPUTS_DIR / f"lecture_{lec_num}.txt"

        if out_path.exists():
            print(f"Skipping lecture {lec_num} — transcript already exists: {out_path}")
            continue

        normalize = (not args.no_normalize) and (lec_num in NORMALIZE_LECTURES)
        label = " [volume boost ON]" if normalize else ""
        print(f"=== Lecture {lec_num} ({len(parts)} part(s)){label} ===")
        t_lecture_start = time.time()

        all_lines = [f"# Lecture {lec_num} Transcript\n"]
        time_offset = 0.0

        for part_num, wav_path in parts:
            all_lines.append(f"\n\n--- Part {part_num} ---\n")
            try:
                lines, duration = transcribe_file(
                    model, wav_path, time_offset, normalize=normalize
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print(f"  CUDA OOM on {wav_path.name}, retrying with int8 ...")
                    model = load_model("int8")
                    lines, duration = transcribe_file(
                        model, wav_path, time_offset, normalize=normalize
                    )
                else:
                    raise
            all_lines.extend(lines)
            time_offset += duration

        transcript = "\n".join(all_lines) + "\n"
        out_path.write_text(transcript, encoding="utf-8")

        elapsed = time.time() - t_lecture_start
        print(f"  Saved → {out_path}  (total elapsed: {fmt_time(elapsed)})\n")

    print("All done.")


if __name__ == "__main__":
    main()
