"""Give the narration a quiet start and end.

A video that starts on the first word, or stops on the last, feels abrupt. This pads
the narration so it has at least ``start_gap`` seconds of quiet before the first word
and ``end_gap`` seconds after the last. Quiet the recording already has counts toward
the gap: a narration that starts after 0.4 s of room tone gets 0.6 s more for a 1 s gap,
and one with 3 s of quiet gets nothing. Speech is found with ffmpeg's silencedetect, the
way retime finds pauses.

The padding is added before transcription, so the SRT, the word timings, the music mix
and the video all share the padded timeline.

Usage:
    uv run python -m pad_audio narration_norm.wav padded.wav --start-gap 1 --end-gap 2
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import retime
from ffmpeg_progress import run_ffmpeg
from normalize_audio import CODEC, probe_audio

START_GAP = 1.0  # seconds of quiet before the first word
END_GAP = 2.0  # seconds of quiet after the last word
EDGE = 0.01  # a pause this close to the start or end of the file touches it
SLACK = 0.05  # a gap short by less than this is left as it is (silencedetect's edges wobble)


class Padding(NamedTuple):
    """What padding did to a narration: seconds of quiet added at the start and at the
    end, and where its first word starts afterwards (the quiet it had plus the quiet
    added), which is what lines an SRT up with it."""
    added_start: float
    added_end: float
    speech_start: float


def sample_rate(src: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
         "-of", "json", str(src)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True,
    ).stdout
    return int(json.loads(out)["streams"][0]["sample_rate"])


def quiet_edges(pauses: list[tuple[float, float]], duration: float) -> tuple[float, float]:
    """Seconds of quiet before the first sound and after the last, from silencedetect's
    pauses. A file that is silent throughout is quiet at both ends for its whole length."""
    lead = trail = 0.0
    if pauses and pauses[0][0] <= EDGE:
        lead = min(pauses[0][1], duration)
    if pauses and pauses[-1][1] >= duration - EDGE:
        trail = max(0.0, duration - pauses[-1][0])
    return lead, trail


def padding_needed(lead: float, trail: float, start_gap: float, end_gap: float) -> tuple[float, float]:
    """Seconds to add at the start and the end so each gap is at least as long as asked
    (give or take ``SLACK``)."""
    def need(gap: float, quiet: float) -> float:
        short = gap - quiet
        return short if short >= SLACK else 0.0

    return need(start_gap, lead), need(end_gap, trail)


def measure(src: Path) -> tuple[float, float, float]:
    """(quiet before the first word, quiet after the last, length) of ``src``, in seconds."""
    duration, _ = probe_audio(src)
    if not duration:
        raise RuntimeError(f"Can't read the length of {src}.")
    lead, trail = quiet_edges(retime.detect_pauses(src, duration=duration), duration)
    return lead, trail, duration


def pad(src: Path, dst: Path, start_gap: float = START_GAP, end_gap: float = END_GAP) -> Padding:
    """Write ``src`` padded with silence to ``dst``. The start is padded by a whole
    number of samples, and ``added_start`` is exactly that, so subtitle times can be
    shifted to match."""
    src, dst = Path(src), Path(dst)
    lead, trail, duration = measure(src)
    add_start, add_end = padding_needed(lead, trail, start_gap, end_gap)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if add_start <= 0 and add_end <= 0:
        print(f"    quiet already there: {lead:.2f} s before the first word, {trail:.2f} s after the last",
              flush=True)
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return Padding(0.0, 0.0, lead)
    rate = sample_rate(src)
    start_samples = round(add_start * rate)
    filters = []
    if start_samples:
        filters.append(f"adelay=delays={start_samples}S:all=1")
    if add_end > 0:
        filters.append(f"apad=pad_dur={add_end:.6f}")
    print(f"    padding: {start_samples / rate:.2f} s before the first word (had {lead:.2f} s), "
          f"{add_end:.2f} s after the last (had {trail:.2f} s)", flush=True)
    run_ffmpeg(
        ["ffmpeg", "-hide_banner", "-y", "-i", str(src), "-map", "0:a:0", "-af", ",".join(filters),
         "-c:a", CODEC, str(dst)],
        duration + add_start + add_end, "    padding",
    )
    added_start = start_samples / rate
    return Padding(added_start, add_end, lead + added_start)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--start-gap", type=float, default=START_GAP,
                    help=f"seconds of quiet before the first word (default {START_GAP:g})")
    ap.add_argument("--end-gap", type=float, default=END_GAP,
                    help=f"seconds of quiet after the last word (default {END_GAP:g})")
    args = ap.parse_args(argv)
    pad(args.audio, args.output, args.start_gap, args.end_gap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
