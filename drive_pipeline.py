"""One-shot SubGen pipeline for a Google Drive folder (made for Colab).

Expected layout under ``--root`` (Colab: /content/drive/MyDrive/subgen):

    narration.wav       narration audio (required)
    clips/*.mp4         background clips, joined in natural filename order (required)
    script.txt          original script, used for cue wording if present (optional)
    528Hz_ambient.m4a   background music under the narration, if present (optional;
                        if missing, the one in MyDrive/subgen is used)
    output/             narration.srt, narration.mp4 and narration_norm.wav are written here
    subgen.json         the project's own options (optional; or one in the folder above for a
                        whole channel), e.g. {"position": "bottom", "tint-opacity": 0}

The narration is first loudness-normalized for YouTube (-14 LUFS, -1.5 dBTP,
48 kHz) and padded to a quiet start and end (--start-gap, --end-gap); that audio
is what gets transcribed and put in the video.
The result is reused on later runs while narration.wav and the loudness settings
are unchanged (checked against output/.narration_norm.json).

The clips are first copied to local disk, 16 at a time: a single Drive read
stream is slower than the GPU encode (it capped full runs at ~2.6x realtime),
but parallel reads add up. Clips already copied earlier in the session are
skipped. --stream-clips reads them straight from Drive during the encode instead. Clip details are cached in
output/.clip_info_cache.json, so reruns over the same clips start right away.
The narration and outputs go through local disk, then outputs are copied to Drive.

Usage (Colab, after mounting Drive):
    !python -m drive_pipeline
    !python -m drive_pipeline --model large-v3-turbo     # extra options go to subgen
    !python -m drive_pipeline --srt-only                 # just the subtitles
    !python -m drive_pipeline --reuse-srt                # re-render output/narration.srt (e.g. after editing it)
    !python -m drive_pipeline --lufs -16                 # different loudness target
    !python -m drive_pipeline --no-normalize             # use narration.wav as is
    !python -m drive_pipeline --music-level -24          # quieter background music
    !python -m drive_pipeline --no-music                 # no background music
    !python -m drive_pipeline --tint-opacity 0.3         # lighter indigo tint (Shorts default to no tint)
    !python -m drive_pipeline --no-retime                # keep subtitle times as WhisperX gave them
    !python -m drive_pipeline --position bottom          # subtitles near the bottom, long sentences split
    !python -m drive_pipeline --root /content/drive/MyDrive/subgen_shorts   # a YouTube Short
        (Shorts show short phrases; --sentences shows whole sentences)
        (portrait clips make a 1080x1920 Short automatically; --format shorts/landscape forces it)
    !python -m drive_pipeline --review                   # output/narration_review.mp4 with clip names
    !python -m drive_pipeline --stream-clips             # read clips from Drive during the encode
    !python -m drive_pipeline --check-routes             # just check which video route works (~1 min)
    !python -m drive_pipeline --benchmark                # time each video route and the Drive read speed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import srt
from tqdm import tqdm

import background_music
import normalize_audio
import pad_audio
import phrases
import retime
import srt2mp4

DEFAULT_ROOT = Path("/content/drive/MyDrive/subgen")
MAIN_FOLDER_NAME = "subgen"  # a sibling folder with this name is checked for shared background music


def on_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir()


def default_root() -> Path | None:
    """Colab: the Drive folder. Elsewhere: the current folder, if it holds a narration."""
    if on_colab():
        return DEFAULT_ROOT
    return Path.cwd() if (Path.cwd() / "narration.wav").is_file() else None


def default_work_dir(root: Path) -> Path:
    """Where intermediate files and caches live between runs. On Colab, local disk
    under /content. Elsewhere a per-project folder on local disk (never next to the
    project, which may be a Google Drive for desktop folder that would sync it)."""
    if on_colab():
        return Path("/content/subgen-work")
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "SubGen" / "work"
    tag = hashlib.sha1(str(root.resolve()).encode("utf-8")).hexdigest()[:8]
    return base / f"{root.resolve().name or 'project'}-{tag}"


def music_candidates(root: Path, name: str) -> list[Path]:
    """Where to look for the background music: the project folder, then the main
    ``subgen`` folder next to it (so a Shorts folder shares its music), then the
    Colab Drive folder."""
    out: list[Path] = []
    for cand in (root / name, root.parent / MAIN_FOLDER_NAME / name, DEFAULT_ROOT / name):
        if cand not in out:
            out.append(cand)
    return out


def copy_in(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    shutil.copyfile(src, dst)
    return dst


NORM_META = ".narration_norm.json"


def normalized_narration(
    audio_src: Path, out_dir: Path, work_in: Path, lufs: float, true_peak: float,
    start_gap: float = 0.0, end_gap: float = 0.0,
) -> Path:
    """Loudness-normalized copy of ``audio_src`` on local disk.

    Normalizing a long narration takes minutes, so the result is reused while the
    source file (name, size, modification time) and the settings are unchanged:
    first from local disk (same Colab session), then from the copy saved on Drive.
    Each copy has a small JSON file next to it describing what it was made from, and
    how much quiet was added at each end and where the first word starts (see
    ``recorded_padding``).

    With ``start_gap`` / ``end_gap``, the result is also padded so it has at least that
    much quiet before the first word and after the last (pad_audio)."""
    st = audio_src.stat()
    key = {"source": audio_src.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
           "lufs": lufs, "true_peak": true_peak, "sample_rate": normalize_audio.SAMPLE_RATE,
           "codec": normalize_audio.CODEC, "start_gap": start_gap, "end_gap": end_gap}
    name = f"{audio_src.stem}{normalize_audio.SUFFIX}.wav"
    local, local_meta = work_in / name, work_in / NORM_META
    saved, saved_meta = out_dir / name, out_dir / NORM_META

    def matches(meta: Path, wav: Path) -> bool:
        try:
            recorded = json.loads(meta.read_text(encoding="utf-8"))
            return wav.is_file() and all(recorded.get(k) == v for k, v in key.items())
        except (OSError, ValueError):
            return False

    work_in.mkdir(parents=True, exist_ok=True)
    if matches(local_meta, local):
        print(f"Reusing normalized narration {local} (narration.wav unchanged)", flush=True)
        return local
    if matches(saved_meta, saved):
        print(f"Reusing normalized narration {saved} (narration.wav unchanged)", flush=True)
        local_meta.unlink(missing_ok=True)
        shutil.copyfile(saved, local)
        shutil.copyfile(saved_meta, local_meta)
        return local

    print(f"Copying narration from {audio_src.parent}", flush=True)
    raw = copy_in(audio_src, work_in)
    print(f"Normalizing narration to {lufs:g} LUFS, {true_peak:g} dBTP", flush=True)
    local_meta.unlink(missing_ok=True)
    saved_meta.unlink(missing_ok=True)
    if start_gap > 0 or end_gap > 0:
        unpadded = work_in / f"{audio_src.stem}_unpadded{normalize_audio.SUFFIX}.wav"
        normalize_audio.normalize(raw, unpadded, lufs, true_peak)
        print("Giving the narration a quiet start and end", flush=True)
        padding = pad_audio.pad(unpadded, local, start_gap, end_gap)
        unpadded.unlink(missing_ok=True)
    else:
        normalize_audio.normalize(raw, local, lufs, true_peak)
        padding = pad_audio.Padding(0.0, 0.0, pad_audio.measure(local)[0])
    meta = json.dumps({**key, **padding._asdict()})
    local_meta.write_text(meta, encoding="utf-8")
    shutil.copyfile(local, saved)
    saved_meta.write_text(meta, encoding="utf-8")  # written last: marks the Drive copy complete
    print(f"Saved {saved}", flush=True)
    return local


def recorded_padding(work_in: Path) -> pad_audio.Padding:
    """What ``normalized_narration`` recorded about the padding of its narration."""
    try:
        meta = json.loads((work_in / NORM_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return pad_audio.Padding(*(float(meta.get(f, 0.0)) for f in pad_audio.Padding._fields))


def padded_narration(raw: Path, work_in: Path, start_gap: float, end_gap: float) -> tuple[Path, pad_audio.Padding]:
    """``raw`` (not normalized) padded with quiet at both ends, and what padding did.
    Padding is quick, so it isn't cached."""
    if start_gap <= 0 and end_gap <= 0:
        return raw, pad_audio.Padding(0.0, 0.0, pad_audio.measure(raw)[0])
    print("Giving the narration a quiet start and end", flush=True)
    out = work_in / f"{raw.stem}_padded.wav"
    return out, pad_audio.pad(raw, out, start_gap, end_gap)


SRT_META = ".narration_srt.json"


def srt_speech_start(out_dir: Path) -> float | None:
    """Where the first word started in the narration the output SRT was transcribed
    from, or None for an SRT with no record (one from before the padding)."""
    try:
        value = json.loads((out_dir / SRT_META).read_text(encoding="utf-8")).get("speech_start")
    except (OSError, ValueError):
        return None
    return None if value is None else float(value)


def save_srt_speech_start(out_dir: Path, speech_start: float) -> None:
    (out_dir / SRT_META).write_text(json.dumps({"speech_start": speech_start}), encoding="utf-8")


def shift_srt(path: Path, seconds: float) -> None:
    """Move every subtitle in ``path`` by ``seconds`` (never before 0:00)."""
    def move(t: srt.timedelta) -> srt.timedelta:
        return srt.timedelta(milliseconds=max(0, round((t.total_seconds() + seconds) * 1000)))

    subs = list(srt.parse(path.read_text(encoding="utf-8-sig")))
    for sub in subs:
        sub.start, sub.end = move(sub.start), move(sub.end)
    path.write_text(srt.compose(subs, reindex=False), encoding="utf-8")


def shift_words(path: Path, seconds: float) -> None:
    """Move the word timings saved next to an SRT by ``seconds`` (missing times stay missing)."""
    def move(t: float | None) -> float | None:
        return None if t is None else max(0.0, round(t + seconds, 3))

    words = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps([[w, move(s), move(e)] for w, s, e in words]), encoding="utf-8")


def match_srt_to_padding(out_dir: Path, local_out: Path, srt_name: str, words_name: str,
                         padding: pad_audio.Padding) -> float:
    """Move a reused SRT (and its word timings) to where the narration's first word now
    starts, when that moved: other gaps, another take with more or less room tone, or an
    SRT from before the padding (transcribed from the unpadded take, so it moves by the
    quiet added). Works on the local copies in ``local_out`` and saves them back to
    ``out_dir``, keeping the original SRT once as ``.bak``. Returns the seconds moved."""
    recorded = srt_speech_start(out_dir)
    shift = padding.added_start if recorded is None else padding.speech_start - recorded
    if abs(shift) <= 0.0005:
        return 0.0
    print(f"Moving the subtitles {shift:+.3f} s to match the narration's quiet start", flush=True)
    existing = out_dir / srt_name
    backup = existing.with_name(existing.name + ".bak")
    if not backup.exists():
        shutil.copyfile(existing, backup)
    shift_srt(local_out / srt_name, shift)
    shutil.copyfile(local_out / srt_name, existing)
    if (local_out / words_name).is_file():
        shift_words(local_out / words_name, shift)
        shutil.copyfile(local_out / words_name, out_dir / words_name)
    save_srt_speech_start(out_dir, padding.speech_start)
    return shift


MIX_META = ".narration_mix.json"


def speaking_rate(srt_path: Path, script_path: Path | None = None) -> tuple[int, float] | None:
    """(words, seconds) of the narration: the script's words if there is one, else the subtitles',
    over the time from the first subtitle to the end of the last. The quiet added at the start and
    end is outside that span, so this is the voice's own rate, the figure a script writer plans
    the length with. None without subtitles."""
    cues = list(srt.parse(srt_path.read_text(encoding="utf-8-sig")))
    if not cues:
        return None
    if script_path is not None and script_path.is_file():
        text = script_path.read_text(encoding="utf-8-sig")
    else:
        text = " ".join(cue.content for cue in cues)
    seconds = (cues[-1].end - cues[0].start).total_seconds()
    return len(text.split()), seconds


def report_speaking_rate(srt_path: Path, script_path: Path | None = None) -> None:
    rate = speaking_rate(srt_path, script_path)
    if rate is None or rate[1] <= 0:
        return
    words, seconds = rate
    source = "script" if script_path is not None and script_path.is_file() else "subtitles"
    minutes, rest = divmod(round(seconds), 60)
    print(f"Speaking rate: {words:,} words ({source}) in {minutes}:{rest:02d} of narration, "
          f"{words / seconds * 60:.0f} words a minute", flush=True)


def mixed_narration(
    narration: Path, music_src: Path, work_in: Path, level: float, fade: float,
    narration_lufs: float | None, true_peak: float, offset: float = 0.0, fade_in: float = 0.0,
) -> Path:
    """``narration`` with the background music mixed under it, reused within the
    session while the narration, the music and the settings are unchanged. (The mix
    is large, so it is kept on local disk only; making it takes about a minute.)"""
    def stamp(p: Path) -> dict:
        st = p.stat()
        return {"name": p.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns}

    key = {"narration": stamp(narration), "music": stamp(music_src), "level": level, "fade": fade,
           "narration_lufs": narration_lufs, "true_peak": true_peak, "offset": offset, "fade_in": fade_in}
    out, meta = work_in / f"{narration.stem.removesuffix(normalize_audio.SUFFIX)}_mix.wav", work_in / MIX_META
    try:
        if out.is_file() and json.loads(meta.read_text(encoding="utf-8")) == key:
            print(f"Reusing background-music mix {out} (nothing changed)", flush=True)
            return out
    except (OSError, ValueError):
        pass
    meta.unlink(missing_ok=True)
    print(f"Mixing {music_src.name} under the narration", flush=True)
    music = copy_in(music_src, work_in)
    background_music.mix(narration, music, out, level, fade, narration_lufs, true_peak, offset, fade_in)
    meta.write_text(json.dumps(key), encoding="utf-8")
    return out


def copy_clips(srcs: list[Path], dst_dir: Path, workers: int = 16) -> list[Path]:
    """Copy clips to ``dst_dir`` in parallel, keeping names and modification times.
    Files already there with the same size and time are skipped; others are removed."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    wanted = {s.name for s in srcs}
    for stale in dst_dir.iterdir():
        if stale.name not in wanted:
            stale.unlink()

    def copy(src: Path) -> int:
        dst = dst_dir / src.name
        st = src.stat()
        if dst.exists():
            dt = dst.stat()
            if dt.st_size == st.st_size and dt.st_mtime_ns == st.st_mtime_ns:
                return st.st_size
        shutil.copy2(src, dst)
        return st.st_size

    total = sum(s.stat().st_size for s in srcs)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool, \
            tqdm(total=total, desc="Copying clips", unit="B", unit_scale=True, unit_divisor=1024) as bar:
        for size in pool.map(copy, srcs):
            bar.update(size)
    took = time.monotonic() - start
    print(f"Clips ready locally: {total / 1e9:.1f} GB in {took:.0f}s ({total / 1e6 / max(took, 1e-6):.0f} MB/s)",
          flush=True)
    return [dst_dir / s.name for s in srcs]


SETTINGS_FILE = "subgen.json"
# What a project or channel keeps in its settings file: how its videos look and sound, and where its
# files are. How the job runs (--srt-only, --work, the GPU route...) stays on the command line.
PROJECT_OPTIONS = (
    "format", "position", "sentences", "tint", "tint-opacity",
    "music", "no-music", "music-level", "music-fade", "music-fade-in", "music-offset",
    "start-gap", "end-gap", "lufs", "true-peak", "no-normalize",
    "no-retime", "retime-lead", "retime-tail",
    "audio", "clips", "script", "output",
)


def find_project_settings(root: Path) -> Path | None:
    """The settings file of a project: in its folder, or else in the folder above (one file for a
    channel whose videos each have a folder of their own)."""
    for folder in (root, root.parent):
        path = folder / SETTINGS_FILE
        if path.is_file():
            return path
    return None


def project_settings_argv(path: Path, parser: argparse.ArgumentParser) -> list[str]:
    """A settings file as command-line options, e.g. {"position": "bottom", "no-music": true} gives
    ["--position", "bottom", "--no-music"]. Options typed on the command line come after these, so
    they win."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must hold one JSON object, e.g. {{\"position\": \"bottom\"}}.")
    actions = {flag: action for action in parser._actions for flag in action.option_strings}
    argv: list[str] = []
    for name, value in data.items():
        if name not in PROJECT_OPTIONS:
            raise SystemExit(f"{path}: unknown setting {name!r}. Settings: {', '.join(PROJECT_OPTIONS)}.")
        flag = f"--{name}"
        if actions[flag].nargs == 0:  # a switch such as --no-music
            if not isinstance(value, bool):
                raise SystemExit(f"{path}: {name} takes true or false, not {value!r}.")
            if value:
                argv.append(flag)
        elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
            argv += [flag, str(value)]
        else:
            raise SystemExit(f"{path}: {name} takes a number or text, not {value!r}.")
    return argv


def project_settings_from_args(argv: list[str]) -> dict:
    """The settings file that holds the project options of a command line, leaving out those at
    their default (the web UI saves its form this way)."""
    parser = build_parser()
    args, _ = parser.parse_known_args(argv)
    defaults = {action.dest: parser.get_default(action.dest) for action in parser._actions}
    actions = {flag: action for action in parser._actions for flag in action.option_strings}
    settings: dict = {}
    for name in PROJECT_OPTIONS:
        dest = actions[f"--{name}"].dest
        value = getattr(args, dest)
        if value == defaults[dest]:
            continue
        if name == "tint":
            value = "#{:02X}{:02X}{:02X}".format(*value)
        settings[name] = value
    return settings


def apply_project_settings(argv: list[str], parser: argparse.ArgumentParser) -> list[str]:
    """argv with the project's settings file put in front, unless --no-project-settings."""
    args, _ = parser.parse_known_args(argv)
    if args.no_project_settings:
        return argv
    root = args.root or default_root()
    path = find_project_settings(root) if root is not None and root.is_dir() else None
    if path is None:
        return argv
    settings = project_settings_argv(path, parser)
    # The file's flags come first, so the command line wins: --normalize and --retime undo the file's
    # no-normalize and no-retime, and a --music typed for this run undoes its no-music.
    if "--no-music" in settings and any(a == "--music" or a.startswith("--music=") for a in argv):
        settings.remove("--no-music")
    print(f"Settings from {path}: {' '.join(settings) or '(none)'}", flush=True)
    return settings + argv


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, help=(
        f"Project folder. Defaults to {DEFAULT_ROOT} on Colab, or the current folder "
        "if it contains narration.wav."))
    ap.add_argument("--audio", default="narration.wav", help="Narration file name inside --root.")
    ap.add_argument("--clips", default="clips", help="Clips folder name inside --root.")
    ap.add_argument("--script", default="script.txt", help="Optional script file name inside --root.")
    ap.add_argument("--output", default="output", help="Output folder name inside --root.")
    ap.add_argument("--work", type=Path, help=(
        "Working folder for intermediate files and caches. Defaults to /content/subgen-work on "
        "Colab, or a per-project folder under %%LOCALAPPDATA%%\\SubGen\\work (~/.cache/SubGen/work)."))
    ap.add_argument("--encoder", choices=srt2mp4.ENCODERS, default="auto", help="Video encoder (auto = best available).")
    clips = ap.add_mutually_exclusive_group()
    clips.add_argument(
        "--stream-clips", action="store_true",
        help="Read clips in place during the encode (the default away from Colab).",
    )
    clips.add_argument(
        "--copy-clips", action="store_true",
        help="Copy clips to the working folder first, 16 at a time (the default on Colab, where Drive "
             "reads are slow; useful locally for a Google Drive for desktop folder that isn't offline).",
    )
    ap.add_argument(
        "--benchmark", action="store_true",
        help="Time each video route and the Drive read speed on ~40 s of your clips (a few minutes), then stop.",
    )
    ap.add_argument(
        "--check-routes", action="store_true",
        help="Only check which video route works on this machine (about a minute), then stop.",
    )
    ap.add_argument(
        "--cpu-filters", action="store_true",
        help="Skip the GPU filter routes (crop/scale/overlay on the CPU; slower, GPU still decodes/encodes).",
    )
    ap.add_argument("--no-normalize", action="store_true", help="Skip loudness normalization of the narration.")
    ap.add_argument("--normalize", dest="no_normalize", action="store_false", default=argparse.SUPPRESS,
                    help="Normalize the narration (the default): overrides no-normalize in subgen.json.")
    ap.add_argument(
        "--music", default="528Hz_ambient.m4a",
        help="Background music file name inside --root, used if it exists (default 528Hz_ambient.m4a).",
    )
    ap.add_argument("--no-music", action="store_true",
                    help="Don't add background music. A --music on the command line overrides it in subgen.json.")
    ap.add_argument(
        "--music-level", type=float, default=background_music.DEFAULT_LEVEL,
        help=f"Music loudness relative to the narration in LU (default {background_music.DEFAULT_LEVEL:g}; "
             "about -18 to -25 suits music under voice-over).",
    )
    ap.add_argument(
        "--music-fade", type=float, default=None,
        help=f"Music fade-out at the end, in seconds (default {background_music.DEFAULT_FADE:g}, "
             f"or {background_music.SHORTS_FADE:g} for Shorts).",
    )
    ap.add_argument(
        "--music-fade-in", type=float, default=None,
        help=f"Music fade-in at the start, in seconds (default 0, or {background_music.SHORTS_FADE_IN:g} "
             "for Shorts; the track has its own fade-in when it starts from the beginning).",
    )
    ap.add_argument(
        "--music-offset", type=float, default=None,
        help=f"Start the music this many seconds into the file (default 0, or "
             f"{background_music.SHORTS_OFFSET:g} for Shorts).",
    )
    ap.add_argument(
        "--tint", type=srt2mp4.parse_color, default=srt2mp4.VIDEO_STYLE.tint,
        help="Colour washed over the clips behind the text to darken them (default #1E1248, deep indigo).",
    )
    ap.add_argument(
        "--tint-opacity", type=float, default=None,
        help=f"Strength of the tint, 0-1 (default {srt2mp4.VIDEO_STYLE.tint_opacity:g}, or "
             f"{srt2mp4.SHORTS_TINT_OPACITY:g} for Shorts; 0 turns it off).",
    )
    ap.add_argument(
        "--format", dest="fmt", choices=srt2mp4.FORMATS, default="auto",
        help="landscape (1920x1080), shorts (1080x1920 portrait for YouTube Shorts), or auto "
             "(default): portrait clips make a Short, landscape clips a regular video.",
    )
    ap.add_argument(
        "--position", choices=srt2mp4.POSITIONS, default="center",
        help="Where landscape subtitles go: center (default, dead centre) or bottom (near the bottom "
             "like regular captions, with long sentences split into timed parts of up to two lines). "
             "Shorts always use their own layout.",
    )
    ap.add_argument(
        "--sentences", action="store_true",
        help="Show whole sentences instead of splitting them (Shorts phrases, or --position bottom parts).",
    )
    ap.add_argument(
        "--no-retime", action="store_true",
        help="Keep subtitle times as they are. By default they are snapped to the speech, "
             "including a reused SRT (the original is kept once as narration.srt.bak).",
    )
    ap.add_argument("--retime", dest="no_retime", action="store_false", default=argparse.SUPPRESS,
                    help="Snap subtitle times to the speech (the default): overrides no-retime in subgen.json.")
    ap.add_argument("--retime-lead", type=float, default=retime.LEAD,
                    help=f"Seconds a subtitle appears before its speech (default {retime.LEAD:g}).")
    ap.add_argument("--retime-tail", type=float, default=retime.TAIL,
                    help=f"Seconds a subtitle stays after its speech (default {retime.TAIL:g}).")
    ap.add_argument(
        "--start-gap", type=float, default=pad_audio.START_GAP,
        help=f"Seconds of quiet before the first word (default {pad_audio.START_GAP:g}). Quiet the recording "
             "already has counts; 0 adds none.",
    )
    ap.add_argument(
        "--end-gap", type=float, default=pad_audio.END_GAP,
        help=f"Seconds of quiet after the last word, before the video ends (default {pad_audio.END_GAP:g}). "
             "Quiet the recording already has counts; 0 adds none.",
    )
    ap.add_argument(
        "--lufs", type=float, default=normalize_audio.TARGET_I,
        help=f"Narration loudness target in LUFS (default {normalize_audio.TARGET_I:g}, YouTube's reference).",
    )
    ap.add_argument(
        "--true-peak", type=float, default=normalize_audio.TARGET_TP,
        help=f"Narration true-peak ceiling in dBTP (default {normalize_audio.TARGET_TP:g}).",
    )
    ap.add_argument(
        "--review", action="store_true",
        help="Make a review copy, output/<narration>_review.mp4, with each clip's name (clip0037) in the "
             "corner while it is on screen: note the bad ones and type their names into the runner's "
             "\"Make these again\".",
    )
    ap.add_argument(
        "--no-project-settings", action="store_true",
        help=f"Ignore the project's {SETTINGS_FILE} (looked for in --root, then the folder above it).",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--srt-only", action="store_true", help="Only write the SRT; skip the video.")
    mode.add_argument("--reuse-srt", action="store_true", help="Skip transcription and render the existing output SRT.")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = apply_project_settings(list(sys.argv[1:] if argv is None else argv), parser)
    args, subgen_args = parser.parse_known_args(argv)
    started = time.monotonic()

    root = args.root or default_root()
    if root is None:
        raise SystemExit(
            "Which project folder? Pass --root FOLDER (holding narration.wav, clips/ and output/), "
            "or run this from inside that folder."
        )
    if not root.is_dir():
        hint = (" On Colab, mount Drive first (from google.colab import drive; "
                "drive.mount('/content/drive')) and create MyDrive/subgen.") if on_colab() else ""
        raise SystemExit(f"{root} not found.{hint}")
    audio_src = root / args.audio
    if not audio_src.is_file():
        raise SystemExit(f"Narration not found: {audio_src}")
    clips_src = srt2mp4.find_clips(root / args.clips) if not args.srt_only else []
    script_src = root / args.script
    out_dir = root / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    srt_name = f"{audio_src.stem}.srt"
    mp4_name = f"{audio_src.stem}_review.mp4" if args.review else f"{audio_src.stem}.mp4"
    words_name, phrases_name = f"{audio_src.stem}.words.json", f"{audio_src.stem}_phrases.srt"
    bottom_name = f"{audio_src.stem}_bottom.srt"

    work = args.work or default_work_dir(root)
    work.mkdir(parents=True, exist_ok=True)
    if not on_colab():
        print(f"Working folder: {work}", flush=True)
    if work.exists():
        # Keep input/clips and the normalized narration so the next run can reuse them.
        for old in (work / "input").glob("script*"):
            old.unlink()
    local_out = work / "output"
    local_out.mkdir(parents=True, exist_ok=True)

    start_gap, end_gap = max(0.0, args.start_gap), max(0.0, args.end_gap)
    padding = pad_audio.Padding(0.0, 0.0, 0.0)  # what padding did to the narration
    if args.benchmark or args.check_routes or args.no_normalize:
        print(f"Copying narration from {root} to {work}", flush=True)
        audio = copy_in(audio_src, work / "input")
        if args.no_normalize and not (args.benchmark or args.check_routes):
            audio, padding = padded_narration(audio, work / "input", start_gap, end_gap)
    else:
        audio = normalized_narration(audio_src, out_dir, work / "input", args.lufs, args.true_peak,
                                     start_gap, end_gap)
        padding = recorded_padding(work / "input")
    if args.benchmark:
        srt2mp4.benchmark_routes(
            clips_src, audio, work, probe_cache=out_dir / ".clip_info_cache.json",
        )
        return 0
    if args.check_routes:
        srt2mp4.render_clip_video(
            [], audio, local_out / "route_check.mp4", clips_src, encoder=args.encoder,
            work=work / "route_check", probe_cache=out_dir / ".clip_info_cache.json",
            cpu_filters=args.cpu_filters, check_only=True, fmt=args.fmt,
        )
        return 0
    copy = args.copy_clips or (on_colab() and not args.stream_clips)
    clips = copy_clips(clips_src, work / "input" / "clips") if clips_src and copy else clips_src
    srt_path = local_out / srt_name
    mp4_path = local_out / mp4_name

    if args.reuse_srt:
        existing = out_dir / srt_name
        if not existing.is_file():
            raise SystemExit(f"--reuse-srt: {existing} does not exist yet.")
        shutil.copyfile(existing, srt_path)
        print(f"Reusing {existing}", flush=True)
        (local_out / words_name).unlink(missing_ok=True)
        if (out_dir / words_name).is_file():  # word timings from the original transcription
            shutil.copyfile(out_dir / words_name, local_out / words_name)
        match_srt_to_padding(out_dir, local_out, srt_name, words_name, padding)
        if not args.no_retime:
            backup = existing.with_name(existing.name + ".bak")
            if not backup.exists():
                shutil.copyfile(existing, backup)
            print("Snapping subtitle times to the speech", flush=True)
            retime.retime_srt(audio, srt_path, lead=args.retime_lead, tail=args.retime_tail)
            shutil.copyfile(srt_path, existing)
            print(f"Saved {existing} (original kept as {backup.name})", flush=True)
    else:
        import subgen  # imported here so --reuse-srt doesn't load torch/WhisperX

        cmd = [str(audio), "-o", str(srt_path), *subgen_args,
               "--retime-lead", str(args.retime_lead), "--retime-tail", str(args.retime_tail)]
        if args.no_retime:
            cmd.append("--no-retime")
        if script_src.is_file():
            print(f"Using script {script_src}", flush=True)
            cmd += ["--script", str(copy_in(script_src, work / "input"))]
        subgen.main(cmd)
        subgen.free_torch_memory()
        shutil.copyfile(srt_path, out_dir / srt_name)
        save_srt_speech_start(out_dir, padding.speech_start)
        print(f"Saved {out_dir / srt_name}", flush=True)
        report_speaking_rate(srt_path, script_src)
        if (local_out / words_name).is_file():
            shutil.copyfile(local_out / words_name, out_dir / words_name)

    if not args.srt_only:
        short = args.fmt == "shorts" or (
            args.fmt == "auto" and srt2mp4.clips_are_portrait(clips, out_dir / ".clip_info_cache.json"))

        def pick(value: float | None, landscape: float, shorts: float) -> float:
            return value if value is not None else (shorts if short else landscape)

        # The music goes only into the video; transcription above used the clean narration.
        video_audio = audio
        # A Shorts project in its own folder can share the main folder's music.
        music_src = next((m for m in music_candidates(root, args.music) if m.is_file()),
                         root / args.music)
        if args.no_music:
            pass
        elif music_src.is_file():
            video_audio = mixed_narration(
                audio, music_src, work / "input", args.music_level,
                pick(args.music_fade, background_music.DEFAULT_FADE, background_music.SHORTS_FADE),
                None if args.no_normalize else args.lufs, args.true_peak,
                offset=pick(args.music_offset, 0.0, background_music.SHORTS_OFFSET),
                fade_in=pick(args.music_fade_in, 0.0, background_music.SHORTS_FADE_IN),
            )
        else:
            print(f"No background music ({music_src} not found)", flush=True)
        style = replace(srt2mp4.VIDEO_STYLE, tint=args.tint, tint_opacity=pick(
            args.tint_opacity, srt2mp4.VIDEO_STYLE.tint_opacity, srt2mp4.SHORTS_TINT_OPACITY))
        if short:
            style = srt2mp4.shorts_style(style)
        video_srt = srt_path
        bottom = not short and args.position == "bottom"
        if short and not args.sentences:
            # Shorts: a few words at a time, bigger, at the bottom. The sentence SRT stays as it is
            # (it is the one to upload as YouTube captions).
            video_srt = local_out / phrases_name
            phrases.phrase_srt(audio, srt_path, video_srt, local_out / words_name)
            shutil.copyfile(video_srt, out_dir / phrases_name)
            print(f"Saved {out_dir / phrases_name}", flush=True)
            style = srt2mp4.shorts_phrase_style(style)
        elif bottom and not args.sentences:
            # Landscape captions at the bottom: long sentences cut into timed parts of up to two lines.
            video_srt = local_out / bottom_name
            phrases.phrase_srt(audio, srt_path, video_srt, local_out / words_name, bottom=True)
            shutil.copyfile(video_srt, out_dir / bottom_name)
            print(f"Saved {out_dir / bottom_name}", flush=True)
        if bottom:
            style = srt2mp4.bottom_style(style)
        srt2mp4.render_video(
            srt2mp4.parse_srt(video_srt), video_audio, mp4_path, encoder=args.encoder, background_clips=clips,
            probe_cache=out_dir / ".clip_info_cache.json", cpu_filters=args.cpu_filters,
            style=style,
            fmt=args.fmt,
            review=args.review,
        )
        print(f"Copying video to {out_dir / mp4_name}", flush=True)
        shutil.copyfile(mp4_path, out_dir / mp4_name)
        size_mb = mp4_path.stat().st_size / 1e6
        mp4_path.unlink()  # the copy in output/ is the one to keep; don't hold gigabytes twice
        print(f"Saved {out_dir / mp4_name} ({size_mb:.0f} MB)", flush=True)

    print(f"Done in {time.monotonic() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
