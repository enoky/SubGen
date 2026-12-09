"""NiceGUI front end for drive_pipeline.

The form builds a ``drive_pipeline`` command line and runs it as a subprocess, so
the CLI stays the single source of truth (and Stop really stops it, freeing the
GPU). Its output streams into the log; tqdm bars drive the progress bar.

Local:   RUN_drive_pipeline_ui.bat   (or: uv run python drive_pipeline_ui.py)
Colab:   see the "Web UI (NiceGUI + cloudflared)" cell in SubGen_Colab.ipynb

Options:
    --host 0.0.0.0        listen on all interfaces (default 127.0.0.1)
    --port 8080           port (default 8080)
    --no-browser          don't open a browser tab
    --password SECRET     require a password (or set SUBGEN_UI_PASSWORD). Always use
                          one behind a public tunnel: anyone with the link could run
                          jobs and download your files.
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from nicegui import app, ui

import drive_pipeline

HERE = Path(__file__).resolve().parent
ENCODERS = ("auto", "h264_nvenc", "hevc_nvenc", "libx264")
FORMATS = ("auto", "landscape", "shorts")
MODELS = ("large-v3", "large-v3-turbo", "medium.en", "small.en")
MODES = {
    "full": "Subtitles + video",
    "srt_only": "Subtitles only",
    "reuse_srt": "Re-render video from existing SRT",
    "check_routes": "Check video routes (~1 min)",
    "benchmark": "Benchmark routes",
}
PERCENT = re.compile(r"(?:^|\s|:)\s*(\d{1,3})%\|")

PASSWORD = os.environ.get("SUBGEN_UI_PASSWORD") or None


# ---------------------------------------------------------------- job runner


@dataclass
class Job:
    """One pipeline run, shared by every browser tab (only one runs at a time)."""

    cmd: list[str] = field(default_factory=list)
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=5000))
    seq: int = 0  # total lines ever appended (so clients can tell what's new)
    status_line: str = ""  # latest \r-updated line (tqdm bar)
    progress: float | None = None
    proc: subprocess.Popen | None = None
    started: float = 0.0
    finished: float | None = None
    returncode: int | None = None
    stopped: bool = False
    output_dir: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def running(self) -> bool:
        return self.proc is not None and self.returncode is None

    def _append(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)
            self.seq += 1

    def start(self, cmd: list[str], output_dir: Path) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        with self.lock:
            self.cmd, self.output_dir = cmd, output_dir
            self.lines.clear()
            self.seq, self.status_line, self.progress = 0, "", None
            self.started, self.finished, self.returncode = time.time(), None, None
            self.stopped = False
        self._append("$ " + shlex.join(cmd))
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, creationflags=flags, start_new_session=os.name != "nt",
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        """Read stdout in chunks; \\n ends a log line, \\r rewrites the status line."""
        assert self.proc and self.proc.stdout
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf = ""
        fd = self.proc.stdout.fileno()
        while chunk := os.read(fd, 4096):
            buf += decoder.decode(chunk)
            while True:
                i = min((p for p in (buf.find("\n"), buf.find("\r")) if p >= 0), default=-1)
                if i < 0 or (buf[i] == "\r" and i == len(buf) - 1):
                    break  # wait for more: a trailing \r may be the start of \r\n
                piece, sep, buf = buf[:i], buf[i], buf[i + 1:]
                if sep == "\r" and buf.startswith("\n"):  # Windows line ending
                    sep, buf = "\n", buf[1:]
                if sep == "\n":
                    if piece.strip():
                        self._append(piece)
                    self.status_line = ""
                elif piece.strip():
                    self.status_line = piece
                    if m := PERCENT.search(piece):
                        self.progress = min(int(m.group(1)), 100) / 100
        if buf.strip():
            self._append(buf)
        self.returncode = self.proc.wait()
        self.finished = time.time()
        self.status_line = ""
        took = self.finished - self.started
        self._append(f"[exit code {self.returncode} after {took:.0f}s]")

    def stop(self) -> None:
        if not self.running:
            return
        self.stopped = True
        self._append("[stopping...]")
        try:
            if os.name == "nt":  # kill the whole tree (ffmpeg children included)
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                               capture_output=True, check=False)
            else:
                os.killpg(self.proc.pid, 15)
        except (OSError, ProcessLookupError):
            self.proc.kill()


JOB = Job()


# ---------------------------------------------------------------- settings


DEFAULTS: dict = {
    "root": str(drive_pipeline.default_root() or ""),
    "mode": "full",
    "model": "large-v3",
    "extra": "",
    "fmt": "auto",
    "encoder": "auto",
    "position": "center",
    "sentences": False,
    "review": False,
    "clips_mode": "auto",
    "cpu_filters": False,
    "tint": "#1E1248",
    "tint_opacity": None,
    "normalize": True,
    "lufs": -14.0,
    "true_peak": -1.5,
    "start_gap": 1.0,
    "end_gap": 2.0,
    "music_on": True,
    "music": "528Hz_ambient.m4a",
    "music_level": -20.0,
    "music_fade": None,
    "music_fade_in": None,
    "music_offset": None,
    "retime": True,
    "retime_lead": None,
    "retime_tail": None,
    "audio": "narration.wav",
    "clips": "clips",
    "script": "script.txt",
    "output": "output",
    "work": "",
}


def _pipeline_defaults() -> None:
    """Take numeric defaults from drive_pipeline's parser so the form matches the CLI."""
    for action in drive_pipeline.build_parser()._actions:
        if action.dest in ("music_level", "lufs", "true_peak", "retime_lead", "retime_tail",
                           "start_gap", "end_gap") \
                and isinstance(action.default, (int, float)):
            DEFAULTS[action.dest] = float(action.default)


_pipeline_defaults()


def settings() -> dict:
    """Form values, remembered between sessions (in .nicegui/ next to this file)."""
    store = app.storage.general.setdefault("drive_pipeline", {})
    for k, v in DEFAULTS.items():
        store.setdefault(k, v)
    return store


# Project settings (subgen.json) by their option name, and the form field each one fills. The three
# switches named "no-..." are form switches that are on by default.
FORM_FIELDS = {
    "format": "fmt", "position": "position", "sentences": "sentences", "tint": "tint",
    "tint-opacity": "tint_opacity", "music": "music", "no-music": "music_on",
    "music-level": "music_level", "music-fade": "music_fade", "music-fade-in": "music_fade_in",
    "music-offset": "music_offset", "start-gap": "start_gap", "end-gap": "end_gap", "lufs": "lufs",
    "true-peak": "true_peak", "no-normalize": "normalize", "no-retime": "retime",
    "retime-lead": "retime_lead", "retime-tail": "retime_tail",
    "audio": "audio", "clips": "clips", "script": "script", "output": "output",
}
NEGATED = {"no-music", "no-normalize", "no-retime"}


def load_project_settings(s: dict) -> Path | None:
    """Fill the form from the project's subgen.json, if it has one: every field the file can set
    goes back to its default first, so the form shows exactly the project's settings."""
    if not s["root"].strip():
        return None
    root = Path(s["root"].strip()).expanduser()
    path = drive_pipeline.find_project_settings(root) if root.is_dir() else None
    if path is None:
        return None
    argv = drive_pipeline.project_settings_argv(path, drive_pipeline.build_parser())
    values = drive_pipeline.project_settings_from_args(argv)
    for name, key in FORM_FIELDS.items():
        s[key] = DEFAULTS[key]
    for name, value in values.items():
        key = FORM_FIELDS[name]
        s[key] = (not value) if name in NEGATED else value
    return path


def save_project_settings(s: dict) -> Path:
    """Write the form's project settings (those not at their default) to subgen.json in the project."""
    root = Path(s["root"].strip()).expanduser()
    if not s["root"].strip() or not root.is_dir():
        raise ValueError("Choose an existing project folder first.")
    values = drive_pipeline.project_settings_from_args(build_command(s)[4:])
    path = root / drive_pipeline.SETTINGS_FILE
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    return path


def build_command(s: dict) -> list[str]:
    # The form already holds the project's subgen.json (it is loaded when the folder is chosen),
    # so the file must not override what the form says.
    cmd = [sys.executable, "-u", "-m", "drive_pipeline", "--no-project-settings"]
    if s["root"].strip():
        cmd += ["--root", s["root"].strip()]
    for key, flag in (("audio", "--audio"), ("clips", "--clips"), ("script", "--script"),
                      ("output", "--output")):
        if s[key].strip() and s[key].strip() != DEFAULTS[key]:
            cmd += [flag, s[key].strip()]
    if s["work"].strip():
        cmd += ["--work", s["work"].strip()]

    mode = s["mode"]
    if mode == "srt_only":
        cmd.append("--srt-only")
    elif mode == "reuse_srt":
        cmd.append("--reuse-srt")
    elif mode == "check_routes":
        cmd.append("--check-routes")
    elif mode == "benchmark":
        cmd.append("--benchmark")

    if s["fmt"] != "auto":
        cmd += ["--format", s["fmt"]]
    if s["encoder"] != "auto":
        cmd += ["--encoder", s["encoder"]]
    if s["position"] != "center":
        cmd += ["--position", s["position"]]
    if s["sentences"]:
        cmd.append("--sentences")
    if s["review"] and mode in ("full", "reuse_srt"):
        cmd.append("--review")
    if s["clips_mode"] == "copy":
        cmd.append("--copy-clips")
    elif s["clips_mode"] == "stream":
        cmd.append("--stream-clips")
    if s["cpu_filters"]:
        cmd.append("--cpu-filters")
    if (s["tint"] or "").upper() != DEFAULTS["tint"].upper():
        cmd += ["--tint", s["tint"]]

    if not s["normalize"]:
        cmd.append("--no-normalize")
    if not s["music_on"]:
        cmd.append("--no-music")
    elif s["music"].strip() and s["music"].strip() != DEFAULTS["music"]:
        cmd += ["--music", s["music"].strip()]
    if not s["retime"]:
        cmd.append("--no-retime")

    for key, flag in (("tint_opacity", "--tint-opacity"), ("lufs", "--lufs"),
                      ("true_peak", "--true-peak"), ("music_level", "--music-level"),
                      ("music_fade", "--music-fade"), ("music_fade_in", "--music-fade-in"),
                      ("music_offset", "--music-offset"), ("retime_lead", "--retime-lead"),
                      ("retime_tail", "--retime-tail"), ("start_gap", "--start-gap"),
                      ("end_gap", "--end-gap")):
        v = s[key]
        if v is not None and v != DEFAULTS[key]:
            cmd += [flag, f"{float(v):g}"]

    # Anything drive_pipeline doesn't know goes on to subgen.
    if mode in ("full", "srt_only"):
        if s["model"] and s["model"] != "large-v3":
            cmd += ["--model", s["model"]]
        if s["extra"].strip():
            cmd += shlex.split(s["extra"], posix=os.name != "nt")
    return cmd


def project_check(root: str, s: dict) -> list[tuple[bool, str]]:
    """What the project folder has, for the status chips."""
    if not root.strip():
        return [(False, "no project folder")]
    r = Path(root.strip()).expanduser()
    if not r.is_dir():
        return [(False, "folder not found")]
    clips_dir = r / s["clips"]
    n_clips = len([p for p in clips_dir.glob("*") if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")]) \
        if clips_dir.is_dir() else 0
    music = next((m for m in drive_pipeline.music_candidates(r, s["music"]) if m.is_file()), None)
    return [
        ((r / s["audio"]).is_file(), s["audio"]),
        (n_clips > 0, f"{n_clips} clips"),
        ((r / s["script"]).is_file(), s["script"] + " (optional)"),
        (music is not None, "music (optional)"),
        ((r / s["output"] / f"{Path(s['audio']).stem}.srt").is_file(), "existing SRT"),
        (drive_pipeline.find_project_settings(r) is not None, f"{drive_pipeline.SETTINGS_FILE} (optional)"),
    ]


# ---------------------------------------------------------------- theme

INDIGO_DEEP = "#0F0B26"   # page background
INDIGO_CARD = "#1A1442"   # cards, header
INDIGO = "#3B2C8C"        # accents, borders
GOLD = "#E6B547"          # primary: buttons, switches, progress
GOLD_SOFT = "#F3D488"     # headings

THEME_CSS = f"""
body, .q-page, .q-layout {{ background: {INDIGO_DEEP} !important; }}
.q-card, .q-expansion-item {{ background: {INDIGO_CARD} !important; border: 1px solid {INDIGO}55; }}
.q-expansion-item {{ border-radius: 6px; }}
.q-header {{ background: linear-gradient(90deg, {INDIGO_CARD}, {INDIGO}) !important;
             border-bottom: 1px solid {GOLD}66; }}
.q-btn.bg-primary {{ color: {INDIGO_DEEP} !important; font-weight: 600; }}
.q-menu, .q-tooltip {{ background: {INDIGO_CARD} !important; border: 1px solid {INDIGO}; }}
.q-tooltip {{ color: {GOLD_SOFT}; }}
.gold-heading {{ color: {GOLD_SOFT}; letter-spacing: .02em; }}
.q-expansion-item .q-item__section--avatar .q-icon {{ color: {GOLD}; }}
.nicegui-code {{ background: {INDIGO_DEEP} !important; border: 1px solid {INDIGO}88; }}
.nicegui-code pre {{ background: transparent !important; white-space: pre-wrap; word-break: break-all; }}
.nicegui-log {{ background: #0A0820 !important; border: 1px solid {INDIGO}88; border-radius: 6px;
                color: #D9D3F5; padding: 6px 8px; }}
"""


def apply_theme() -> None:
    ui.dark_mode(True)
    ui.colors(primary=GOLD, secondary=INDIGO, accent=GOLD_SOFT, dark=INDIGO_DEEP,
              dark_page=INDIGO_DEEP, positive="#7FD1A0", negative="#F07A8A",
              warning=GOLD, info="#8C7CF0")
    ui.add_css(THEME_CSS)


# ---------------------------------------------------------------- pages


@ui.page("/login")
def login_page() -> None:
    apply_theme()
    def attempt() -> None:
        if PASSWORD and secrets.compare_digest(pw.value or "", PASSWORD):
            app.storage.user["authenticated"] = True
            ui.navigate.to("/")
        else:
            ui.notify("Wrong password", type="negative")

    with ui.card().classes("absolute-center w-80"):
        ui.label("SubGen").classes("text-h6 gold-heading")
        pw = ui.input("Password", password=True, password_toggle_button=True).classes("w-full") \
            .on("keydown.enter", attempt)
        ui.button("Log in", on_click=attempt).classes("w-full")


def _num(label: str, s: dict, key: str, *, step: float = 0.5, hint: str = "", auto: bool = False):
    n = ui.number(label, step=step, placeholder="auto" if auto else None).bind_value(s, key)
    n.props("dense clearable" if auto else "dense").classes("w-36")
    if hint:
        n.tooltip(hint)
    return n


@ui.page("/")
def main_page() -> None:
    if PASSWORD and not app.storage.user.get("authenticated"):
        ui.navigate.to("/login")
        return

    s = settings()
    ui.page_title("SubGen · Drive pipeline")
    apply_theme()

    with ui.header().classes("items-center justify-between py-2"):
        ui.label("SubGen · Drive pipeline").classes("text-h6 gold-heading")
        where = "Colab" if drive_pipeline.on_colab() else "local"
        ui.label(where).classes("text-caption opacity-80")

    with ui.row().classes("w-full no-wrap items-start gap-4"):
        # ------------------------------------------------ left: form
        with ui.column().classes("w-[460px] shrink-0 gap-2"):
            with ui.card().classes("w-full"):
                ui.label("Project").classes("text-subtitle1 text-weight-medium gold-heading")
                root_in = ui.input(
                    "Project folder",
                    placeholder=drive_pipeline.DEFAULT_ROOT.as_posix() if drive_pipeline.on_colab()
                    else r"e.g. G:\My Drive\subgen",
                ).bind_value(s, "root").props("dense clearable").classes("w-full")
                root_in.tooltip("Holds narration.wav, clips/ and output/")
                chips = ui.row().classes("gap-1")

                def refresh_chips() -> None:
                    chips.clear()
                    with chips:
                        for ok, text in project_check(s["root"], s):
                            ui.chip(text, icon="check" if ok else "close",
                                    color="positive" if ok else "grey-6").props("dense outline")

                def project_chosen() -> None:
                    try:
                        loaded = load_project_settings(s)
                    except SystemExit as error:  # an unreadable subgen.json
                        ui.notify(str(error), type="negative", multi_line=True)
                        loaded = None
                    if loaded is not None:
                        ui.notify(f"Settings loaded from {loaded}")
                    refresh_chips()

                def save_settings() -> None:
                    try:
                        path = save_project_settings(s)
                    except (ValueError, OSError) as error:
                        ui.notify(str(error), type="negative")
                        return
                    ui.notify(f"Saved {path}")
                    refresh_chips()

                root_in.on("blur", project_chosen)
                root_in.on("keydown.enter", project_chosen)
                refresh_chips()
                ui.button("Save as project settings", icon="save", on_click=save_settings) \
                    .props("flat dense").tooltip(
                        f"Writes the video and audio options that differ from the defaults to "
                        f"{drive_pipeline.SETTINGS_FILE} in the project folder; choosing the folder loads them again")
                ui.select(MODES, label="What to run").bind_value(s, "mode").props("dense").classes("w-full")

            with ui.expansion("Transcription", icon="record_voice_over", value=True) \
                    .classes("w-full").props("dense header-class=text-weight-medium"):
                ui.select(list(MODELS), label="Whisper model", new_value_mode="add-unique") \
                    .bind_value(s, "model").props("dense").classes("w-full")
                ui.input("Extra subgen options", placeholder="e.g. --batch-size 8") \
                    .bind_value(s, "extra").props("dense").classes("w-full")
                with ui.row().classes("items-center gap-3"):
                    ui.switch("Snap subtitle times to speech").bind_value(s, "retime")
                with ui.row().classes("gap-3").bind_visibility_from(s, "retime"):
                    _num("Lead (s)", s, "retime_lead", step=0.05, hint="Shown before the speech")
                    _num("Tail (s)", s, "retime_tail", step=0.05, hint="Kept after the speech")

            with ui.expansion("Video", icon="movie").classes("w-full").props("dense"):
                with ui.row().classes("gap-3"):
                    ui.select(list(FORMATS), label="Format").bind_value(s, "fmt").props("dense").classes("w-36")
                    ui.select(list(ENCODERS), label="Encoder").bind_value(s, "encoder").props("dense") \
                        .classes("w-36")
                ui.select({"center": "Centre", "bottom": "Bottom (split long sentences)"},
                          label="Subtitle position (landscape)").bind_value(s, "position")                     .props("dense").classes("w-full")                     .tooltip("Shorts always put short phrases near the bottom")
                ui.switch("Whole sentences (don't split into phrases / parts)").bind_value(s, "sentences")
                ui.switch("Review copy: clip names in the corner").bind_value(s, "review").tooltip(
                    "Writes output/narration_review.mp4 with each clip's name (clip0037) while it is on screen, "
                    "to type into the runner's \"Make these again\"")
                ui.toggle({"auto": "Auto", "copy": "Copy clips first", "stream": "Stream clips"}) \
                    .bind_value(s, "clips_mode").props("dense no-caps")
                ui.switch("CPU filters (skip GPU crop/scale/overlay)").bind_value(s, "cpu_filters")
                with ui.row().classes("items-center gap-3"):
                    ui.color_input("Tint", preview=True).bind_value(s, "tint").props("dense").classes("w-36")
                    _num("Tint opacity", s, "tint_opacity", step=0.05, auto=True,
                         hint="0-1; empty = 0.45 landscape, 0 for Shorts")

            with ui.expansion("Audio", icon="graphic_eq").classes("w-full").props("dense"):
                ui.switch("Loudness-normalize narration").bind_value(s, "normalize")
                with ui.row().classes("gap-3").bind_visibility_from(s, "normalize"):
                    _num("LUFS", s, "lufs", step=0.5)
                    _num("True peak (dBTP)", s, "true_peak", step=0.1)
                with ui.row().classes("gap-3"):
                    _num("Quiet at start (s)", s, "start_gap", step=0.5,
                         hint="Quiet before the first word; quiet already in the recording counts")
                    _num("Quiet at end (s)", s, "end_gap", step=0.5,
                         hint="Quiet after the last word before the video ends")
                ui.switch("Background music").bind_value(s, "music_on")
                with ui.column().classes("w-full gap-1").bind_visibility_from(s, "music_on"):
                    ui.input("Music file").bind_value(s, "music").props("dense").classes("w-full")
                    with ui.row().classes("gap-3"):
                        _num("Level (LU)", s, "music_level", step=1, hint="Relative to narration")
                        _num("Offset (s)", s, "music_offset", step=1, auto=True)
                    with ui.row().classes("gap-3"):
                        _num("Fade in (s)", s, "music_fade_in", step=0.5, auto=True)
                        _num("Fade out (s)", s, "music_fade", step=0.5, auto=True)

            with ui.expansion("Advanced", icon="tune").classes("w-full").props("dense"):
                with ui.row().classes("gap-3"):
                    for key, label in (("audio", "Narration file"), ("clips", "Clips folder"),
                                       ("script", "Script file"), ("output", "Output folder")):
                        ui.input(label).bind_value(s, key).props("dense").classes("w-48")
                ui.input("Working folder", placeholder="auto").bind_value(s, "work") \
                    .props("dense clearable").classes("w-full")

                def reset() -> None:
                    s.update(DEFAULTS)
                    refresh_chips()
                    ui.notify("Settings reset")

                ui.button("Reset to defaults", icon="restart_alt", on_click=reset).props("flat dense")

        # ------------------------------------------------ right: run + log + outputs
        with ui.column().classes("grow min-w-0 gap-2"):
            with ui.card().classes("w-full"):
                cmd_label = ui.code("", language="bash").classes("w-full text-xs")
                with ui.row().classes("items-center gap-2 w-full"):
                    run_btn = ui.button("Run", icon="play_arrow")
                    stop_btn = ui.button("Stop", icon="stop", color="negative").props("outline")
                    state = ui.label("").classes("text-caption ml-2")
                progress = ui.linear_progress(value=0, show_value=False).props("instant-feedback")
                status = ui.label("").classes("text-caption font-mono whitespace-pre truncate w-full")

            log = ui.log(max_lines=5000).classes("w-full h-[420px] text-xs")

            with ui.card().classes("w-full"):
                with ui.row().classes("items-center justify-between w-full"):
                    ui.label("Output").classes("text-subtitle1 text-weight-medium gold-heading")
                    refresh_btn = ui.button(icon="refresh").props("flat dense round")
                outputs = ui.column().classes("w-full gap-1")

    def out_dir() -> Path | None:
        root = s["root"].strip() or str(drive_pipeline.default_root() or "")
        return Path(root).expanduser() / s["output"] if root else None

    def refresh_outputs() -> None:
        outputs.clear()
        d = out_dir()
        files = sorted((p for p in d.iterdir() if p.is_file() and not p.name.startswith(".")),
                       key=lambda p: p.stat().st_mtime, reverse=True) if d and d.is_dir() else []
        with outputs:
            if not files:
                ui.label("Nothing yet").classes("text-caption opacity-60")
            for p in files:
                with ui.row().classes("items-center gap-2 w-full no-wrap"):
                    ui.icon("movie" if p.suffix == ".mp4" else "description").classes("opacity-70")
                    ui.label(p.name).classes("grow truncate")
                    ui.label(f"{p.stat().st_size / 1e6:,.1f} MB").classes("text-caption opacity-70")
                    ui.button(icon="download", on_click=lambda p=p: ui.download.file(p)) \
                        .props("flat dense round").tooltip("Download")

    refresh_btn.on_click(refresh_outputs)

    def start() -> None:
        if JOB.running:
            ui.notify("A job is already running", type="warning")
            return
        d = out_dir()
        if d is None:
            ui.notify("Set the project folder first", type="warning")
            return
        JOB.start(build_command(s), d)
        seen[0] = 0
        log.clear()

    run_btn.on_click(start)
    stop_btn.on_click(JOB.stop)

    # Per-tab view of the shared job: push new lines and refresh the controls.
    seen = [0]
    was_running = [JOB.running]
    shown: dict = {}

    def show(key: str, value, apply) -> None:
        """Send a UI update only when the value changed (the timer runs 3x a second)."""
        if shown.get(key, object()) != value:
            shown[key] = value
            apply(value)

    def tick() -> None:
        cmd = JOB.cmd if JOB.running else build_command(s)
        show("cmd", "python " + shlex.join(cmd[2:]), cmd_label.set_content)
        with JOB.lock:
            if JOB.seq < seen[0]:  # a new job started in another tab
                log.clear()
                seen[0] = 0
            new = JOB.seq - seen[0]
            fresh = list(JOB.lines)[-new:] if new > 0 else []
            seen[0] = JOB.seq
        for line in fresh[-500:]:
            log.push(line)
        running = JOB.running
        show("running", running, lambda r: (run_btn.set_enabled(not r), stop_btn.set_enabled(r),
                                            progress.set_visibility(r)))
        show("status", JOB.status_line, status.set_text)
        show("progress", JOB.progress, lambda p: (
            progress.set_value(p or 0),
            progress.props("indeterminate") if p is None else progress.props(remove="indeterminate")))
        if running:
            text = f"Running · {time.time() - JOB.started:.0f}s"
        elif JOB.returncode is not None:
            text = "Done" if JOB.returncode == 0 else "Stopped" if JOB.stopped \
                else f"Failed (exit {JOB.returncode})"
        else:
            text = "Idle"
        show("state", text, state.set_text)
        if was_running[0] and not running:
            refresh_outputs()
            ui.notify(text, type="positive" if JOB.returncode == 0 else "warning" if JOB.stopped else "negative")
        was_running[0] = running

    ui.timer(0.3, tick)
    refresh_outputs()


# ---------------------------------------------------------------- entry point


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Web UI for drive_pipeline.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--password", default=None, help="Require this password (or set SUBGEN_UI_PASSWORD).")
    return ap.parse_args(argv)


if __name__ in {"__main__", "__mp_main__"}:
    args = parse_args()
    if args.password:
        PASSWORD = args.password
        os.environ["SUBGEN_UI_PASSWORD"] = args.password  # seen by uvicorn's worker import too
    ui.run(
        host=args.host, port=args.port, title="SubGen", reload=False, dark=True,
        show=not args.no_browser, show_welcome_message=True,
        storage_secret=os.environ.get("SUBGEN_UI_SECRET") or secrets.token_hex(16),
        favicon="🎬",
    )
