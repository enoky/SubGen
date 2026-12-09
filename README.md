# SubGen

SubGen turns a narration and a folder of video clips into a subtitled YouTube video
(1920x1080, or a 1080x1920 Short). One command, `drive_pipeline`, does the whole job:

1. loudness-normalizes the narration for YouTube (-14 LUFS) and gives it a quiet start
   and end (1 s before the first word, 2 s after the last);
2. transcribes it with WhisperX and groups the aligned words into sentence-level
   subtitles (spaCy), optionally using your original script for the exact wording;
3. snaps each subtitle to where its speech starts and stops;
4. mixes optional background music under the narration;
5. renders the subtitles over your joined clips on the GPU (NVDEC/CUDA/NVENC).

It runs on a laptop with an NVIDIA GPU or on Google Colab, from the command line or a
web UI.

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
- `ffmpeg` on your `PATH`, ideally with NVENC/NVDEC (the BtbN win64-gpl build has
  everything). `uv run python -m srt2mp4 --check` shows what yours supports.
- An NVIDIA GPU is strongly recommended. CPU mode works but is slow.

The project pins PyTorch from the CUDA 13.2 wheel index in `pyproject.toml`.

```powershell
uv sync
```

The first transcription downloads the WhisperX, alignment, VAD, punctuation and spaCy
models unless they are already cached.

## Project folder

Each video lives in its own folder:

```
my-video/
  narration.wav        narration audio (required)
  clips/*.mp4          background clips, joined in natural filename order (required)
  script.txt           original script, used for the exact cue wording (optional)
  528Hz_ambient.m4a    background music (optional; see below)
  output/              narration.srt, narration.mp4 and narration_norm.wav are written here
  subgen.json          the project's own options (optional; see below)
```

### Project settings (`subgen.json`)

Options a project or channel always uses can live in a `subgen.json` in the project folder, or
in the folder above it for a whole channel whose videos each have their own folder. It holds the
same options as the command line, named without the dashes:

```json
{
  "position": "bottom",
  "tint-opacity": 0,
  "clips": "X001_storyboard/video"
}
```

Switches take `true` or `false` (`"no-music": true`). The settings cover how the video looks and
sounds and where the files are: `format`, `position`, `sentences`, `tint`, `tint-opacity`, `music`,
`no-music`, `music-level`, `music-fade`, `music-fade-in`, `music-offset`, `start-gap`, `end-gap`,
`lufs`, `true-peak`, `no-normalize`, `no-retime`, `retime-lead`, `retime-tail`, `audio`, `clips`,
`script` and `output`. Options typed on the command line win over the file: `--normalize`,
`--retime` and a `--music` file undo the file's `no-normalize`, `no-retime` and `no-music` for one
run, and `--no-project-settings` ignores the file. The log shows which file was used and what it set.

In the web UI, choosing the project folder loads its `subgen.json` into the form, and **Save as
project settings** writes the form's options that differ from the defaults back to it. That way one
channel can keep centred subtitles over an indigo wash and another bottom subtitles with no tint,
without changing the form each time.

`clips` may name a folder inside the project, such as the `video` folder the Chained Queue Runner
uploads to Drive (`X001_storyboard/video`), so the clips needn't be copied into `clips/`.

## Usage

### Web UI

Double-click `RUN_drive_pipeline_ui.bat`, or:

```powershell
uv run python drive_pipeline_ui.py
```

It opens http://127.0.0.1:8080 with a form for every option, a live log and progress
bar, a Stop button, and download buttons for the outputs. Your settings are remembered
between sessions. `--password SECRET` (or `SUBGEN_UI_PASSWORD`) requires a password;
always use one when the UI is reachable from outside your machine.

### Command line

```powershell
uv run python -m drive_pipeline --root D:\videos\my-video
cd D:\videos\my-video; uv run --project C:\path\to\SubGen python -m drive_pipeline
```

Without `--root` it uses the current folder if it contains `narration.wav`. Common
options (`--help` lists them all):

```text
--srt-only            only write the SRT
--review              a review copy (output/narration_review.mp4) with each clip's name in the corner
--reuse-srt           re-render the video from output/narration.srt (e.g. after editing it)
--position bottom     subtitles near the bottom instead of dead centre (landscape)
--format shorts       force a 1080x1920 Short (portrait clips make one automatically)
--model large-v3-turbo  any option the pipeline doesn't know is passed to subgen
--no-music, --music-level -24, --tint-opacity 0.3, --no-normalize, --lufs -16
--start-gap 1.5, --end-gap 3   quiet before the first word / after the last (0 adds none)
--check-routes        just check which GPU video route works here (~1 min)
--benchmark           time each video route and the clip read speed
```

Away from Colab it reads clips in place (`--copy-clips` copies them first, which helps
for a Google Drive for desktop folder that isn't available offline) and keeps its
working files and caches in `%LOCALAPPDATA%\SubGen\work\` (`~/.cache/SubGen/work/` on
Linux and macOS), one folder per project. GPUs under 6 GB (e.g. a laptop RTX 3050) get
lighter transcription settings automatically; add `--model large-v3-turbo` if one still
runs out of memory.

### Google Colab

Open `SubGen_Colab.ipynb` in Colab, switch the runtime to an L4 (or any) GPU, and run
the setup cells. Put your project in `MyDrive/subgen/` (layout above), mount Drive, then
either:

- **Drive pipeline:** run the Drive cell; extra options go on the same line.
- **Web UI:** the NiceGUI cell starts the UI behind a free Cloudflare quick tunnel and
  prints a `trycloudflare.com` link and a one-time password.

Clips are copied to the Colab machine first, 16 at a time: one Drive read stream is
slower than the GPU encode, but parallel reads add up. Clips already copied earlier in
the session are skipped, and clip details are cached in `output/.clip_info_cache.json`,
so reruns over the same clips start right away. `--stream-clips` reads them straight
from Drive during the encode instead.

## How it works

### Loudness

Before transcription, the narration is loudness-normalized for YouTube: two-pass EBU
R128 to -14 LUFS integrated and -1.5 dBTP true peak, saved as 48 kHz 24-bit WAV. The
normalized audio is what gets transcribed and put in the video, and it is saved to
`output/narration_norm.wav`. Later runs reuse it while `narration.wav` and the loudness
settings are unchanged. Change the target with `--lufs` / `--true-peak`, or skip this
step with `--no-normalize`.

### Quiet start and end

A video that starts on the first word, or stops on the last, feels abrupt. So the
narration is padded with silence until it has at least 1 s of quiet before the first
word and 2 s after the last (`--start-gap`, `--end-gap`; 0 adds none). Quiet already
in the recording counts: a narration that starts after 0.4 s of room tone gets 0.6 s
more. The padding is added before transcription, so the SRT, the word timings, the
music and the video all follow it, and the video runs on over the clips for the quiet
at the end (the music fades out over it).

When an SRT is reused (`--reuse-srt`), it is moved to wherever the first word now
starts: with other gaps, with another take that has more or less room tone, or for an
SRT from before the padding. The original is kept once as `narration.srt.bak`. If you
make the clips with SRT2VID, set its "quiet after the last line" to the same end gap:
its first clip already covers the quiet start, and a clip that runs over the end is
cut at the end of the audio.

### Subtitle timing

WhisperX's word alignment often stretches a sentence's first word back into the pause
before it, or its last word into the pause after it, so subtitles appear early or
linger. After transcribing, SubGen finds the pauses in the narration (ffmpeg
`silencedetect`) and snaps each subtitle to where its speech starts and stops, then
shows it 0.05 s before the speech and holds it 0.3 s after (`--retime-lead`,
`--retime-tail`), never overlapping its neighbours. `--no-retime` keeps the raw times.
With a script, words that don't match it and Whisper's segment-wide fallback times no
longer stretch a sentence's timing. A reused SRT (`--reuse-srt`) is retimed too, keeping
the original once as `narration.srt.bak`.

### Speaking rate

After transcribing, the log gives the narration's speaking rate: the words of `script.txt` (or of
the subtitles, without a script) over the time from the first subtitle to the end of the last, for
example `Speaking rate: 1,912 words (script) in 12:44 of narration, 150 words a minute`. Use it for
the words-a-minute setting a script is planned with.

### Review copy

`--review` (or **Review copy** in the web UI) writes `output/narration_review.mp4`, the same video
with each clip's name in the top-left corner while it is on screen: `clip0037` for
`clip0037_seed123.mp4`, and `(held)` where the last frame is held. Watch it, note the clips to make
again and type their names into the Chained Queue Runner's "Make these again" box. Once the new
takes are in the clips folder, render without `--review`: only the newest take of each clip is used.

### Video

- The clips are joined in natural filename order (`clip2` before `clip10`), then
  center-cropped to 16:9 and scaled to 1920x1080 with Lanczos. For example, 1280x704 is
  cropped by 14 px on each side and 960x512 by about 25 px (offsets are kept even for
  4:2:0 video and the GPU decoder), then scaled. Their audio is dropped.
- The output uses the clips' frame rate. If the clips are shorter than the narration,
  the last frame is held; if longer, they are cut to the narration's length.
- Of several takes of one clip, only the newest is used. Takes are files named
  `<clip>_seed<seed>.mp4` (with WanGP's `(2)` for a taken name), as SRT2VID's queues
  and storyboards name them: with `clip0001_seed111.mp4` and a later
  `clip0001_seed222.mp4`, only the later one goes into the video, and the older ones
  are listed in the log. Other names are all used. To use an older take, delete or
  move the newer one.
- Thousands of clips are fine: they are checked in parallel and read through a single
  ffmpeg input. Any clip whose format differs from the rest (size, frame rate, codec) is
  re-encoded to match first, so the join stays seamless and on the GPU.
- The text (Yatra One, bundled in `fonts/`) is white with a black outline and shadow,
  so it stays readable on footage.
- A deep-indigo wash (`#1E1248` at 45% opacity) darkens the footage behind the text. It
  is part of the subtitle overlay, so it costs no extra encoding time. Change it with
  `--tint "#RRGGBB"` and `--tint-opacity 0.3`, or turn it off with `--tint-opacity 0`.
- Subtitles sit dead centre by default. `--position bottom` puts them near the bottom
  like regular captions (inside the title-safe area). Long sentences are then cut into
  timed parts of at most two lines: a cue that fits stays whole, and longer ones are
  split into the fewest roughly equal parts, preferring sentence and clause ends, then
  commas, and never ending on "the", "of", and so on. The parts are timed from the word
  timings (or the speech in the audio), like Shorts phrases, and saved as
  `narration_bottom.srt`; the sentence SRT stays as it is for YouTube captions.
  `--sentences` keeps whole sentences at the bottom.
- The encoding is tuned for YouTube 1080p uploads: HEVC (NVENC) quality-targeted VBR
  averaging around 10 Mbps, a keyframe every 2 seconds, BT.709 tags, AAC-LC 48 kHz
  stereo at 384 kbps, and `+faststart`.
- On an NVIDIA GPU, decoding (NVDEC), scaling and the subtitle overlay (CUDA) and
  encoding (NVENC) all run on the GPU, and frames never leave it. The GPU scales 1.5%
  larger than 1080p and the extra 8 px border is cut off on the GPU, so anything the GPU
  decoder or scaler leaves along the frame edges (some setups produce a thin green line
  at the bottom) never reaches the video. As insurance, each GPU route first renders one
  second of the first clip and its edges are compared with a CPU render; a route that
  leaves artifacts is skipped. The fallback keeps GPU decode and encode with
  crop/scale/overlay on all CPU cores (about 3x slower), then libx264 on the CPU.
  `--cpu-filters` goes straight to that fallback.

### YouTube Shorts

Portrait clips make a 1080x1920 Short automatically (`--format shorts` forces it,
`--format landscape` forces 1920x1080). LTX clips at 1088x1920 are trimmed 4 px on each
side with no scaling; 704x1280 clips are trimmed 14 px top and bottom and scaled up. The
footage is untinted (`--tint-opacity 0.45` adds the indigo wash). The background music
starts 10 s into the track and fades in over 2 s and out over the last 2 s
(`--music-offset`, `--music-fade-in`, `--music-fade`). A warning is printed if the
narration is longer than 3 minutes, the longest YouTube treats as a Short. Keep each
Short in its own folder, e.g. `MyDrive/subgen_shorts/`; the background music from a
neighbouring `subgen/` folder is used if that folder has none.

Shorts show short phrases rather than whole sentences: each sentence is split into
phrases of a few words (at punctuation where possible, never ending on "the", "of",
...), shown one after another in larger text (80 px) at the bottom of the frame, just
above the Shorts title / channel area and clear of the side buttons. Transcriptions save
WhisperX's word timings next to the SRT (`narration.words.json`) and each phrase is
timed from its own words; for an older SRT without them, the sentence's text is spread
over the stretches of speech in its time slot, switching at pauses. The phrases are
saved as `narration_phrases.srt`. `--sentences` shows whole sentences instead.

### Background music

If `528Hz_ambient.m4a` is in the project folder, or in a neighbouring `subgen` folder
(`--music NAME` picks another file), it plays under the narration in the video. It is
cut to the narration's length from its start (keeping its own fade-in), faded out over
the last 8 seconds (`--music-fade`), and set 20 LU below the narration by measuring both
loudnesses (`--music-level`, e.g. `-24` for quieter; about -18 to -25 suits music under
voice-over). A limiter keeps the mix under the true-peak ceiling, and music shorter than
the narration is looped. Transcription still uses the clean narration. `--no-music`
turns it off.

## Individual steps

Each stage also runs on its own:

```powershell
uv run python -m subgen narration.wav -o narration.srt --script script.txt   # transcribe only
uv run python -m retime narration.wav narration.srt                         # re-snap an SRT (keeps .bak)
uv run python -m phrases narration.wav narration.srt                        # Shorts phrases
uv run python -m phrases narration.wav narration.srt --bottom               # two-line bottom parts
uv run python -m srt2mp4 narration.srt narration.wav out.mp4 --clips clips  # render a video
uv run python -m normalize_audio narration.wav                              # writes narration_norm.wav
uv run python -m pad_audio narration_norm.wav padded.wav --start-gap 1 --end-gap 2  # quiet start and end
uv run python -m background_music narration_norm.wav music.m4a mix.wav --level -20 --fade 8
```

`subgen --help` lists the transcription options (model, model cache, device, compute
type, batch size, VAD, punctuation restoration, sentence splitting). Any of them can be
passed through `drive_pipeline` or the UI's **Extra subgen options** field.

## Development

```powershell
uv run pytest
```

## Notes

- The pipeline is configured for English speech.
- Audio files and generated subtitle files are ignored by Git by default.
- If you select `--vad-method pyannote`, you may need Hugging Face access for pyannote
  models, depending on your local cache and model choices.
- AV1 encoding (the optional notebook cells) needs an RTX 40-series GPU.
