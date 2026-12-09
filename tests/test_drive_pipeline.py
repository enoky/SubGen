import json
import os
import shutil

import srt

import drive_pipeline as dp


def setup(tmp_path, monkeypatch):
    src = tmp_path / "drive" / "narration.wav"
    src.parent.mkdir()
    src.write_bytes(b"raw audio")
    out = tmp_path / "drive" / "output"
    out.mkdir()
    calls = []

    def fake_normalize(raw, dst, lufs, tp, **kw):
        calls.append((lufs, tp))
        dst.write_bytes(b"normalized " + raw.read_bytes())

    monkeypatch.setattr(dp.normalize_audio, "normalize", fake_normalize)
    # The fake audio can't be measured; the quiet before its first word is 0.4 s
    monkeypatch.setattr(dp.pad_audio, "measure", lambda src: (0.4, 0.2, 9.0))
    return src, out, tmp_path / "work" / "input", calls


def test_normalizes_once_then_reuses(tmp_path, monkeypatch):
    src, out, work_in, calls = setup(tmp_path, monkeypatch)
    first = dp.normalized_narration(src, out, work_in, -14, -1.5)
    assert len(calls) == 1
    assert first.read_bytes() == b"normalized raw audio"
    assert (out / "narration_norm.wav").read_bytes() == b"normalized raw audio"

    again = dp.normalized_narration(src, out, work_in, -14, -1.5)  # same session: local copy
    assert len(calls) == 1 and again == first


def test_new_session_reuses_drive_copy(tmp_path, monkeypatch):
    src, out, work_in, calls = setup(tmp_path, monkeypatch)
    dp.normalized_narration(src, out, work_in, -14, -1.5)
    fresh = tmp_path / "fresh" / "input"  # a new Colab session has an empty work dir
    got = dp.normalized_narration(src, out, fresh, -14, -1.5)
    assert len(calls) == 1
    assert got.parent == fresh and got.read_bytes() == b"normalized raw audio"


def test_changed_narration_or_settings_renormalize(tmp_path, monkeypatch):
    src, out, work_in, calls = setup(tmp_path, monkeypatch)
    dp.normalized_narration(src, out, work_in, -14, -1.5)

    dp.normalized_narration(src, out, work_in, -16, -1.5)  # different target
    assert calls[-1] == (-16, -1.5) and len(calls) == 2

    src.write_bytes(b"new narration take")  # replaced narration.wav
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    got = dp.normalized_narration(src, out, work_in, -16, -1.5)
    assert len(calls) == 3 and got.read_bytes() == b"normalized new narration take"


def test_incomplete_drive_copy_is_not_trusted(tmp_path, monkeypatch):
    src, out, work_in, calls = setup(tmp_path, monkeypatch)
    dp.normalized_narration(src, out, work_in, -14, -1.5)
    (out / dp.NORM_META).unlink()  # e.g. the previous run stopped before finishing the copy
    dp.normalized_narration(src, out, tmp_path / "fresh", -14, -1.5)
    assert len(calls) == 2


def test_music_mix_reused_until_something_changes(tmp_path, monkeypatch):
    narration = tmp_path / "work" / "narration_norm.wav"
    narration.parent.mkdir()
    narration.write_bytes(b"narration")
    music = tmp_path / "drive" / "528Hz_ambient.m4a"
    music.parent.mkdir()
    music.write_bytes(b"music")
    calls = []

    def fake_mix(n, m, out, level, fade, n_lufs, tp, offset=0.0, fade_in=0.0):
        calls.append(level)
        out.write_bytes(b"mix")
        return out

    monkeypatch.setattr(dp.background_music, "mix", fake_mix)
    work_in = tmp_path / "work"
    out = dp.mixed_narration(narration, music, work_in, -20, 8, -14, -1.5)
    assert out.name == "narration_mix.wav" and len(calls) == 1
    dp.mixed_narration(narration, music, work_in, -20, 8, -14, -1.5)
    assert len(calls) == 1  # reused
    dp.mixed_narration(narration, music, work_in, -24, 8, -14, -1.5)
    assert calls[-1] == -24 and len(calls) == 2  # level changed
    dp.mixed_narration(narration, music, work_in, -24, 2, -14, -1.5, offset=10, fade_in=2)
    assert len(calls) == 3  # Shorts settings (offset, fades) changed


def test_colab_detection(monkeypatch, tmp_path):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab_2026")
    assert dp.on_colab() and dp.default_root() == dp.DEFAULT_ROOT
    assert dp.default_work_dir(tmp_path) == dp.Path("/content/subgen-work")


def test_local_defaults(monkeypatch, tmp_path):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setattr(dp, "on_colab", lambda: False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    project = tmp_path / "videos" / "subgen_shorts"
    project.mkdir(parents=True)

    monkeypatch.chdir(project)
    assert dp.default_root() is None  # no narration here yet
    (project / "narration.wav").write_bytes(b"")
    assert dp.default_root() == project

    work = dp.default_work_dir(project)
    assert work.parent == tmp_path / "appdata" / "SubGen" / "work"
    assert work.name.startswith("subgen_shorts-")
    assert dp.default_work_dir(project) == work  # stable between runs
    assert dp.default_work_dir(tmp_path / "videos" / "other") != work


def test_music_found_in_the_main_folder_next_to_a_shorts_folder(tmp_path):
    shorts = tmp_path / "subgen_shorts"
    cands = dp.music_candidates(shorts, "528Hz_ambient.m4a")
    assert cands[0] == shorts / "528Hz_ambient.m4a"
    assert cands[1] == tmp_path / "subgen" / "528Hz_ambient.m4a"
    main = dp.music_candidates(tmp_path / "subgen", "m.m4a")  # already the main folder: no duplicate
    assert main == [tmp_path / "subgen" / "m.m4a", dp.DEFAULT_ROOT / "m.m4a"]


def test_position_option():
    assert dp.build_parser().parse_args([]).position == "center"
    assert dp.build_parser().parse_args(["--position", "bottom"]).position == "bottom"


def test_padding_is_part_of_the_normalized_narration(tmp_path, monkeypatch):
    src, out, work_in, calls = setup(tmp_path, monkeypatch)
    pads = []

    def fake_pad(raw, dst, start_gap, end_gap):
        pads.append((start_gap, end_gap))
        dst.write_bytes(b"padded " + raw.read_bytes())
        return dp.pad_audio.Padding(0.6, 1.8, 1.0)

    monkeypatch.setattr(dp.pad_audio, "pad", fake_pad)
    got = dp.normalized_narration(src, out, work_in, -14, -1.5, 1.0, 2.0)
    assert got.read_bytes() == b"padded normalized raw audio"
    assert pads == [(1.0, 2.0)] and dp.recorded_padding(work_in) == (0.6, 1.8, 1.0)
    assert not list(work_in.glob("*_unpadded*"))

    fresh = tmp_path / "fresh" / "input"  # a new session reuses the Drive copy and its record
    dp.normalized_narration(src, out, fresh, -14, -1.5, 1.0, 2.0)
    assert len(calls) == 1 and dp.recorded_padding(fresh) == (0.6, 1.8, 1.0)

    dp.normalized_narration(src, out, work_in, -14, -1.5, 0.5, 2.0)  # another gap: made again
    assert len(calls) == 2 and pads[-1] == (0.5, 2.0)

    dp.normalized_narration(src, out, work_in, -14, -1.5)  # no gaps: not padded, speech start measured
    assert len(pads) == 2 and dp.recorded_padding(work_in) == (0.0, 0.0, 0.4)


SRT = """1
00:00:00,250 --> 00:00:02,000
First line.

2
00:00:02,500 --> 00:00:04,000
Second line.
"""


def reused_project(tmp_path):
    out, local = tmp_path / "output", tmp_path / "work"
    out.mkdir(), local.mkdir()
    (out / "narration.srt").write_text(SRT, encoding="utf-8")
    shutil.copyfile(out / "narration.srt", local / "narration.srt")
    (local / "narration.words.json").write_text('[["First", 0.3, 0.8], ["line", null, null]]', encoding="utf-8")
    return out, local


def starts(out):
    return [s.start.total_seconds() for s in srt.parse((out / "narration.srt").read_text(encoding="utf-8"))]


def test_reused_srt_moves_to_the_quiet_start(tmp_path):
    out, local = reused_project(tmp_path)
    move = lambda padding: dp.match_srt_to_padding(out, local, "narration.srt", "narration.words.json", padding)

    # An SRT with no record was transcribed from the unpadded take: it moves by the quiet added
    assert dp.srt_speech_start(out) is None
    assert move(dp.pad_audio.Padding(0.75, 1.8, 1.0)) == 0.75
    subs = list(srt.parse((out / "narration.srt").read_text(encoding="utf-8")))
    assert [s.start.total_seconds() for s in subs] == [1.0, 3.25]
    assert [s.end.total_seconds() for s in subs] == [2.75, 4.75]
    assert (out / "narration.srt.bak").read_text(encoding="utf-8") == SRT
    words = json.loads((out / "narration.words.json").read_text(encoding="utf-8"))
    assert words == [["First", 1.05, 1.55], ["line", None, None]]
    assert dp.srt_speech_start(out) == 1.0

    # Speech starts where it did: nothing moves
    assert move(dp.pad_audio.Padding(0.75, 1.8, 1.0)) == 0.0

    # Padding turned off: the speech starts 0.75 s earlier again, never before 0:00
    assert move(dp.pad_audio.Padding(0.0, 0.0, 0.25)) == -0.75
    assert starts(out)[0] == 0.25
    assert (out / "narration.srt.bak").read_text(encoding="utf-8") == SRT  # the original is kept


def test_another_take_moves_by_where_its_speech_starts(tmp_path):
    out, local = reused_project(tmp_path)
    move = lambda padding: dp.match_srt_to_padding(out, local, "narration.srt", "narration.words.json", padding)
    dp.save_srt_speech_start(out, 1.0)  # transcribed from 0.5 s of room tone plus 0.5 s added

    # A take with 0.2 s of room tone gets 0.8 s added: its speech still starts at 1.0 s
    assert move(dp.pad_audio.Padding(0.8, 1.8, 1.0)) == 0.0
    assert starts(out) == [0.25, 2.5]

    # A take with 3 s of room tone gets nothing added, and its speech starts 2 s later
    assert move(dp.pad_audio.Padding(0.0, 0.0, 3.0)) == 2.0
    assert starts(out) == [2.25, 4.5]


def test_gap_options():
    args, _ = dp.build_parser().parse_known_args([])
    assert (args.start_gap, args.end_gap) == (dp.pad_audio.START_GAP, dp.pad_audio.END_GAP)
    args, _ = dp.build_parser().parse_known_args(["--start-gap", "0", "--end-gap", "3"])
    assert (args.start_gap, args.end_gap) == (0.0, 3.0)


def test_speaking_rate_counts_the_script_over_the_narration(tmp_path, capsys):
    subs = tmp_path / "narration.srt"
    subs.write_text("1\n00:00:01,000 --> 00:00:31,000\nOne two.\n\n2\n00:00:32,000 --> 00:01:01,000\nThree.\n",
                    encoding="utf-8")
    assert dp.speaking_rate(subs) == (3, 60.0)  # no script: the subtitles' words
    script = tmp_path / "script.txt"
    script.write_text(" ".join(["word"] * 150), encoding="utf-8")
    assert dp.speaking_rate(subs, script) == (150, 60.0)
    dp.report_speaking_rate(subs, script)
    assert "150 words (script) in 1:00 of narration, 150 words a minute" in capsys.readouterr().out


def test_speaking_rate_without_subtitles(tmp_path):
    subs = tmp_path / "narration.srt"
    subs.write_text("", encoding="utf-8")
    assert dp.speaking_rate(subs) is None
