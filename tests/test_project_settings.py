"""A project's subgen.json supplies its options; the command line still wins."""
import json
import sys
from unittest import mock

import pytest

import drive_pipeline as dp


def project(tmp_path, settings, where="."):
    root = tmp_path / "channel" / "video1"
    root.mkdir(parents=True)
    (root / "narration.wav").write_bytes(b"")
    (root / where / dp.SETTINGS_FILE).write_text(json.dumps(settings), encoding="utf-8")
    return root


def parse(argv):
    parser = dp.build_parser()
    args, _ = parser.parse_known_args(dp.apply_project_settings(argv, parser))
    return args


def test_the_file_sets_the_options(tmp_path):
    root = project(tmp_path, {"position": "bottom", "tint-opacity": 0, "no-music": True,
                              "sentences": False, "clips": "X001_storyboard/video"})
    args = parse(["--root", str(root)])
    assert args.position == "bottom" and args.tint_opacity == 0.0 and args.no_music
    assert not args.sentences and args.clips == "X001_storyboard/video"


def test_the_command_line_wins(tmp_path):
    root = project(tmp_path, {"position": "bottom", "start-gap": 0.5})
    args = parse(["--root", str(root), "--position", "center"])
    assert args.position == "center" and args.start_gap == 0.5


def test_the_command_line_undoes_the_files_switches(tmp_path):
    root = project(tmp_path, {"no-music": True, "no-normalize": True, "no-retime": True})
    kept = parse(["--root", str(root)])
    assert kept.no_music and kept.no_normalize and kept.no_retime
    args = parse(["--root", str(root), "--music", "rain.m4a", "--normalize", "--retime"])
    assert not args.no_music and args.music == "rain.m4a"
    assert not args.no_normalize and not args.no_retime
    assert not parse(["--root", str(root), "--music=rain.m4a"]).no_music
    assert parse(["--root", str(root), "--music-level", "0.1"]).no_music


def test_positive_switches_default_to_on():
    args = dp.build_parser().parse_args([])
    assert args.no_normalize is False and args.no_retime is False
    assert dp.project_settings_from_args(["--normalize", "--retime"]) == {}
    assert dp.project_settings_from_args(["--no-retime"]) == {"no-retime": True}


def test_a_channel_file_in_the_folder_above(tmp_path):
    root = project(tmp_path, {"tint": "#102030"}, where="..")
    assert parse(["--root", str(root)]).tint == (0x10, 0x20, 0x30)


def test_no_project_settings_ignores_the_file(tmp_path):
    root = project(tmp_path, {"position": "bottom"})
    assert parse(["--root", str(root), "--no-project-settings"]).position == "center"


@pytest.mark.parametrize("settings, message", [
    ({"srt-only": True}, "unknown setting 'srt-only'"),
    ({"no-music": "yes"}, "takes true or false"),
    ({"music-level": None}, "takes a number or text"),
])
def test_bad_settings_are_explained(tmp_path, settings, message):
    root = project(tmp_path, settings)
    with pytest.raises(SystemExit, match=message):
        parse(["--root", str(root)])


def test_settings_from_a_command_line_round_trip(tmp_path):
    argv = ["--root", "x", "--position", "bottom", "--tint", "#ABCDEF", "--no-retime", "--music-level", "-24",
            "--srt-only", "--model", "large-v3-turbo"]
    settings = dp.project_settings_from_args(argv)
    assert settings == {"position": "bottom", "tint": "#ABCDEF", "no-retime": True, "music-level": -24.0}
    root = project(tmp_path, settings)
    args = parse(["--root", str(root)])
    assert args.position == "bottom" and args.tint == (0xAB, 0xCD, 0xEF) and args.no_retime
    assert args.music_level == -24.0


def test_the_web_ui_loads_and_saves_the_file(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "nicegui", mock.MagicMock())
    sys.modules.pop("drive_pipeline_ui", None)
    import drive_pipeline_ui as webui

    root = project(tmp_path, {"position": "bottom", "tint-opacity": 0, "no-music": True})
    form = dict(webui.DEFAULTS, root=str(root), position="center", music_on=True, sentences=True)
    assert webui.load_project_settings(form) == root / dp.SETTINGS_FILE
    assert form["position"] == "bottom" and form["tint_opacity"] == 0.0 and form["music_on"] is False
    assert form["sentences"] is False  # back to its default: the file doesn't set it
    assert "--no-project-settings" in webui.build_command(form)

    form["music_on"], form["end_gap"] = True, 3.0
    webui.save_project_settings(form)
    saved = json.loads((root / dp.SETTINGS_FILE).read_text(encoding="utf-8"))
    assert saved == {"position": "bottom", "tint-opacity": 0.0, "end-gap": 3.0}
