import os
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import ImageChops

import srt2mp4 as s


def clip(name="clip1.mp4", codec="h264", w=1280, h=704, fps=24, pix="yuv420p", dur=10.0):
    return s.ClipInfo(Path(name), codec, w, h, Fraction(fps), pix, dur)


GPU_CAPS = s.Caps(
    encoders=frozenset({"hevc_nvenc", "h264_nvenc", "libx264"}),
    decoders=frozenset({"h264_cuvid"}),
    filters=frozenset({"scale_cuda", "overlay_cuda", "hwupload", "hwdownload"}),
    scale_cuda_opts=frozenset({"format", "interp_algo"}),
    gpu=True,
)
CPU_CAPS = s.Caps(frozenset({"libx264"}), frozenset(), frozenset(), frozenset(), gpu=False)


def test_natural_sort(tmp_path):
    for name in ["clip10.mp4", "clip2.mp4", "Clip1.mp4", "notes.txt", "clip3.MP4"]:
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in s.find_clips(tmp_path)] == ["Clip1.mp4", "clip2.mp4", "clip3.MP4", "clip10.mp4"]


def test_only_the_newest_take_of_each_clip(tmp_path, capsys):
    def make(name, mtime):
        (tmp_path / name).write_bytes(b"")
        os.utime(tmp_path / name, (mtime, mtime))

    make("clip0001_seed111.mp4", 100)
    make("clip0001_seed222.mp4", 300)  # clip 1 made again: this take wins
    make("clip0002_seed333.mp4", 200)
    make("clip0002_seed333(2).mp4", 150)  # WanGP's (2) for a taken name, older here
    make("clip0010_seed444.mp4", 100)
    make("clip0010_seed555.mp4", 50)
    make("intro.mp4", 10)  # not named as a take: always kept
    make("2026-12-08-10h20m30s_seed777_a misty lake.mp4", 20)  # WanGP's own name: kept
    names = [p.name for p in s.find_clips(tmp_path)]
    assert names == [
        "2026-12-08-10h20m30s_seed777_a misty lake.mp4",
        "clip0001_seed222.mp4",
        "clip0002_seed333.mp4",
        "clip0010_seed444.mp4",
        "intro.mp4",
    ]
    out = capsys.readouterr().out
    assert "skipping 3 older take(s)" in out and "clip0001_seed111.mp4" in out

    # Same time: the later name wins, so the choice never depends on listing order
    make("clip0020_seed1.mp4", 500)
    make("clip0020_seed2.mp4", 500)
    kept, skipped = s.newest_takes([tmp_path / "clip0020_seed1.mp4", tmp_path / "clip0020_seed2.mp4"])
    assert [p.name for p in kept] == ["clip0020_seed2.mp4"]

    # Clip names match exactly: Scene and scene can be two clips on a case-sensitive disk
    make("Scene_seed1.mp4", 100)
    make("scene_seed2.mp4", 200)
    kept, skipped = s.newest_takes([tmp_path / "Scene_seed1.mp4", tmp_path / "scene_seed2.mp4"])
    assert skipped == []

    # A list of files is kept as given
    given = [tmp_path / "clip0001_seed111.mp4", tmp_path / "clip0001_seed222.mp4"]
    assert s.find_clips(given) == given


def test_find_clips_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        s.find_clips(tmp_path)


@pytest.mark.parametrize(
    ("size", "box"),
    [
        ((1280, 704), (1252, 704, 14, 0)),  # slightly wider than 16:9: trim the sides
        ((960, 512), (910, 512, 24, 0)),  # odd margin (25 px) rounded to an even offset
        ((1920, 1080), (1920, 1080, 0, 0)),  # already 16:9
        ((1080, 1080), (1080, 608, 0, 236)),  # taller: trim top and bottom
    ],
)
def test_crop_box(size, box):
    assert s.crop_box(*size) == box


def test_hold_only_beyond_one_frame():
    clips = [clip(dur=10.0), clip("clip2.mp4", dur=10.0)]
    assert s.hold_seconds(clips, 20.03) == 0.0
    assert s.hold_seconds(clips, 21.0) == pytest.approx(1.0)
    assert s.hold_seconds(clips, 19.0) == 0.0  # longer clips are just cut
    assert s.plan_clips(clips, 19.0).end_frame == 19 * 24


def test_majority_signature_ignores_odd_clip():
    clips = [clip("b.mp4", w=1920, h=1080), clip(), clip("c.mp4")]
    assert s.majority_signature(clips) == ("h264", 1280, 704, Fraction(24), "yuv420p")


def test_attempt_order_on_gpu():
    plan = s.plan_clips([clip(), clip("clip2.mp4")], 20.0)
    assert s.clip_attempts(plan, "auto", GPU_CAPS) == [
        ("gpu_overscan", "hevc_nvenc"), ("gpu_overscan", "h264_nvenc"),
        ("gpu_overscan_canvas", "hevc_nvenc"), ("gpu_overscan_canvas", "h264_nvenc"),
        ("gpu_overscan_download", "hevc_nvenc"), ("gpu_overscan_download", "h264_nvenc"),
        ("gpu_upload", "hevc_nvenc"), ("gpu_upload", "h264_nvenc"),
        ("hybrid", "hevc_nvenc"), ("hybrid", "h264_nvenc"),
        ("cpu", "libx264"),
    ]


def test_cpu_filters_skips_gpu_routes():
    plan = s.plan_clips([clip()], 20.0)
    assert s.clip_attempts(plan, "auto", GPU_CAPS, cpu_filters=True) == [
        ("hybrid", "hevc_nvenc"), ("hybrid", "h264_nvenc"), ("cpu", "libx264"),
    ]


def test_attempts_without_gpu():
    plan = s.plan_clips([clip()], 10.0)
    assert s.clip_attempts(plan, "auto", CPU_CAPS) == [("cpu", "libx264")]


def build(plan, mode, enc="hevc_nvenc"):
    return s.build_clip_command(plan, mode, enc, Path("clips.txt"), Path("cards.txt"), Path("n.wav"), Path("o.mp4"), GPU_CAPS)


def test_gpu_overscan_command():
    cmd = build(s.plan_clips([clip(), clip("clip2.mp4")], 20.0), "gpu_overscan")
    joined = " ".join(cmd)
    assert "-c:v h264_cuvid -crop 0x0x14x14" in joined
    graph = cmd[cmd.index("-filter_complex") + 1]
    # scaled 1.5% larger and placed at a negative offset on a 1080p canvas: the border
    # is cut off on the GPU, and frames never come back to the CPU
    assert "[b]scale_cuda=w=1948:h=1096:interp_algo=lanczos:format=yuv420p[big]" in graph
    assert "[a]scale_cuda=w=1920:h=1080:interp_algo=nearest:format=yuv420p[canvas]" in graph
    assert "[canvas][big]overlay_cuda=x=-14:y=-8[bg]" in graph
    assert "[bg][subs]overlay_cuda=x=0:y=0[v]" in graph
    assert "hwdownload" not in graph
    assert cmd[cmd.index("-map") + 3] == "2:a:0"  # narration audio, never the clips'
    assert "-tag:v hvc1" in joined and "-movflags +faststart" in joined
    assert "-g 48" in joined and "-b:a 384k" in joined and "-ar 48000" in joined
    assert joined.count("-i ") == 3  # clips list, cards list, narration: never one input per clip


def test_gpu_overscan_canvas_uploads_one_frame():
    cmd = build(s.plan_clips([clip()], 20.0), "gpu_overscan_canvas")
    graph = cmd[cmd.index("-filter_complex") + 1]
    lavfi = cmd[cmd.index("lavfi") + 2]
    assert lavfi.startswith("color=c=black:s=1920x1080:r=24:d=0.041667")
    assert cmd[cmd.index("-map") + 3] == "2:a:0"  # the canvas input comes after the narration
    assert "[3:v]format=yuv420p,hwupload,loop=loop=-1:size=1[canvas]" in graph
    assert "[canvas][big]overlay_cuda=x=-14:y=-8:shortest=1[bg]" in graph
    assert "hwdownload" not in graph and "split" not in graph


def test_gpu_overscan_download_fallback_crops_on_cpu():
    graph = build(s.plan_clips([clip()], 20.0), "gpu_overscan_download")
    graph = graph[graph.index("-filter_complex") + 1]
    assert "overlay_cuda=x=14:y=8,hwdownload,format=yuv420p,crop=1920:1080:14:8[v]" in graph


def test_overscan_margins_keep_aspect():
    assert s.overscan_margins(1920, 1080) == (14, 8)


def test_command_rejects_mixed_clips():
    with pytest.raises(ValueError):
        build(s.plan_clips([clip(), clip("b.mp4", w=1920, h=1080)], 15.0), "gpu_overscan")


def test_gpu_crop_for_960x512():
    plan = s.plan_clips([clip(w=960, h=512), clip("clip2.mp4", w=960, h=512)], 20.0)
    assert "-crop 0x0x24x26" in " ".join(build(plan, "gpu_overscan"))


def test_gpu_upload_command_crops_on_cpu_then_scales_on_gpu():
    cmd = build(s.plan_clips([clip(w=960, h=512)], 12.0), "gpu_upload")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "-crop" not in cmd and "h264_cuvid" not in cmd
    assert "-hwaccel_output_format" not in cmd  # decoded frames come back for the cheap crop
    assert graph.startswith("[0:v]crop=910:512:24:0,format=nv12,hwupload,scale_cuda=w=1920:h=1080")
    assert "overlay_cuda" in graph


def yuv_frame(w, h, y=100, u=120, v=130, bottom_uv=None):
    luma = bytes([y]) * (w * h)
    cw, ch = w // 2, h // 2

    def plane(val):
        rows = [bytes([val]) * cw for _ in range(ch)]
        if bottom_uv is not None:
            rows[-1] = bytes([bottom_uv]) * cw
        return b"".join(rows)

    return luma + plane(u) + plane(v)


def test_edge_defect_spots_a_green_bottom_line():
    w, h = 64, 36
    ref = yuv_frame(w, h)
    assert s.edge_defect(ref, ref, w, h) == 0
    assert s.edge_defect(yuv_frame(w, h, u=123), ref, w, h) == 0  # uniform small difference is fine
    green = yuv_frame(w, h, bottom_uv=0)  # zeroed chroma shows as green
    assert s.edge_defect(green, ref, w, h) > s.EDGE_DEFECT_LIMIT


def test_verify_routes_keeps_first_clean_gpu_route(tmp_path, monkeypatch):
    plan = s.ClipPlan([clip(w=960, h=512, dur=2.0)], Fraction(24), 48, 64, 36)
    attempts = s.clip_attempts(plan, "auto", GPU_CAPS)
    frames = {"reference_cpu_overscan.mp4": yuv_frame(64, 36), "reference_cpu.mp4": yuv_frame(64, 36),
              "gpu_overscan.mp4": yuv_frame(64, 36, bottom_uv=0),
              "gpu_overscan_canvas.mp4": yuv_frame(64, 36, bottom_uv=0),
              "gpu_overscan_download.mp4": yuv_frame(64, 36, bottom_uv=0), "gpu_upload.mp4": yuv_frame(64, 36)}
    monkeypatch.setattr(s.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(s, "decode_frame", lambda path, i, w, h: frames[Path(path).name])
    kept = s.verify_routes(attempts, plan, tmp_path, Path("n.wav"), GPU_CAPS)
    assert kept == [
        ("gpu_upload", "hevc_nvenc"), ("gpu_upload", "h264_nvenc"),
        ("hybrid", "hevc_nvenc"), ("hybrid", "h264_nvenc"), ("cpu", "libx264"),
    ]


def test_verify_routes_falls_back_to_cpu_filters(tmp_path, monkeypatch):
    plan = s.ClipPlan([clip(dur=2.0)], Fraction(24), 48, 64, 36)
    attempts = s.clip_attempts(plan, "auto", GPU_CAPS)
    bad = yuv_frame(64, 36, bottom_uv=0)
    monkeypatch.setattr(s.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(s, "decode_frame", lambda path, i, w, h: yuv_frame(64, 36) if "reference" in str(path) else bad)
    kept = s.verify_routes(attempts, plan, tmp_path, Path("n.wav"), GPU_CAPS)
    assert [m for m, _ in kept] == ["hybrid", "hybrid", "cpu"]


def test_hybrid_command_crops():
    cmd = build(s.plan_clips([clip()], 12.0), "hybrid")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "-hwaccel" in cmd and "-hwaccel_output_format" not in cmd  # frames come back to the CPU
    assert "-filter_complex_threads" in cmd
    assert "crop=1252:704:14:0,scale=1920:1080:flags=lanczos" in graph


def test_cpu_command_has_no_hwaccel():
    cmd = build(s.plan_clips([clip()], 12.0), "cpu", "libx264")
    assert "-hwaccel" not in cmd and "libx264" in cmd


def test_probe_cache_roundtrip(tmp_path, monkeypatch):
    files = []
    for i in range(3):
        f = tmp_path / f"clip{i}.mp4"
        f.write_bytes(b"x" * (i + 1))
        files.append(f)
    calls = []
    monkeypatch.setattr(s, "probe_clip", lambda p: calls.append(p) or clip(str(p), dur=1.5))
    cache = tmp_path / "cache.json"
    first = s.probe_clips(files, cache)
    assert len(calls) == 3 and cache.is_file()
    second = s.probe_clips(files, cache)
    assert len(calls) == 3  # served from the cache
    assert second == first and [c.path for c in second] == files
    files[1].write_bytes(b"changed")
    s.probe_clips(files, cache)
    assert calls[-1] == files[1] and len(calls) == 4  # only the changed file is probed again


def test_transparent_card_has_outline():
    font = s.ImageFont.truetype(str(s.FONT_PATH), s.VIDEO_STYLE.font_size)
    img = s.render_card("Hello there", font, s.replace(s.VIDEO_STYLE, tint_opacity=0), transparent=True)
    assert img.mode == "RGBA"
    alpha = img.getchannel("A")
    assert alpha.getpixel((0, 0)) == 0  # background is clear
    opaque = [px for _, px in img.getcolors(maxcolors=1 << 24) if px[3] == 255]
    assert any(px[:3] == (255, 255, 255) for px in opaque)  # white fill
    assert any(px[:3] == (0, 0, 0) for px in opaque)  # black outline


def test_blue_card_unchanged_mode():
    font = s.ImageFont.truetype(str(s.FONT_PATH), s.STYLE.font_size)
    img = s.render_card("Hi", font)
    assert img.mode == "RGB" and img.getpixel((0, 0)) == s.STYLE.bg


def test_gpu_plain_is_the_original_route():
    cmd = build(s.plan_clips([clip()], 20.0), "gpu_plain")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "-c:v h264_cuvid -crop 0x0x14x14" in " ".join(cmd)
    assert graph == (
        "[0:v]scale_cuda=w=1920:h=1080:interp_algo=lanczos:format=yuv420p[bg];"
        "[1:v]format=yuva420p,hwupload[subs];[bg][subs]overlay_cuda=x=0:y=0[v]"
    )
    assert "gpu_plain" not in [m for m, _ in s.clip_attempts(s.plan_clips([clip()], 20.0), "auto", GPU_CAPS)]


def test_parse_color():
    assert s.parse_color("#1E1248") == (30, 18, 72)
    assert s.parse_color("ff8800") == (255, 136, 0)
    with pytest.raises(ValueError):
        s.parse_color("indigo")


def test_tint_washes_the_clip_card_only():
    font = s.ImageFont.truetype(str(s.FONT_PATH), s.VIDEO_STYLE.font_size)
    tinted = s.render_card("", font, s.VIDEO_STYLE, transparent=True)
    assert tinted.getpixel((0, 0)) == (0x1E, 0x12, 0x48, round(255 * s.VIDEO_STYLE.tint_opacity))
    off = s.render_card("", font, s.replace(s.VIDEO_STYLE, tint_opacity=0), transparent=True)
    assert off.getpixel((0, 0))[3] == 0
    text = s.render_card("Readable", font, s.VIDEO_STYLE, transparent=True)
    assert any(px == (255, 255, 255, 255) for _, px in text.getcolors(maxcolors=1 << 24))  # text stays solid white
    assert s.render_card("Hi", font).getpixel((0, 0)) == s.STYLE.bg  # bluescreen mode unchanged


# --- YouTube Shorts (1080x1920 portrait) -------------------------------------------

SHORTS = s.style_for_format(s.VIDEO_STYLE, "shorts")


@pytest.mark.parametrize(
    ("size", "box"),
    [
        ((1088, 1920), (1080, 1920, 4, 0)),  # LTX 1088x1920: trim 4 px each side, no scaling
        ((704, 1280), (704, 1252, 0, 14)),  # LTX 704x1280: trim 14 px top and bottom, then scale
    ],
)
def test_portrait_crop_box(size, box):
    assert s.crop_box(*size, 1080, 1920) == box


def test_format_selection():
    assert (SHORTS.width, SHORTS.height) == (1080, 1920)
    assert SHORTS.tint == s.VIDEO_STYLE.tint and SHORTS.stroke_width == s.VIDEO_STYLE.stroke_width
    auto_portrait = s.style_for_format(s.VIDEO_STYLE, "auto", clips_portrait=True)
    assert auto_portrait == SHORTS
    assert s.style_for_format(s.VIDEO_STYLE, "auto", clips_portrait=False) == s.VIDEO_STYLE
    assert s.style_for_format(SHORTS, "landscape") == s.VIDEO_STYLE  # round trip
    assert s.style_for_format(s.VIDEO_STYLE, "landscape", clips_portrait=True) == s.VIDEO_STYLE
    with pytest.raises(ValueError):
        s.style_for_format(s.VIDEO_STYLE, "square")


def test_shorts_overscan_and_gpu_command():
    assert s.overscan_margins(1080, 1920) == (4, 8)
    plan = s.plan_clips([clip(w=704, h=1280)], 30.0, SHORTS)
    assert (plan.out_w, plan.out_h) == (1080, 1920)
    cmd = build(plan, "gpu_overscan_canvas")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "-crop 14x14x0x0" in " ".join(cmd)
    assert "scale_cuda=w=1088:h=1936" in graph and "overlay_cuda=x=-4:y=-8" in graph
    assert any(a.startswith("color=c=black:s=1080x1920") for a in cmd)


def test_shorts_text_stays_in_the_safe_area():
    font = s.ImageFont.truetype(str(s.FONT_PATH), SHORTS.font_size)
    long = ("Reason can't lift the veil of the unknowable, the Initiates said, but it can tell us "
            "certain things the mind is compelled to accept.")
    card = s.render_card(long, font, SHORTS, transparent=True)
    assert card.size == (1080, 1920)
    left, top, right, bottom = card.getchannel("A").point(lambda v: 255 if v > 200 else 0).getbbox()
    assert left >= 100 and right <= 980  # clear of the edges and the right-hand Shorts buttons
    assert bottom < 1500  # above the Shorts title / channel area


def test_shorts_phrases_sit_at_the_bottom_above_the_shorts_title_area():
    style = s.shorts_phrase_style(s.VIDEO_STYLE)
    font = s.ImageFont.truetype(str(s.FONT_PATH), style.font_size)
    one = s.render_card("Reason", font, style, transparent=True)
    two = s.render_card("the veil of the unknowable,", font, style, transparent=True)
    box1 = one.getchannel("A").point(lambda v: 255 if v > 200 else 0).getbbox()
    box2 = two.getchannel("A").point(lambda v: 255 if v > 200 else 0).getbbox()
    assert 1400 < box1[3] < 1500 and abs(box1[3] - box2[3]) < 15  # same bottom line; two lines grow upward
    assert box2[1] < box1[1]
    assert box2[0] > 140 and box2[2] < 930  # clear of the right-hand Shorts buttons


def test_shorts_default_to_no_tint():
    assert s.default_tint_opacity(short=True) == 0.0
    assert s.default_tint_opacity(short=False) == s.VIDEO_STYLE.tint_opacity


def test_bottom_position_sits_near_the_bottom_and_grows_upward():
    style = s.bottom_style(s.VIDEO_STYLE)
    font = s.ImageFont.truetype(str(s.FONT_PATH), style.font_size)
    one = s.render_card("Reason can't lift the veil.", font, style, transparent=True)
    two = s.render_card("Reason can't lift the veil of the unknowable, the Initiates said, but it "
                        "can tell us certain things.", font, style, transparent=True)
    box1 = one.getchannel("A").point(lambda v: 255 if v > 200 else 0).getbbox()
    box2 = two.getchannel("A").point(lambda v: 255 if v > 200 else 0).getbbox()
    assert one.size == (1920, 1080)
    assert 940 < box1[3] < 1010 and abs(box1[3] - box2[3]) < 15  # same bottom line, inside title-safe
    assert box2[1] < box1[1] - 60  # the second line goes above, not below


def test_bottom_position_leaves_shorts_alone():
    shorts = s.shorts_phrase_style(s.VIDEO_STYLE)
    assert s.bottom_style(shorts) == shorts
    assert s.bottom_style(s.VIDEO_STYLE).text_bottom == s.LANDSCAPE_BOTTOM


def test_review_cards_label_each_stretch_with_its_clip():
    clips = [clip("clip0001_seed11.mp4", dur=4.0), clip("clip0002_seed22(2).mp4", dur=3.0)]
    cues = [s.Cue(1.0, 5.0, "First line."), s.Cue(5.5, 6.5, "Second line.")]
    cards = s.review_cards(cues, clips, total=8.0)
    assert [tuple(c) for c in cards] == [
        (0.0, 1.0, "", "clip0001"),
        (1.0, 4.0, "First line.", "clip0001"),
        (4.0, 5.0, "First line.", "clip0002"),  # the cue goes on, the clip changes
        (5.0, 5.5, "", "clip0002"),
        (5.5, 6.5, "Second line.", "clip0002"),
        (6.5, 7.0, "", "clip0002"),
        (7.0, 8.0, "", "clip0002 (held)"),  # past the clips, the last frame is held
    ]


def test_review_cards_without_a_take_name_use_the_file_name():
    assert s.review_cards([], [clip("intro.mp4", dur=2.0)], total=2.0) == [s.Card(0.0, 2.0, "", "intro")]


def test_stamp_label_draws_in_the_top_left_corner_only():
    style = s.VIDEO_STYLE
    card = s.render_card("", s.ImageFont.truetype(str(s.FONT_PATH), style.font_size), style, transparent=True)
    stamped = s.stamp_label(card, "clip0037", style)
    assert stamped.size == card.size and stamped.mode == card.mode
    box = ImageChops.difference(card, stamped).getbbox()  # (left, top, right, bottom) of what changed
    assert box is not None and box[2] < style.width // 4 and box[3] < style.height // 8


def test_cards_with_labels_are_stamped(tmp_path):
    stamped = []
    s.build_card_timeline(
        [s.Card(0.0, 1.0, "Hi.", "clip0001")], 24, 1.0, tmp_path,
        lambda text: s.Image.new("RGBA", (8, 8)), stamp=lambda img, label: stamped.append(label) or img,
    )
    assert stamped == ["clip0001"]
