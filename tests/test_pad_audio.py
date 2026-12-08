import shutil
import subprocess

import pytest

import pad_audio
import retime
from normalize_audio import probe_audio


def test_quiet_edges_from_pauses():
    # 0.4 s of room tone, speech, a pause between sentences, speech, then 1.2 s to the end
    pauses = [(0.0, 0.4), (5.0, 5.6), (8.8, float("inf"))]
    assert pad_audio.quiet_edges(pauses, 10.0) == (0.4, pytest.approx(1.2))
    # starts and ends on speech: no quiet at either end
    assert pad_audio.quiet_edges([(5.0, 5.6)], 10.0) == (0.0, 0.0)
    assert pad_audio.quiet_edges([], 10.0) == (0.0, 0.0)
    # silent throughout
    assert pad_audio.quiet_edges([(0.0, float("inf"))], 3.0) == (3.0, 3.0)


def test_quiet_already_in_the_recording_counts():
    assert pad_audio.padding_needed(0.4, 1.2, 1.0, 2.0) == (pytest.approx(0.6), pytest.approx(0.8))
    assert pad_audio.padding_needed(3.0, 5.0, 1.0, 2.0) == (0.0, 0.0)
    assert pad_audio.padding_needed(0.0, 0.0, 0.0, 0.0) == (0.0, 0.0)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_pads_a_recording_to_the_gaps(tmp_path):
    src = tmp_path / "narration.wav"
    # 0.3 s of silence, 2 s of tone, 0.5 s of silence
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=2:sample_rate=48000",
         "-af", "adelay=delays=300:all=1,apad=pad_dur=0.5", "-c:a", "pcm_s24le", str(src)],
        check=True,
    )
    dst = tmp_path / "padded.wav"
    added_start, added_end, speech_start = pad_audio.pad(src, dst, start_gap=1.0, end_gap=2.0)
    assert added_start == pytest.approx(0.7, abs=0.03)
    assert speech_start == pytest.approx(1.0, abs=0.03)
    assert added_end == pytest.approx(1.5, abs=0.03)
    duration, _ = probe_audio(dst)
    assert duration == pytest.approx(2.8 + added_start + added_end, abs=0.02)
    lead, trail = pad_audio.quiet_edges(retime.detect_pauses(dst, duration=duration), duration)
    assert lead == pytest.approx(1.0, abs=0.03)
    assert trail == pytest.approx(2.0, abs=0.03)

    # Padding the padded file again adds nothing
    again = tmp_path / "again.wav"
    padding = pad_audio.pad(dst, again, start_gap=1.0, end_gap=2.0)
    assert (padding.added_start, padding.added_end) == (0.0, 0.0)
    assert padding.speech_start == pytest.approx(speech_start, abs=0.001)
    assert again.read_bytes() == dst.read_bytes()


def test_a_gap_short_by_a_hair_is_left_alone():
    assert pad_audio.padding_needed(0.99, 1.98, 1.0, 2.0) == (0.0, 0.0)
