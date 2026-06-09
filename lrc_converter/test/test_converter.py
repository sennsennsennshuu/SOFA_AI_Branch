"""Tests for LRC/SRT/VTT converter (TDD Phase 1)"""
import sys
sys.path.insert(0, "I:/Chaos_extend_solo/SOFA_AI-main")
from lrc_converter.converter import (
    LyricLine, parse_lrc, parse_srt, parse_vtt,
    to_lrc, to_srt, to_vtt, lyrics_to_lab
)


# ═══ T1-RED: parse_lrc ═══
LRC_SAMPLE = """[ar:GReeeeN]
[ti:キセキ]
[00:21.54]明日今日よりも好きになれる
[00:26.84]溢れる想いが止まらない
[00:31.75]今もこんなに好きでいるのに
[00:37.47]言葉に出来ない
[00:42.60]君のくれた日々が積み重なり
"""

def test_parse_lrc_basic():
    lines, meta = parse_lrc(LRC_SAMPLE)
    assert len(lines) == 5
    assert lines[0].start_ms == 21540
    assert lines[0].text == "明日今日よりも好きになれる"
    assert lines[4].start_ms == 42600
    assert lines[4].text == "君のくれた日々が積み重なり"

def test_parse_lrc_metadata():
    _, meta = parse_lrc(LRC_SAMPLE)
    assert meta["artist"] == "GReeeeN"
    assert meta["title"] == "キセキ"

def test_parse_lrc_empty():
    lines, meta = parse_lrc("")
    assert lines == []


# ═══ T2-RED: parse_srt ═══
SRT_SAMPLE = """1
00:00:21,540 --> 00:00:26,840
明日今日よりも好きになれる

2
00:00:26,840 --> 00:00:31,750
溢れる想いが止まらない

3
00:00:31,750 --> 00:00:37,470
今もこんなに好きでいるのに
"""

def test_parse_srt_basic():
    lines, _ = parse_srt(SRT_SAMPLE)
    assert len(lines) == 3
    assert lines[0].start_ms == 21540
    assert lines[0].end_ms == 26840
    assert lines[0].index == 1
    assert lines[0].text == "明日今日よりも好きになれる"

def test_parse_srt_empty():
    lines, _ = parse_srt("")
    assert lines == []


# ═══ T3-RED: parse_vtt ═══
VTT_SAMPLE = """WEBVTT

00:00:21.540 --> 00:00:26.840
明日今日よりも好きになれる

00:00:26.840 --> 00:00:31.750
溢れる想いが止まらない

00:00:31.750 --> 00:00:37.470
今もこんなに好きでいるのに
"""

def test_parse_vtt_basic():
    lines, _ = parse_vtt(VTT_SAMPLE)
    assert len(lines) == 3
    assert lines[0].start_ms == 21540
    assert lines[0].end_ms == 26840
    assert lines[0].text == "明日今日よりも好きになれる"

def test_parse_vtt_empty():
    lines, _ = parse_vtt("")
    assert lines == []


# ═══ T4-RED: to_lrc ═══
def test_to_lrc():
    lines = [
        LyricLine(21540, 26840, "明日今日よりも好きになれる"),
        LyricLine(26840, 31750, "溢れる想いが止まらない"),
        LyricLine(31750, 37470, "今もこんなに好きでいるのに"),
    ]
    out = to_lrc(lines)
    assert "[00:21.54]" in out
    assert "明日今日よりも好きになれる" in out
    assert "溢れる想いが止まらない" in out

def test_to_lrc_preserves_text():
    lines = [LyricLine(0, 0, "こんにちは")]
    out = to_lrc(lines)
    assert "こんにちは" in out


# ═══ T5-RED: to_srt ═══
def test_to_srt():
    lines = [
        LyricLine(21540, 26840, "test1"),
        LyricLine(31750, 37470, "test2"),
    ]
    out = to_srt(lines)
    assert "1\n" in out
    assert "00:00:21,540 --> 00:00:26,840" in out
    assert "2\n" in out


# ═══ T6-RED: to_vtt ═══
def test_to_vtt():
    lines = [
        LyricLine(21540, 26840, "test1"),
        LyricLine(31750, 37470, "test2"),
    ]
    out = to_vtt(lines)
    assert out.startswith("WEBVTT")
    assert "00:00:21.540 --> 00:00:26.840" in out


# ═══ T7-RED: roundtrip ═══
def test_roundtrip_lrc_to_lrc():
    original = LRC_SAMPLE
    lines, meta = parse_lrc(original)
    out = to_lrc(lines, meta)
    reparsed, meta2 = parse_lrc(out)
    assert len(reparsed) == len(lines)
    for a, b in zip(lines, reparsed):
        assert a.text == b.text

def test_roundtrip_lrc_to_srt():
    lines, meta = parse_lrc(LRC_SAMPLE)
    srt_out = to_srt(lines)
    reparsed, _ = parse_srt(srt_out)
    assert len(reparsed) == len(lines)
    for a, b in zip(lines, reparsed):
        assert a.text == b.text


# ═══ T8-RED: lyrics_to_lab ═══
def test_lyrics_to_lab():
    lines = [
        LyricLine(21540, 26840, "明日今日よりも好きになれる"),
        LyricLine(26840, 31750, "溢れる想いが止まらない"),
        LyricLine(31750, 37470, ""),  # empty should be skipped
    ]
    out = lyrics_to_lab(lines)
    assert out == "明日今日よりも好きになれる\n溢れる想いが止まらない"

def test_lyrics_to_lab_empty():
    assert lyrics_to_lab([]) == ""


# ═══ T9: detect_format ═══
def test_detect_format():
    from lrc_converter.converter import detect_format
    assert detect_format("test.lrc") == "lrc"
    assert detect_format("test.srt") == "srt"
    assert detect_format("test.vtt") == "vtt"
    assert detect_format("test.krc") == "krc"
    assert detect_format("test.txt") is None


# ═══ T10: convert auto-detect ═══
def test_convert_lrc_to_srt():
    from lrc_converter.converter import convert
    result = convert(LRC_SAMPLE, "lrc", "srt")
    assert "00:00:21,540 -->" in result
    assert "test2" not in result.lower()
