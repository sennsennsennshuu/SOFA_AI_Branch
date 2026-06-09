"""TDD Phase 3-4: bridge.py unit tests + delete functionality"""
import sys
sys.path.insert(0, "I:/Chaos_extend_solo/SOFA_AI-main")

import json, tempfile, shutil
from pathlib import Path
from confidence.bridge import (
    parse_lab_file, parse_textgrid_phones, build_token_map,
    delete_low_confidence_segments, compute_confidence_for_segment,
)
from confidence.calculator import PhonemeInterval, SegmentConfidence


# ═══ T9-RED: parse_lab_file ═══
def test_parse_lab_file():
    lab_content = "今日\tk o n n i ch i w a\n明日\ta sh i t a\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.lab', delete=False, encoding='utf-8') as f:
        f.write(lab_content)
        lab_path = f.name

    try:
        result = parse_lab_file(lab_path)
        assert len(result) == 2  # 2 lines
        assert result[0]["surface"] == "今日"
        assert result[0]["tokens"] == ["k","o","n","n","i","ch","i","w","a"]
        assert result[1]["surface"] == "明日"
        assert result[1]["tokens"] == ["a","sh","i","t","a"]
    finally:
        Path(lab_path).unlink(missing_ok=True)


def test_parse_lab_file_empty():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.lab', delete=False, encoding='utf-8') as f:
        f.write("")
        lab_path = f.name
    try:
        result = parse_lab_file(lab_path)
        assert result == []
    finally:
        Path(lab_path).unlink(missing_ok=True)


# ═══ T10-RED: parse_textgrid_phones ═══
def test_parse_textgrid_phones():
    """Test reading phones tier from a TextGrid file"""
    textgrid_content = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0.0
xmax = 1.5
tiers? <exists>
size = 4
item []:
    item [1]:
        class = "IntervalTier"
        name = "lyrics"
        xmin = 0.0
        xmax = 1.5
        intervals: size = 2
        intervals [1]:
            xmin = 0.0
            xmax = 0.7
            text = "ohayou"
        intervals [2]:
            xmin = 0.7
            xmax = 1.5
            text = "gozaimasu"
    item [2]:
        class = "IntervalTier"
        name = "words"
        xmin = 0.0
        xmax = 1.5
        intervals: size = 1
        intervals [1]:
            xmin = 0.0
            xmax = 1.5
            text = "test"
    item [3]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0.0
        xmax = 1.5
        intervals: size = 3
        intervals [1]:
            xmin = 0.0
            xmax = 0.12
            text = "h"
        intervals [2]:
            xmin = 0.12
            xmax = 0.30
            text = "a"
        intervals [3]:
            xmin = 0.30
            xmax = 0.50
            text = "AP"
    item [4]:
        class = "IntervalTier"
        name = "conf"
        xmin = 0.0
        xmax = 1.5
        intervals: size = 1
        intervals [1]:
            xmin = 0.0
            xmax = 1.5
            text = ""
'''
    with tempfile.NamedTemporaryFile(mode='w', suffix='.TextGrid', delete=False, encoding='utf-8') as f:
        f.write(textgrid_content)
        tg_path = f.name

    try:
        result = parse_textgrid_phones(tg_path)
        assert len(result) == 3, f"Expected 3 phones, got {len(result)}"
        assert result[0]["phoneme"] == "h"
        assert result[0]["start_s"] == 0.0
        assert result[0]["end_s"] == 0.12
        assert result[1]["phoneme"] == "a"
        assert result[2]["phoneme"] == "AP"
    finally:
        Path(tg_path).unlink(missing_ok=True)


# ═══ T11-RED: build_token_map ═══
def test_build_token_map():
    asr_tokens = [
        {"surface": "日", "tokens": ["n","i"], "start": 0.0, "end": 0.5},
        {"surface": "本", "tokens": ["h","o","n"], "start": 0.5, "end": 1.0},
    ]
    phones = [
        PhonemeInterval("n", 0.0, 0.2),  # overlaps token 0
        PhonemeInterval("i", 0.2, 0.4),  # overlaps token 0
        PhonemeInterval("h", 0.5, 0.7),  # overlaps token 1
        PhonemeInterval("o", 0.7, 0.85), # overlaps token 1
        PhonemeInterval("n", 0.85, 1.0), # overlaps token 1
    ]
    # phones use PhonemeInterval from module import
    token_map = build_token_map(asr_tokens, phones)
    assert "n" in token_map
    assert "h" in token_map
    assert "o" in token_map
    assert token_map["n"] == 1  # last n (0.85-1.0) overlaps token 1


# ═══ T12-RED: delete_low_confidence_segments ═══
def test_delete_low_confidence_segments():
    """Test deletion logic with temporary directory"""
    import tempfile
    tmpdir = Path(tempfile.mkdtemp())
    try:
        # Create mock opt directory structure (flat segments)
        (tmpdir / "segments").mkdir()
        (tmpdir / "segments" / "TextGrid").mkdir(parents=True)

        for stem in ["seg_0001", "seg_0002", "seg_0003"]:
            (tmpdir / "segments" / f"{stem}.wav").touch()
            (tmpdir / "segments" / f"{stem}.lab").touch()
            (tmpdir / "segments" / "TextGrid" / f"{stem}.TextGrid").touch()

        segs = [
            SegmentConfidence("seg_0001.wav", 0.42, 0, []),  # below 0.45 -> delete
            SegmentConfidence("seg_0002.wav", 0.88, 0, []),  # above -> keep
            SegmentConfidence("seg_0003.wav", 0.35, 0, []),  # below -> delete
        ]

        deleted = delete_low_confidence_segments(tmpdir, 0.45, segs)
        assert len(deleted) == 2
        assert "seg_0001" in deleted
        assert "seg_0003" in deleted

        # Verify files are gone
        assert not (tmpdir / "segments" / "seg_0001.wav").exists()
        assert not (tmpdir / "segments" / "seg_0001.lab").exists()
        assert not (tmpdir / "segments" / "TextGrid" / "seg_0001.TextGrid").exists()
        assert (tmpdir / "segments" / "seg_0002.wav").exists()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ═══ T13: compute_confidence_for_segment (integration) ═══
def test_compute_confidence_integration():
    """Full pipeline: lab + textgrid → confidence"""
    lab_content = "今日\tk o n\n明日\ta sh i\n"
    textgrid_content = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0.0
xmax = 1.0
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0.0
        xmax = 1.0
        intervals: size = 4
        intervals [1]:
            xmin = 0.0
            xmax = 0.1
            text = "AP"
        intervals [2]:
            xmin = 0.1
            xmax = 0.3
            text = "k"
        intervals [3]:
            xmin = 0.3
            xmax = 0.6
            text = "o"
        intervals [4]:
            xmin = 0.6
            xmax = 0.8
            text = "n"
'''
    tmpdir = Path(tempfile.mkdtemp())
    try:
        (tmpdir / "lab").mkdir()
        (tmpdir / "textgrid").mkdir()
        (tmpdir / "lab" / "test.lab").write_text(lab_content, encoding='utf-8')
        (tmpdir / "textgrid" / "test.TextGrid").write_text(textgrid_content, encoding='utf-8')

        seg = compute_confidence_for_segment(
            str(tmpdir / "lab" / "test.lab"),
            str(tmpdir / "textgrid" / "test.TextGrid"),
            "test.wav", lang="zh", singing=True, include_ctc=False
        )
        assert seg is not None
        assert seg.C_segment > 0.0, f"C_segment should be > 0, got {seg.C_segment}"
        assert len(seg.phonemes) == 4
        # AP (silence) should be ok
        assert seg.phonemes[0].flag == "ok"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
