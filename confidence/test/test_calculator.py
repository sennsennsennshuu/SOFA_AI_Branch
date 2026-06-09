"""TDD Phase 1: calculator.py unit tests"""
import sys
sys.path.insert(0, "I:/Chaos_extend_solo/SOFA_AI-main")

import math
import numpy as np
from confidence.calculator import (
    PhonemeInterval,
    phoneme_class,
    PHONEME_CLASS_MAP,
    DURATION_TABLE_SINGING,
    DURATION_TABLE_SPEECH,
    DEFAULT_WEIGHTS,
    THRESHOLDS,
    ConfidenceCalculator,
    aggregate_segment,
    aggregate_file,
    SegmentConfidence,
)

# ═══ T1-RED: phoneme_class ═══
def test_phoneme_class_stops():
    assert phoneme_class("p") == "stop"
    assert phoneme_class("b") == "stop"
    assert phoneme_class("t") == "stop"
    assert phoneme_class("d") == "stop"
    assert phoneme_class("k") == "stop"
    assert phoneme_class("g") == "stop"

def test_phoneme_class_vowels():
    assert phoneme_class("AA") == "vowel"
    assert phoneme_class("a") == "vowel"
    assert phoneme_class("i") == "vowel"

def test_phoneme_class_fricatives():
    assert phoneme_class("f") == "fricative"
    assert phoneme_class("s") == "fricative"

def test_phoneme_class_unknown():
    assert phoneme_class("xyz_not_a_phoneme") == "unknown"

def test_phoneme_class_nasals():
    assert phoneme_class("m") == "nasal"
    assert phoneme_class("n") == "nasal"

def test_phoneme_class_silence():
    assert phoneme_class("AP") == "silence"
    assert phoneme_class("SP") == "silence"
    assert phoneme_class("pau") == "silence"
    assert phoneme_class("sil") == "silence"


# ═══ T2-RED: C_dur ═══
def test_c_dur_normal():
    calc = ConfidenceCalculator(lang="zh", singing=True)
    iv = PhonemeInterval(phoneme="AA", start_s=0.0, end_s=0.15)  # 150ms, vowel d_max=1500ms
    result = calc._c_dur(iv)
    assert result == 1.0, f"Expected 1.0 for 150ms vowel, got {result}"

def test_c_dur_too_short():
    calc = ConfidenceCalculator(lang="zh", singing=True)
    iv = PhonemeInterval(phoneme="AA", start_s=0.0, end_s=0.010)  # 10ms < 15ms
    result = calc._c_dur(iv)
    assert result == 0.0, f"Expected 0.0 for < 15ms, got {result}"

def test_c_dur_below_min():
    calc = ConfidenceCalculator(lang="zh", singing=True)
    iv = PhonemeInterval(phoneme="AA", start_s=0.0, end_s=0.040)  # 40ms, below d_min=80ms
    result = calc._c_dur(iv)
    assert 0.4 < result < 0.6, f"Expected ~0.5 for 40ms vowel, got {result}"

def test_c_dur_above_max():
    calc = ConfidenceCalculator(lang="zh", singing=True)
    iv = PhonemeInterval(phoneme="AA", start_s=0.0, end_s=2.0)  # 2000ms, above d_max=1500ms
    result = calc._c_dur(iv)
    assert result < 1.0 and result > 0.0, f"Expected < 1.0 for above max, got {result}"


# https://github.com/python/cpython/issues/99753 - type() issue
from types import SimpleNamespace


# ═══ T3-RED: C_asr ═══
def test_c_asr_basic():
    asr = SimpleNamespace(tokens=['a', 'i'], token_probs=[0.85, 0.75], cif_weights=None)
    token_map = {'h': 0, 'a': 0, 'i': 1}
    calc = ConfidenceCalculator(lang="zh", singing=True, beta=0.7)
    result = calc._c_asr('a', asr, token_map)
    assert 0.0 <= result <= 1.0, f"Expected in [0,1], got {result}"

def test_c_asr_no_mapping():
    asr = SimpleNamespace(tokens=['k'], token_probs=[0.9], cif_weights=None)
    token_map = {}
    calc = ConfidenceCalculator(lang="zh", singing=True)
    result = calc._c_asr('h', asr, token_map)
    assert result == 0.5, f"Expected 0.5 for no mapping, got {result}"

def test_c_asr_beta_stretch():
    asr = SimpleNamespace(tokens=['a'], token_probs=[0.30], cif_weights=None)
    token_map = {'a': 0}
    calc_hi = ConfidenceCalculator(lang="zh", singing=True, beta=0.9)
    calc_lo = ConfidenceCalculator(lang="zh", singing=True, beta=0.5)
    r_hi = calc_hi._c_asr('a', asr, token_map)
    r_lo = calc_lo._c_asr('a', asr, token_map)
    # beta < 1 stretches low probabilities higher
    assert r_lo >= r_hi, f"Lower beta should stretch: lo={r_lo}, hi={r_hi}"


# ═══ T4-RED: C_cif ═══
def test_c_cif_no_weights():
    asr = type('ASR', (), {'cif_weights': None})()
    iv = PhonemeInterval(phoneme="a", start_s=0.0, end_s=0.1, start_fr=0, end_fr=10)
    calc = ConfidenceCalculator(lang="zh")
    result = calc._c_cif(iv, asr)
    assert result == 0.5, f"Expected 0.5 when no cif_weights, got {result}"

def test_c_cif_perfect_concentration():
    T = 50
    alpha = np.zeros(T)
    alpha[28:30] = 1.0  # all weight in 2 frames - highly concentrated
    asr = SimpleNamespace(cif_weights=alpha)
    iv = PhonemeInterval(phoneme="a", start_s=0.0, end_s=0.5, start_fr=25, end_fr=35)
    calc = ConfidenceCalculator(lang="zh")
    result = calc._c_cif(iv, asr)
    # Highly concentrated -> high confidence
    assert result > 0.65, f"Expected > 0.65 for concentrated, got {result}"

def test_c_cif_uniform_distribution():
    T = 100
    alpha = np.ones(T) * 0.1  # uniform
    asr = SimpleNamespace(cif_weights=alpha)
    iv = PhonemeInterval(phoneme="a", start_s=0.0, end_s=1.0, start_fr=0, end_fr=100)
    calc = ConfidenceCalculator(lang="zh")
    result = calc._c_cif(iv, asr)
    # Uniform -> low confidence
    assert result < 0.5, f"Expected < 0.5 for uniform, got {result}"


# ═══ T5-RED: Smoke test ═══
def test_score_segment_smoke():
    """Full pipeline with random data"""
    np.random.seed(42)
    T, V = 200, 30
    blank_idx = 0
    raw = np.random.dirichlet(np.ones(V), size=T)
    ctc_posterior = raw

    vocab = {ph: i for i, ph in enumerate(
        [""] + ["h","a","r","e","k","y","o","u","w","n","i","m","t","s"] +
        ["AX","DX","TR","DR","EL","EM","EN","AP","SP"] + [f"p{j}" for j in range(10)]
    )}

    phonemes_raw = [
        ("AP", 0.00, 0.05), ("h", 0.05, 0.12), ("a", 0.12, 0.30),
        ("r", 0.30, 0.42), ("e", 0.42, 0.65), ("k", 0.65, 0.72),
        ("you", 0.72, 0.95), ("w", 0.95, 1.02), ("a", 1.02, 1.40),
        ("SP", 1.40, 1.50),
    ]

    frame_shift_ms = 10.0
    ivs = [PhonemeInterval(ph, s, e) for ph, s, e in phonemes_raw]

    class ASR: pass
    asr = ASR()
    asr.tokens = ["h", "a", "r", "e", "k", "you", "w"]
    asr.token_probs = [0.82, 0.91, 0.78, 0.85, 0.70, 0.76, 0.80]
    asr.cif_weights = np.random.dirichlet(np.ones(T))
    asr.token_frame_ranges = [(0, 28), (28, 56), (56, 84), (84, 112), (112, 140), (140, 168), (168, 200)]

    class SOFA: pass
    sofa = SOFA()
    sofa.phoneme_intervals = ivs
    sofa.ctc_posterior = ctc_posterior
    sofa.blank_idx = blank_idx
    sofa.phoneme_vocab = vocab
    sofa.frame_shift_ms = frame_shift_ms

    token_map = {"h":0, "a":1, "r":2, "e":3, "k":4, "you":5, "w":6}

    audio = np.random.randn(int(1.5 * 44100)).astype(np.float32) * 0.05

    calc = ConfidenceCalculator(lang="zh", singing=True, f0_available=False)
    result_ivs = calc.score_segment(asr, sofa, audio, 44100, token_map)

    # Verify all phonemes have C_final filled
    for iv in result_ivs:
        assert iv.C_final != -1.0, f"Phoneme {iv.phoneme} has unset C_final"
        assert 0.0 <= iv.C_final <= 1.0, f"Phoneme {iv.phoneme} C_final={iv.C_final} not in [0,1]"
        assert iv.flag in ("ok", "review", "reject"), f"Phoneme {iv.phoneme} flag={iv.flag}"

    # Silences should be ok with C_final=1.0
    assert result_ivs[0].flag == "ok" and result_ivs[0].phoneme == "AP"
    assert result_ivs[9].flag == "ok" and result_ivs[9].phoneme == "SP"

    # Aggregate
    seg = aggregate_segment(result_ivs, "test.wav")
    assert 0.0 <= seg.C_segment <= 1.0, f"C_segment={seg.C_segment} not in [0,1]"
    file_score = aggregate_file([seg, seg])
    assert 0.0 <= file_score <= 1.0


# ═══ T6-RED: aggregate_segment ═══
def test_aggregate_segment_all_ok():
    iv = PhonemeInterval(phoneme="a", start_s=0.0, end_s=0.1)
    iv.C_final = 0.9; iv.flag = "ok"
    iv2 = PhonemeInterval(phoneme="e", start_s=0.1, end_s=0.2)
    iv2.C_final = 0.9; iv2.flag = "ok"
    seg = aggregate_segment([iv, iv2], "test.wav")
    assert seg.C_segment > 0.85, f"All ok should give high score, got {seg.C_segment}"

def test_aggregate_segment_mixed():
    """One bad phoneme pulls down harmonic mean"""
    iv = PhonemeInterval(phoneme="a", start_s=0.0, end_s=0.1)
    iv.C_final = 0.95; iv.flag = "ok"
    iv2 = PhonemeInterval(phoneme="e", start_s=0.1, end_s=0.2)
    iv2.C_final = 0.1; iv2.flag = "reject"
    seg = aggregate_segment([iv, iv2], "test.wav")
    assert seg.C_segment < 0.4, f"One very bad should pull down, got {seg.C_segment}"


# ═══ T7-RED: aggregate_file ═══
def test_aggregate_file_weighted():
    """Long segment with same score should dominate"""
    iv1 = PhonemeInterval(phoneme="a", start_s=0.0, end_s=1.0)  # 1000ms
    iv1.C_final = 0.8; iv1.flag = "ok"
    iv2 = PhonemeInterval(phoneme="b", start_s=0.0, end_s=0.1)  # 100ms
    iv2.C_final = 0.2; iv2.flag = "reject"
    seg1 = aggregate_segment([iv1], "a.wav")
    seg2 = aggregate_segment([iv2], "b.wav")
    result = aggregate_file([seg1, seg2])
    # seg1 dominates with 10x weight
    assert result > 0.7, f"Long seg should dominate, got {result}"


# ═══ T8-RED: overlap_penalty ═══
def test_overlap_penalty():
    iv1 = PhonemeInterval(phoneme="a", start_s=0.0, end_s=0.5)
    iv1.C_final = 0.9; iv1.flag = "ok"
    iv2 = PhonemeInterval(phoneme="e", start_s=0.4, end_s=0.8)  # overlap with iv1 by 0.1s
    iv2.C_final = 0.9; iv2.flag = "ok"
    seg = aggregate_segment([iv1, iv2], "test.wav")
    assert seg.has_overlap, "Should detect overlap"
    assert seg.C_segment < 0.9, f"Overlap penalty should reduce score, got {seg.C_segment}"
