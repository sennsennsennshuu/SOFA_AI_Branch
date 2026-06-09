"""Five-dimensional ASR x SOFA confidence calculator.

Ported from confidence_framework.py — all [IMPL] functions implemented.
[STUB] interfaces intentionally omitted; bridge.py handles those.
"""

from __future__ import annotations
import json, math, logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════
# 1. Data structures
# ══════════════════════════════════════════════════════════════

@dataclass
class PhonemeInterval:
    phoneme:    str
    start_s:    float
    end_s:      float
    start_fr:   int   = 0
    end_fr:     int   = 0
    C_asr:      float = -1.0
    C_ctc:      float = -1.0
    C_dur:      float = -1.0
    C_boundary: float = -1.0
    C_cif:      float = -1.0
    C_final:    float = -1.0
    flag:       str   = "pending"
    note:       str   = ""

    @property
    def duration_ms(self) -> float:
        return (self.end_s - self.start_s) * 1000.0


@dataclass
class SegmentConfidence:
    wav_path:            str
    C_segment:           float
    C_file_contribution: float
    phonemes:            list[PhonemeInterval]
    has_overlap:         bool = False


# ══════════════════════════════════════════════════════════════
# 2. Configuration
# ══════════════════════════════════════════════════════════════

DEFAULT_WEIGHTS = {
    "w1_asr": 0.25, "w2_ctc": 0.30, "w3_dur": 0.20,
    "w4_boundary": 0.15, "w5_cif": 0.10,
}

LANG_WEIGHTS = {
    "ja": {**DEFAULT_WEIGHTS, "w1_asr": 0.20, "w2_ctc": 0.35},
    "zh": DEFAULT_WEIGHTS,
    "en": {**DEFAULT_WEIGHTS, "w4_boundary": 0.20, "w3_dur": 0.15},
    "zh-yue": DEFAULT_WEIGHTS,
}

THRESHOLDS = {"ok": 0.85, "review": 0.65, "reject": 0.40}

DURATION_TABLE_SINGING = {
    "stop": (50, 300), "fricative": (80, 500), "nasal": (80, 600),
    "vowel": (80, 1500), "flap_dx": (20, 150), "retroflex": (60, 300),
    "schwa": (40, 400), "syllabic": (50, 500), "silence": (50, 1000),
    "semivowel": (40, 400), "unknown": (20, 1500),
}

DURATION_TABLE_SPEECH = {
    "stop": (40, 150), "fricative": (60, 200), "nasal": (60, 200),
    "vowel": (50, 300), "flap_dx": (20, 80), "retroflex": (50, 150),
    "schwa": (30, 150), "syllabic": (40, 200), "silence": (50, 500),
    "semivowel": (30, 200), "unknown": (20, 500),
}

PHONEME_CLASS_MAP = {}
# Stops: use explicit tuples, not string iteration (avoids t/th/f conflict)
for p in ["p","b","d","g","k","P","B","D","G","K"]:
    PHONEME_CLASS_MAP[p] = "stop"
# t/T added separately (not in fricative list)
PHONEME_CLASS_MAP["t"] = "stop"; PHONEME_CLASS_MAP["T"] = "stop"
# Fricatives: explicit list, not string iterate
for p in ["f","v","s","z","sh","zh","ch","jh","th","dh","hh",
          "F","V","SH","ZH","HH","S","Z","CH","JH","TH","DH",
          "x","q","j","r","c"]:
    PHONEME_CLASS_MAP[p] = "fricative"
# Nasals
for p in ["m","n","ng","M","N","NG"]:
    PHONEME_CLASS_MAP[p] = "nasal"
# Vowels
for p in ["AA","AE","AH","AO","AW","AY","EH","ER","EY","IH","IY",
          "OW","OY","UH","UW","UX","IX","a","i","u","e","o","v"]:
    PHONEME_CLASS_MAP[p] = "vowel"
PHONEME_CLASS_MAP["DX"] = "flap_dx"; PHONEME_CLASS_MAP["dx"] = "flap_dx"
PHONEME_CLASS_MAP["DR"] = "retroflex"; PHONEME_CLASS_MAP["TR"] = "retroflex"
PHONEME_CLASS_MAP["dr"] = "retroflex"; PHONEME_CLASS_MAP["tr"] = "retroflex"
PHONEME_CLASS_MAP["AX"] = "schwa"; PHONEME_CLASS_MAP["AXR"] = "schwa"
for p in ["EL","EM","EN","el","em","en"]:
    PHONEME_CLASS_MAP[p] = "syllabic"
for p in ["W","Y","L","R","w","y","l"]:
    PHONEME_CLASS_MAP[p] = "semivowel"
for p in ["AP","SP","pau","sil","SIL","sp","ap",""]:
    PHONEME_CLASS_MAP[p] = "silence"


def phoneme_class(phoneme: str) -> str:
    return PHONEME_CLASS_MAP.get(phoneme, "unknown")


# ══════════════════════════════════════════════════════════════
# 3. ConfidenceCalculator
# ══════════════════════════════════════════════════════════════

class ConfidenceCalculator:
    def __init__(
        self, lang: str = "zh", singing: bool = True,
        beta: float = 0.70, boundary_window: int = 3,
        f0_available: bool = False, weights: Optional[dict] = None,
    ):
        self.lang = lang; self.singing = singing; self.beta = beta
        self.bw = boundary_window; self.f0_available = f0_available
        self.weights = weights or LANG_WEIGHTS.get(lang, DEFAULT_WEIGHTS)
        self.dur_table = DURATION_TABLE_SINGING if singing else DURATION_TABLE_SPEECH

    def _c_asr(self, phoneme: str, asr, token_map: dict) -> float:
        token_idx = token_map.get(phoneme, -1)
        if token_idx < 0 or token_idx >= len(asr.token_probs):
            return 0.5
        p = max(asr.token_probs[token_idx], 1e-6)
        log_min, log_max = math.log(0.01), 0.0
        smooth = (math.log(p) - log_min) / (log_max - log_min)
        smooth = max(0.0, min(1.0, smooth))
        return smooth ** self.beta

    def _c_ctc(self, iv: PhonemeInterval, sofa) -> float:
        P = getattr(sofa, 'ctc_posterior', None)
        if P is None: return 0.5
        t_s, t_e = iv.start_fr, iv.end_fr
        if t_s >= t_e or t_e > P.shape[0]: return 0.5
        ph_idx = sofa.phoneme_vocab.get(iv.phoneme, -1)
        if ph_idx < 0: return 0.3
        if iv.duration_ms > 300:
            margin = int((t_e - t_s) * 0.2)
            t_s += margin; t_e -= margin
            if t_s >= t_e: t_s, t_e = iv.start_fr, iv.end_fr
        p_ph = float(np.mean(P[t_s:t_e, ph_idx]))
        p_bl = float(np.mean(P[t_s:t_e, sofa.blank_idx]))
        return p_ph / (p_ph + p_bl + 1e-8)

    def _c_dur(self, iv: PhonemeInterval) -> float:
        d = iv.duration_ms
        cls = phoneme_class(iv.phoneme)
        d_min, d_max = self.dur_table.get(cls, (20, 1500))
        if d < 15: return 0.0
        if d < d_min: return d / d_min
        if d > d_max * 5: return 0.1
        if d > d_max: return d_max / d
        return 1.0

    def _c_boundary(self, iv, iv_prev, iv_next, sofa) -> float:
        P = getattr(sofa, 'ctc_posterior', None)
        if P is None: return 0.5
        ph_idx = sofa.phoneme_vocab.get(iv.phoneme, -1)
        if ph_idx < 0: return 0.5
        w, T = self.bw, P.shape[0]; scores = []
        if iv_next is not None:
            nx_idx = sofa.phoneme_vocab.get(iv_next.phoneme, -1)
            t_e = iv.end_fr
            if nx_idx >= 0 and t_e > w and t_e + w <= T:
                p_left = float(np.mean(P[t_e-w:t_e, ph_idx]))
                p_right = float(np.mean(P[t_e:t_e+w, nx_idx]))
                p_cross = float(np.mean(P[t_e-w:t_e+w, ph_idx] + P[t_e-w:t_e+w, nx_idx]))
                contrast = (p_left + p_right) / (p_cross + 1e-8)
                scores.append(min(contrast / 2.0, 1.0))
        if iv_prev is not None:
            pv_idx = sofa.phoneme_vocab.get(iv_prev.phoneme, -1)
            t_s = iv.start_fr
            if pv_idx >= 0 and t_s > w and t_s + w <= T:
                p_left = float(np.mean(P[t_s-w:t_s, pv_idx]))
                p_right = float(np.mean(P[t_s:t_s+w, ph_idx]))
                p_cross = float(np.mean(P[t_s-w:t_s+w, pv_idx] + P[t_s-w:t_s+w, ph_idx]))
                contrast = (p_left + p_right) / (p_cross + 1e-8)
                scores.append(min(contrast / 2.0, 1.0))
        return float(np.mean(scores)) if scores else 0.5

    def _c_cif(self, iv: PhonemeInterval, asr) -> float:
        alpha = getattr(asr, 'cif_weights', None)
        if alpha is None: return 0.5
        t_s, t_e = iv.start_fr, iv.end_fr
        if t_s >= t_e or t_e > len(alpha): return 0.5
        a = alpha[t_s:t_e].astype(float)
        s = a.sum()
        if s < 1e-8: return 0.0
        a_norm = a / s
        H = -float(np.sum(a_norm * np.log(a_norm + 1e-8)))
        H_max = math.log(len(a) + 1e-8)
        return max(0.0, 1.0 - H / (H_max + 1e-8))

    @staticmethod
    def _is_silence(audio_segment, threshold_db: float = -60.0) -> bool:
        if audio_segment is None or len(audio_segment) == 0: return True
        rms = float(np.sqrt(np.mean(audio_segment.astype(float) ** 2)))
        if rms < 1e-10: return True
        return 20.0 * math.log10(rms) < threshold_db

    @staticmethod
    def _transition_prior(prev_ph: str, curr_ph: str) -> float:
        stop_set = set("pbdgktPBDGKT")
        return 0.8 if (prev_ph == curr_ph and curr_ph in stop_set) else 1.0

    def score_segment(self, asr, sofa, audio=None, sample_rate=44100,
                      token_map=None, f0_array=None) -> list[PhonemeInterval]:
        token_map = token_map or {}
        ivs = sofa.phoneme_intervals
        w = self.weights
        frame_shift_s = sofa.frame_shift_ms / 1000.0

        for iv in ivs:
            iv.start_fr = int(iv.start_s / frame_shift_s)
            iv.end_fr = max(iv.start_fr + 1, int(iv.end_s / frame_shift_s))

        silence_set = {"AP", "SP", "pau", "sil", "SIL", "sp", "ap", ""}
        prev_ph = ""

        for i, iv in enumerate(ivs):
            if iv.phoneme in silence_set:
                iv.C_final = 1.0; iv.flag = "ok"; iv.note = "silence"; continue

            iv_prev = ivs[i-1] if i > 0 else None
            iv_next = ivs[i+1] if i < len(ivs) - 1 else None

            iv.C_asr = self._c_asr(iv.phoneme, asr, token_map)
            iv.C_ctc = self._c_ctc(iv, sofa)
            iv.C_dur = self._c_dur(iv)
            iv.C_boundary = self._c_boundary(iv, iv_prev, iv_next, sofa)
            iv.C_cif = self._c_cif(iv, asr)

            iv.C_final = (
                w["w1_asr"] * iv.C_asr + w["w2_ctc"] * iv.C_ctc +
                w["w3_dur"] * iv.C_dur + w["w4_boundary"] * iv.C_boundary +
                w["w5_cif"] * iv.C_cif
            )
            iv.C_final *= self._transition_prior(prev_ph, iv.phoneme)
            iv.C_final = max(0.0, min(1.0, iv.C_final))

            if iv.C_final >= THRESHOLDS["ok"]: iv.flag = "ok"
            elif iv.C_final >= THRESHOLDS["review"]: iv.flag = "review"
            else: iv.flag = "reject"
            prev_ph = iv.phoneme

        return ivs


# ══════════════════════════════════════════════════════════════
# 4. Aggregation
# ══════════════════════════════════════════════════════════════

def aggregate_segment(ivs: list[PhonemeInterval], wav_path: str = "") -> SegmentConfidence:
    silence_set = {"AP", "SP", "pau", "sil", "SIL", "sp", "ap", ""}
    scores = [iv.C_final for iv in ivs
              if iv.phoneme not in silence_set and iv.C_final >= 0]
    if not scores:
        return SegmentConfidence(wav_path, 0.0, 0.0, ivs)

    harmonic = len(scores) / sum(1.0 / (s + 1e-8) for s in scores)

    has_overlap = any(
        ivs[i].end_s > ivs[i+1].start_s + 0.002
        for i in range(len(ivs) - 1)
        if ivs[i].phoneme not in silence_set and ivs[i+1].phoneme not in silence_set
    )
    if has_overlap: harmonic *= 0.7

    total_dur = sum(iv.duration_ms for iv in ivs if iv.phoneme not in silence_set)
    return SegmentConfidence(wav_path, round(harmonic, 4),
                              harmonic * total_dur, ivs, has_overlap)


def aggregate_file(segments: list[SegmentConfidence]) -> float:
    total_weight = sum(sum(iv.duration_ms for iv in seg.phonemes) for seg in segments)
    if total_weight < 1e-6: return 0.0
    weighted_sum = sum(seg.C_file_contribution for seg in segments)
    return round(weighted_sum / total_weight, 4)


# ══════════════════════════════════════════════════════════════
# 5. Output
# ══════════════════════════════════════════════════════════════

def to_json_report(seg: SegmentConfidence) -> dict:
    return {
        "file": seg.wav_path,
        "C_segment": seg.C_segment,
        "has_overlap": seg.has_overlap,
        "phonemes": [{
            "phoneme": iv.phoneme, "start": round(iv.start_s, 4),
            "end": round(iv.end_s, 4), "C_final": round(iv.C_final, 3),
            "C_asr": round(iv.C_asr, 3), "C_ctc": round(iv.C_ctc, 3),
            "C_dur": round(iv.C_dur, 3), "C_boundary": round(iv.C_boundary, 3),
            "C_cif": round(iv.C_cif, 3), "flag": iv.flag, "note": iv.note,
        } for iv in seg.phonemes],
    }


def save_json_report(seg: SegmentConfidence, out_path: str):
    Path(out_path).write_text(json.dumps(to_json_report(seg), ensure_ascii=False, indent=2), encoding="utf-8")
