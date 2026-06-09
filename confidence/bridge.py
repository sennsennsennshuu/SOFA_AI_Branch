"""Bridge: STUB interface implementations connecting pipeline outputs to confidence calculator.

Implements 3 required interfaces:
  parse_asr_output()  → read .lab files
  parse_sofa_output() → read TextGrid phones tier
  build_token_map()   → token-to-phoneme alignment

Plus: delete_low_confidence_segments() for file cleanup.
"""

from pathlib import Path
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def parse_lab_file(lab_path: str) -> list[dict]:
    """Read a .lab file and return list of {surface, tokens, start, end} dicts.

    .lab format (tab-separated):
        今日<TAB>k o n n i ch i w a
        明日<TAB>a sh i t a
    """
    results = []
    try:
        lines = Path(lab_path).read_text(encoding='utf-8').strip().splitlines()
    except (FileNotFoundError, UnicodeDecodeError):
        return results

    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        surface = parts[0] if len(parts) >= 1 else ""
        tokens = parts[1].split() if len(parts) >= 2 else parts[0].split()
        results.append({
            "surface": surface,
            "tokens": tokens,
            "start": 0.0,  # .lab files don't carry timestamps
            "end": 0.0,
        })
    return results


def parse_textgrid_phones(tg_path: str) -> list[dict]:
    """Read a TextGrid file and extract phoneme intervals from the 'phones' tier.

    Returns list of {phoneme, start_s, end_s} dicts.
    Falls back to any tier containing 'phone' in name if exact match not found.
    """
    try:
        content = Path(tg_path).read_text(encoding='utf-8')
    except (FileNotFoundError, UnicodeDecodeError):
        return []

    # Simple TextGrid parser for the "long" TextGrid format
    phones = []
    lines = content.splitlines()

    # Find the phones tier
    in_phones_tier = False
    in_intervals = False
    interval_count = 0
    current_interval = {}
    found_tiers = {}

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Track current tier name
        if 'name = "' in line or "name = '" in line:
            tier_name = line.split('"')[1] if '"' in line else line.split("'")[1] if "'" in line else ""
            found_tiers[tier_name] = True
            in_phones_tier = ("phone" in tier_name.lower())
            in_intervals = False
            current_interval = {}
        elif in_phones_tier and 'intervals: size' in line and 'item [' not in line:
            try:
                interval_count = int(line.split('=')[1].strip())
            except (ValueError, IndexError):
                interval_count = 0
            in_intervals = True
            i += 1
            continue

        if in_phones_tier and in_intervals:
            if 'xmin =' in line and 'text =' not in line and 'xmax' not in line:
                try:
                    current_interval['xmin'] = float(line.split('=')[1].strip())
                except (ValueError, IndexError):
                    pass
            elif 'xmax =' in line and 'text' not in line:
                try:
                    current_interval['xmax'] = float(line.split('=')[1].strip())
                except (ValueError, IndexError):
                    pass
            elif 'text =' in line:
                text = line.split('"')[1] if '"' in line else (line.split("'")[1] if "'" in line else line.split('=')[1].strip())
                current_interval['text'] = text.strip('"').strip("'").strip()
                # Finalize this interval
                if 'xmin' in current_interval and 'xmax' in current_interval:
                    phones.append({
                        "phoneme": current_interval.get('text', ''),
                        "start_s": current_interval['xmin'],
                        "end_s": current_interval['xmax'],
                    })
                current_interval = {}
            # Stop when we've read all intervals and hit next tier
            elif 'item [' in line and 'class =' in line:
                in_phones_tier = False
                in_intervals = False

        i += 1

    return phones


def build_token_map(
    asr_tokens: list[dict],
    phone_intervals: list,
) -> dict[str, int]:
    """Build phoneme → token index mapping via temporal overlap.

    For each phoneme, find the ASR token whose time range overlaps most.
    If no overlap, map to nearest token.
    """
    from confidence.calculator import PhonemeInterval

    token_map = {}
    if not asr_tokens:
        return token_map

    # Normalize phone intervals
    if all(isinstance(p, PhonemeInterval) for p in phone_intervals):
        phones = [{"phoneme": p.phoneme, "start_s": p.start_s, "end_s": p.end_s}
                  for p in phone_intervals]
    else:
        phones = phone_intervals

    for ph in phones:
        ph_start = ph["start_s"] if isinstance(ph, dict) else ph.start_s
        ph_end = ph["end_s"] if isinstance(ph, dict) else ph.end_s
        ph_name = ph["phoneme"] if isinstance(ph, dict) else ph.phoneme

        best_idx = -1
        best_overlap = 0.0

        for ti, token in enumerate(asr_tokens):
            t_start = token.get("start", 0.0)
            t_end = token.get("end", 0.0)
            # Compute overlap
            overlap_start = max(ph_start, t_start)
            overlap_end = min(ph_end, t_end)
            if overlap_end > overlap_start:
                overlap = overlap_end - overlap_start
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = ti

        if best_idx >= 0:
            token_map[ph_name] = best_idx
        elif ph_name not in token_map:
            # No overlap: map to nearest token index
            token_map[ph_name] = 0

    return token_map


def compute_confidence_for_segment(
    lab_path: str,
    textgrid_path: str,
    wav_name: str = "",
    lang: str = "zh",
    singing: bool = True,
    include_ctc: bool = False,
) -> Optional:
    """Full pipeline for one VAD segment: .lab + TextGrid → SegmentConfidence.

    Returns SegmentConfidence or None on failure.
    """
    from confidence.calculator import (
        PhonemeInterval, ConfidenceCalculator, aggregate_segment
    )

    # Parse ASR
    asr_tokens = parse_lab_file(lab_path)
    if not asr_tokens:
        logger.warning("Empty lab file: %s", lab_path)
        return None

    # Parse SOFA
    phones_raw = parse_textgrid_phones(textgrid_path)
    if not phones_raw:
        logger.warning("No phones tier in: %s", textgrid_path)
        return None

    # ASRResult stub: token-level probs are not available, use default 0.7
    class ASRStub:
        pass
    asr = ASRStub()
    all_tokens = []
    for entry in asr_tokens:
        all_tokens.extend(entry["tokens"])
    asr.tokens = all_tokens
    asr.token_probs = [0.7] * len(all_tokens)
    asr.cif_weights = None  # Not available from .lab

    # Build SOFA stub
    class SOFAStub:
        pass
    sofa = SOFAStub()
    ivs = [PhonemeInterval(p["phoneme"], p["start_s"], p["end_s"]) for p in phones_raw]
    sofa.phoneme_intervals = ivs
    sofa.ctc_posterior = None  # Not available from files
    sofa.blank_idx = 0
    sofa.phoneme_vocab = {}
    sofa.frame_shift_ms = 10.0

    # Build token map
    token_map = build_token_map(asr_tokens, ivs)

    # Calculate
    calc = ConfidenceCalculator(lang=lang, singing=singing)
    result_ivs = calc.score_segment(asr, sofa, token_map=token_map)

    # Aggregate
    seg = aggregate_segment(result_ivs, wav_name or Path(lab_path).stem)
    return seg


def delete_low_confidence_segments(
    opt_dir: str,
    threshold: float,
    segments: list,
) -> list[str]:
    """Delete VAD segments with C_segment < threshold and their associated files.

    Removes: segments/*.wav, segments/*.lab, TextGrid/*.TextGrid (or legacy segments/TextGrid/)

    Returns list of deleted segment stems.
    """
    base = Path(opt_dir)
    deleted = []

    for seg in segments:
        if seg.C_segment < threshold:
            stem = Path(seg.wav_path).stem
            # Delete wav (flat: segments/{stem}.wav)
            wav = base / "segments" / f"{stem}.wav"
            if wav.exists():
                wav.unlink()
            # Delete .lab (flat: segments/{stem}.lab)
            lab = base / "segments" / f"{stem}.lab"
            if lab.exists():
                lab.unlink()
            # Delete .TextGrid (new: TextGrid/ ; legacy: segments/TextGrid/)
            for tg_dir in [base / "TextGrid", base / "segments" / "TextGrid"]:
                if tg_dir.exists():
                    for tg in tg_dir.glob(f"{stem}*.TextGrid"):
                        tg.unlink()
            # Delete .htk (opt/name/htk/)
            htk_dir = base / "htk"
            if htk_dir.exists():
                for ht in htk_dir.glob(f"{stem}*.htk"):
                    ht.unlink()
            deleted.append(stem)
            logger.info("Deleted low-confidence segment: %s (C=%.3f < %.2f)",
                        stem, seg.C_segment, threshold)

    # Clean up empty TextGrid dirs in segments/
    legacy_tg = base / "segments" / "TextGrid"
    if legacy_tg.exists():
        try:
            remaining = list(legacy_tg.glob("*.TextGrid"))
            if not remaining:
                import shutil
                shutil.rmtree(str(legacy_tg), ignore_errors=True)
        except Exception:
            pass

    return deleted
