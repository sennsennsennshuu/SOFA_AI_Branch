"""LRC/SRT/VTT/KRC lyrics format converter.

All formats parsed into LyricLine IR, then output to any target format.
"""
from __future__ import annotations
import re, subprocess, zlib, hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class LyricLine:
    start_ms: int       # start time in milliseconds
    end_ms:   int = 0   # end time (SRT/VTT), 0 for LRC
    text:     str = ""
    index:    int = 0   # SRT line number


# ══════════════════════════════════════════════════
# Parsers
# ══════════════════════════════════════════════════

def parse_lrc(text: str) -> tuple[list[LyricLine], dict]:
    """Parse LRC text → (lines, metadata dict)"""
    lines: list[LyricLine] = []
    meta: dict = {"title": "", "artist": "", "album": "", "offset_ms": 0}
    tag_map = {"ti": "title", "ar": "artist", "al": "album", "offset": "offset_ms"}

    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue

        # Metadata tags: [ar:Name] [ti:Title]
        m = re.match(r'\[(\w+):(.*)\]', raw)
        if m and m.group(1) in tag_map:
            key = tag_map[m.group(1)]
            val = m.group(2).strip()
            if key == "offset_ms":
                try:
                    meta[key] = int(float(val) * 1000)
                except ValueError:
                    pass
            else:
                meta[key] = val
            continue

        # Timed lines: [mm:ss.xx]text  or  [mm:ss]text
        for m in re.finditer(r'\[(\d+):(\d+(?:\.\d+)?)\]([^\[]*)', raw):
            minutes = int(m.group(1))
            seconds = float(m.group(2))
            text = m.group(3).strip()
            ms = int(minutes * 60000 + seconds * 1000)
            lines.append(LyricLine(start_ms=ms, text=text))

    return lines, meta


def parse_srt(text: str) -> tuple[list[LyricLine], dict]:
    """Parse SRT text → (lines, {})"""
    lines: list[LyricLine] = []
    blocks = re.split(r'\n\n+', text.strip())
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        parts = block.split('\n')
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0].strip())
        except ValueError:
            continue
        # Time line: HH:MM:SS,mmm --> HH:MM:SS,mmm
        time_match = re.match(r'(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)', parts[1])
        if not time_match:
            continue
        start_ms = (int(time_match.group(1)) * 3600 + int(time_match.group(2)) * 60 +
                    int(time_match.group(3))) * 1000 + int(time_match.group(4))
        end_ms = (int(time_match.group(5)) * 3600 + int(time_match.group(6)) * 60 +
                  int(time_match.group(7))) * 1000 + int(time_match.group(8))
        text = ' '.join(parts[2:]).strip()
        lines.append(LyricLine(start_ms=start_ms, end_ms=end_ms, text=text, index=idx))
    return lines, {}


def parse_vtt(text: str) -> tuple[list[LyricLine], dict]:
    """Parse VTT text → (lines, {})"""
    lines: list[LyricLine] = []
    # Remove WEBVTT header + optional metadata
    text = re.sub(r'^WEBVTT.*?\n\n', '', text.strip(), flags=re.DOTALL | re.IGNORECASE)
    # Also remove VTT inline cues like <00:00:21.540><c> text
    blocks = re.split(r'\n\n+', text.strip())
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        # Try VTT timestamp line
        time_match = re.match(r'(\d+):(\d+):(\d+)\.(\d+)\s*-->\s*(\d+):(\d+):(\d+)\.(\d+)', block)
        if time_match:
            start_ms = (int(time_match.group(1)) * 3600 + int(time_match.group(2)) * 60 +
                        int(time_match.group(3))) * 1000 + int(time_match.group(4))
            end_ms = (int(time_match.group(5)) * 3600 + int(time_match.group(6)) * 60 +
                      int(time_match.group(7))) * 1000 + int(time_match.group(8))
            # Text is everything after the timestamp line
            text_part = block[time_match.end():].strip()
            # Strip VTT tags
            text_part = re.sub(r'<[^>]+>', '', text_part)
            lines.append(LyricLine(start_ms=start_ms, end_ms=end_ms, text=text_part))
    return lines, {}


# ══════════════════════════════════════════════════
# Generators
# ══════════════════════════════════════════════════

def _ms_to_lrc(ms: int) -> str:
    return f"[{ms // 60000:02d}:{(ms % 60000) / 1000:05.2f}]"


def _ms_to_srt(ms: int) -> str:
    h = ms // 3600000; ms %= 3600000
    m = ms // 60000; ms %= 60000
    s = ms // 1000; ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ms_to_vtt_time(ms: int) -> str:
    h = ms // 3600000; ms %= 3600000
    m = ms // 60000; ms %= 60000
    s = ms // 1000; ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def to_lrc(lines: list[LyricLine], meta: Optional[dict] = None) -> str:
    """Generate LRC text from LyricLine list"""
    parts = []
    if meta:
        if meta.get("title"):
            parts.append(f"[ti:{meta['title']}]")
        if meta.get("artist"):
            parts.append(f"[ar:{meta['artist']}]")
    for line in lines:
        if line.text:
            parts.append(f"{_ms_to_lrc(line.start_ms)}{line.text}")
    return '\n'.join(parts)


def to_srt(lines: list[LyricLine]) -> str:
    """Generate SRT text from LyricLine list"""
    parts = []
    for i, line in enumerate(lines, 1):
        if not line.text:
            continue
        end_ms = line.end_ms if line.end_ms else line.start_ms + 2000  # default 2s gap
        parts.append(f"{i}")
        parts.append(f"{_ms_to_srt(line.start_ms)} --> {_ms_to_srt(end_ms)}")
        parts.append(line.text)
        parts.append("")  # blank line between entries
    return '\n'.join(parts)


def to_vtt(lines: list[LyricLine]) -> str:
    """Generate WebVTT text from LyricLine list"""
    parts = ["WEBVTT", ""]
    for i, line in enumerate(lines, 1):
        if not line.text:
            continue
        end_ms = line.end_ms if line.end_ms else line.start_ms + 2000
        parts.append(f"{_ms_to_vtt_time(line.start_ms)} --> {_ms_to_vtt_time(end_ms)}")
        parts.append(line.text)
        parts.append("")
    return '\n'.join(parts)


def lyrics_to_lab(lines: list[LyricLine]) -> str:
    """Convert lyrics to .lab format (text only, one per line)"""
    return '\n'.join(line.text for line in lines if line.text.strip())


# ══════════════════════════════════════════════════
# Format detection
# ══════════════════════════════════════════════════

EXT_MAP = {
    ".lrc": "lrc", ".srt": "srt", ".vtt": "vtt", ".krc": "krc",
}

def detect_format(filepath: str) -> Optional[str]:
    """Detect lyrics format from file extension"""
    suf = Path(filepath).suffix.lower()
    return EXT_MAP.get(suf)


# ══════════════════════════════════════════════════
# Convert (auto-detect → target)
# ══════════════════════════════════════════════════

PARSERS = {"lrc": parse_lrc, "srt": parse_srt, "vtt": parse_vtt}
GENERATORS = {"lrc": to_lrc, "srt": to_srt, "vtt": to_vtt, "lab": lyrics_to_lab}


def convert(source_text: str, source_fmt: str, target_fmt: str) -> str:
    """Convert lyrics text from source_fmt to target_fmt.

    source_fmt: "lrc" | "srt" | "vtt"
    target_fmt: "lrc" | "srt" | "vtt" | "lab"
    """
    parser = PARSERS.get(source_fmt)
    if not parser:
        raise ValueError(f"Unsupported source format: {source_fmt}")
    generator = GENERATORS.get(target_fmt)
    if not generator:
        raise ValueError(f"Unsupported target format: {target_fmt}")

    lines, meta = parser(source_text)
    if target_fmt == "lab":
        return generator(lines)
    return generator(lines, meta) if target_fmt == "lrc" else generator(lines)


# ══════════════════════════════════════════════════
# KRC decryption
# ══════════════════════════════════════════════════

KRC2LRC_EXE = Path(__file__).parent / "krc2lrc.exe"
KRC_KEY = b"@GawJ=@TPMR{D>o(CwX3iq5oPU2_cFRG"


def krc_to_text(krc_path: str) -> str:
    """Decrypt KRC file to LRC text."""
    p = Path(krc_path)

    # Strategy A: krc2lrc.exe
    if KRC2LRC_EXE.exists():
        try:
            # Capture as bytes, not text, to avoid encoding issues
            result = subprocess.run(
                [str(KRC2LRC_EXE), str(p.resolve())],
                capture_output=True, timeout=30,
                cwd=str(p.parent),
            )
            for enc in ['utf-8', 'gbk', 'gb2312', 'gb18030']:
                try:
                    out = result.stdout.decode(enc, errors='replace').strip()
                    if out and '[' in out:
                        return out
                except Exception:
                    pass
            # Check .lrc sidecar file in same directory
            lrc_out = p.with_suffix('.lrc')
            if lrc_out.exists():
                text = lrc_out.read_text(encoding='utf-8', errors='replace')
                if text.strip():
                    return text
        except Exception as e:
            print(f"  [KRC] krc2lrc.exe failed: {e}")

    # Strategy B: manual KRC decryption
    return _krc_decrypt(krc_path)


def _krc_decrypt(krc_path: str) -> str:
    """Manual KRC decryption: XOR + zlib decompress."""
    data = Path(krc_path).read_bytes()

    # Find magic bytes
    offset = 0
    if data[:4] == b"krc1":
        offset = 4   # "krc18" → 4 bytes magic
    elif data[:3] == b"krc":
        offset = 3
    else:
        # Search for magic
        idx = data.find(b"krc18")
        if idx >= 0:
            offset = idx + 4
        else:
            idx = data.find(b"krc")
            if idx >= 0:
                offset = idx + 3
            else:
                raise ValueError("Not a valid KRC file: no krc magic")

    # Skip 4 bytes after magic (unknown header)
    data_start = offset + 4
    if data_start >= len(data):
        raise ValueError("KRC data too short")

    # Generate XOR key
    key = bytearray(hashlib.md5(KRC_KEY).digest())

    # XOR decrypt
    encrypted = data[data_start:]
    decrypted = bytearray(b ^ key[i % len(key)] for i, b in enumerate(encrypted))

    # Try multiple decompression methods
    for wbits in [15 + 32, 15, -15, 31, 47]:
        try:
            return zlib.decompress(bytes(decrypted), wbits).decode('utf-8', errors='replace')
        except zlib.error:
            continue

    # If the decrypted data looks like plain text already (no compression)
    try:
        text = bytes(decrypted).decode('utf-8', errors='replace')
        if '[' in text or 'ti:' in text.lower():
            return text
    except Exception:
        pass

    raise ValueError("KRC decompression failed")


def parse_krc(krc_path: str) -> tuple[list[LyricLine], dict]:
    """Parse KRC file → (lines, metadata)"""
    text = krc_to_text(krc_path)
    return parse_lrc(text)
