"""ASR Provider: Qwen3.5-Omni 端到端 → phoneme lab"""
from pathlib import Path
import json, base64, time, urllib.request
from pipeline.asr.base import BaseASRProvider

OMNI_LANG = {"zh": "Chinese", "ja": "Japanese", "en": "English", "zh-yue": "Cantonese"}


def _strip_tones(phoneme_str: str) -> list[str]:
    """Strip all digit tone markers, split into phoneme list."""
    import re
    parts = phoneme_str.strip().split()
    result = []
    for p in parts:
        p = re.sub(r'\d+', '', p)  # remove tone digits (1-9)
        if p:
            result.append(p)
    return result


class OmniEnd2EndProvider(BaseASRProvider):
    """端到端 qwen3.5-omni-plus: 音频 → 音素 lab, 无中间步骤"""

    @property
    def has_builtin_vad(self) -> bool:
        return True

    def load(self, language: str, config: dict) -> None:
        self.language = language
        self.api_key = config.get("api_key", "")
        self.model = config.get("model", "qwen3.5-omni-plus")

    def transcribe(self, wav_path: Path) -> list[dict]:
        import soundfile as sf
        import numpy as np

        # Read audio → 16kHz mono
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            from scipy.signal import resample
            audio = resample(audio, int(len(audio) * 16000 / sr))

        audio_b64 = base64.b64encode(
            (audio * 32767).astype(np.int16).tobytes()
        ).decode("ascii")

        lang_hint = OMNI_LANG.get(self.language, "Chinese")

        prompt = (
            f"You are a singing voice phonetic transcriber. "
            f"Given an audio clip of {lang_hint} singing, output ONLY the phoneme sequence. "
            f"Do NOT include the surface text (lyrics), tone numbers, or any explanation. "
            f"Output format: one line per vocal sound, each line contains only phonemes separated by spaces. "
            f"Use ARPAbetPlus for English (no stress numbers), "
            f"romaji phonemes for Japanese, "
            f"toneless pinyin initials+finals for Mandarin (e.g. 'zh ong' not 'zhong1'), "
            f"toneless Jyutping for Cantonese.\n"
            f"Example output:\n"
            f"n i\n"
            f"h ao\n"
            f"Do NOT output anything else."
        )

        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": f"data:audio/wav;base64,{audio_b64}", "format": "wav"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "modalities": ["text"],
            "max_tokens": 2048,
            "temperature": 0.2,
        }

        # Retry with backoff on 429
        for attempt in range(4):
            req = urllib.request.Request(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 3:
                    delay = 2.0 * (2 ** attempt)
                    print(f"  [Omni] HTTP 429，{delay:.0f}s 后重试 ({attempt+1}/3)...")
                    time.sleep(delay)
                    continue
                raise

        # Parse response
        response_text = ""
        if "choices" in data:
            choice = data["choices"][0]
            msg = choice.get("message", {})
            if "content" in msg:
                response_text = msg["content"]
            elif "audio" in msg:
                response_text = str(msg["audio"])
        elif "output" in data:  # fallback to legacy format
            response_text = data["output"].get("text", "")
        response_text = str(response_text).strip()

        segments = []
        for line in response_text.split("\n"):
            line = line.strip()
            if not line:
                continue
            # New format: pure phoneme sequence per line (no tab, no surface text)
            if "\t" in line:
                surface, phonemes = line.split("\t", 1)
                raw_phonemes = phonemes.strip()
            else:
                surface = line
                raw_phonemes = line

            # Strip tone digits for pinyin/jyutping
            cleaned = _strip_tones(raw_phonemes)
            segments.append({
                "text": surface.strip(),
                "start_s": 0.0,
                "end_s": 0.0,
                "_direct_phonemes": [cleaned],
            })

        if not segments:
            segments = [{"text": response_text, "start_s": 0.0, "end_s": 0.0,
                         "_direct_phonemes": [["?"]]}]

        return segments

    def release(self) -> None:
        pass
