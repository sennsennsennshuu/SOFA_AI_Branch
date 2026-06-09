"""ASR Provider: FunASR 本地模型（zh/en/ja/zh-yue）"""

from pathlib import Path
from pipeline.asr.base import BaseASRProvider


class FunASRLocalProvider(BaseASRProvider):
    """
    本地 FunASR 模型 ASR

    语言-模型映射:
      zh  → paraformer-zh + fsmn-vad
      en  → paraformer-en + fsmn-vad
      ja  → iic/SenseVoiceSmall
      zh-yue → FunAudioLLM/Fun-ASR-MLT-Nano-2512 (本地路径)
    """

    @property
    def has_builtin_vad(self) -> bool:
        return True

    def load(self, language: str, config: dict) -> None:
        from funasr import AutoModel

        self.language = language
        self.config = config
        self.segments_dir = config.get("segments_dir", Path("."))

        if language == "zh":
            self.model = AutoModel(model="paraformer-zh", vad_model="fsmn-vad")
        elif language == "en":
            self.model = AutoModel(model="paraformer-en", vad_model="fsmn-vad")
        elif language == "ja":
            self.model = AutoModel(model="iic/SenseVoiceSmall")
        elif language == "zh-yue":
            model_path = config.get("model_path", "modules/asr/Fun-ASR-MLT-Nano-2512")
            self.model = AutoModel(model=model_path, trust_remote_code=True)
        else:
            raise ValueError(f"FunASR 不支持的语言: {language}")

    def transcribe(self, wav_path: Path) -> list[dict]:
        import re
        import soundfile as sf

        results = self.model.generate(input=str(wav_path))

        if self.language == "ja":
            # SenseVoice 返回结果格式不同
            segments = []
            for i, r in enumerate(results):
                text = r.get("text", "")
                segments.append({"text": text, "start_s": 0.0, "end_s": 0.0, "index": i})
            return segments

        segments = []
        audio_data, sr = sf.read(str(wav_path))

        # FunASR with fsmn-vad returns segments with timestamps
        for i, seg in enumerate(results):
            text = seg.get("text", "")
            timestamp = seg.get("timestamp", [[0, 0]])
            start_ms = timestamp[0][0] if timestamp else 0
            end_ms = timestamp[-1][1] if timestamp else len(audio_data) / sr * 1000

            start_s = start_ms / 1000.0
            end_s = end_ms / 1000.0

            # 保存切片音频 (flat naming)
            seg_dir = Path(self.segments_dir)
            seg_dir.mkdir(parents=True, exist_ok=True)
            seg_wav = seg_dir / f"{wav_path.stem}_seg_{i:04d}.wav"

            start_sample = int(start_s * sr)
            end_sample = int(end_s * sr)
            if end_sample > len(audio_data):
                end_sample = len(audio_data)
            sf.write(str(seg_wav), audio_data[start_sample:end_sample], sr)

            segments.append({
                "text": text,
                "start_s": start_s,
                "end_s": end_s,
                "seg_wav": str(seg_wav),
                "index": i,          # sequential index for flat naming
            })

        return segments

    def release(self) -> None:
        if hasattr(self, "model"):
            del self.model
