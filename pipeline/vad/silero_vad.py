"""Silero-VAD 音频切片器"""

from pathlib import Path


class VADSlicer:
    """
    使用 Silero-VAD 对音频进行语音活动检测和切片

    用于 ASR Provider 不内置 VAD 时的兜底方案，
    或用户手动选择"强制切片"模式。
    """

    def __init__(self):
        self.model = None
        self._utils = None

    def load(self) -> None:
        """加载 Silero-VAD 模型"""
        from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
        self.model = load_silero_vad()
        self._utils = {
            "read_audio": read_audio,
            "get_speech_timestamps": get_speech_timestamps,
        }

    def slice(
        self,
        wav_path: Path,
        output_dir: Path,
        min_speech_duration_s: float = 0.5,
        min_silence_duration_s: float = 0.3,
    ) -> list[dict]:
        """
        切片音频并保存到 output_dir

        Returns:
            [{"index": 0, "wav": Path, "start_s": 0.5, "end_s": 3.2}, ...]
        """
        if self.model is None:
            self.load()

        import torch
        torch.set_default_device('cpu')
        import torchaudio

        wav_obj, sr = torchaudio.load(str(wav_path))
        wav_mono = wav_obj.mean(dim=0)  # 转单声道

        timestamps = self._utils["get_speech_timestamps"](
            wav_mono, self.model, return_seconds=True,
        )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        segments = []
        for i, ts in enumerate(timestamps):
            start_sample = int(ts["start"] * sr)
            end_sample = int(ts["end"] * sr)
            chunk = wav_obj[:, start_sample:end_sample]
            seg_path = output_dir / f"seg_{i:04d}.wav"
            torchaudio.save(str(seg_path), chunk, sr)
            segments.append({
                "index": i,
                "wav": seg_path,
                "start_s": ts["start"],
                "end_s": ts["end"],
            })

        return segments

    def release(self) -> None:
        """释放模型资源"""
        self.model = None
        self._utils = None
