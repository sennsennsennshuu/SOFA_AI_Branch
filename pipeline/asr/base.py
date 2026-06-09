"""ASR Provider 抽象基类"""

from abc import ABC, abstractmethod
from pathlib import Path


class BaseASRProvider(ABC):
    """ASR Provider 抽象接口"""

    @abstractmethod
    def load(self, language: str, config: dict) -> None:
        """加载模型或配置 API"""

    @abstractmethod
    def transcribe(self, wav_path: Path) -> list[dict]:
        """
        语音识别
        返回: [{"text": str, "start_s": float, "end_s": float}, ...]
        """

    @property
    @abstractmethod
    def has_builtin_vad(self) -> bool:
        """是否自带 VAD 切片"""

    def release(self) -> None:
        """释放资源（可选覆盖）"""
        pass
