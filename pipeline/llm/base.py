"""LLM Provider 抽象基类"""

from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    """LLM 消歧 Provider 抽象接口"""

    @abstractmethod
    def load(self, language: str, config: dict) -> None:
        """加载模型或配置 API"""

    @abstractmethod
    def disambiguate(
        self,
        lyrics: str,
        token_candidates: list[dict],
        ambiguity_text: str,
        usual_words_text: str,
        language: str,
    ) -> list[list[str]]:
        """
        LLM 消歧纠错

        Args:
            lyrics: 完整歌词文本
            token_candidates: [{"surface": str, "candidates": [[音节], ...]}, ...]
            ambiguity_text: 歧义参考文本
            usual_words_text: 常见词参考文本
            language: zh/ja/en/zh-yue

        Returns:
            list[list[str]]  每个词消歧后的音节列表
        """

    @abstractmethod
    def release(self) -> None:
        """释放资源"""
