"""LLM Provider: 字典回退（不做消歧，直接返回第一候选）"""

from pipeline.llm.base import BaseLLMProvider


class DictionaryFallbackProvider(BaseLLMProvider):
    """字典第一候选回退 —— LLM 消歧关闭时使用"""

    def load(self, language: str, config: dict) -> None:
        self.language = language

    def disambiguate(
        self,
        lyrics: str,
        token_candidates: list[dict],
        ambiguity_text: str,
        usual_words_text: str,
        language: str,
    ) -> list[list[str]]:
        return [tc["candidates"][0] for tc in token_candidates]

    def release(self) -> None:
        pass
