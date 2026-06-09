"""LLM Provider: 阿里云 DashScope API (zh/ja/en/zh-yue)"""

from pipeline.llm.base import BaseLLMProvider


class AliyunLLMProvider(BaseLLMProvider):
    """
    阿里云 DashScope Chat Completions API 消歧

    用于中文/英文/粤语的 LLM 消歧（日语也可用此云端方案）
    """

    def load(self, language: str, config: dict) -> None:
        self.language = language
        self.api_key = config.get("api_key", "")
        self.api_base = config.get("api_base", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.api_model = config.get("model", "qwen3.5-omni-plus")

    def disambiguate(
        self,
        lyrics: str,
        token_candidates: list[dict],
        ambiguity_text: str,
        usual_words_text: str,
        language: str,
    ) -> list[list[str]]:
        import json
        import urllib.request

        from pipeline.prompts import PROMPTS

        cand_parts = []
        for tc in token_candidates:
            surface = tc["surface"]
            cands = tc["candidates"]
            if len(cands) == 1:
                cand_parts.append(f"{surface}[{' '.join(cands[0])}]")
            else:
                opts = " / ".join(" ".join(c) for c in cands)
                cand_parts.append(f"{surface}[{opts}]")

        prompt_template = PROMPTS.get(language, PROMPTS["zh"])
        prompt = prompt_template.format(
            ambiguity_text=ambiguity_text,
            usual_words_text=usual_words_text,
            lyrics=lyrics,
            candidates=" ".join(cand_parts),
        )

        payload = json.dumps({
            "model": self.api_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,
            "temperature": 0.2,
            "stream": False,
        }).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        response = data["choices"][0]["message"]["content"].strip()
        return self._parse_response(response, token_candidates)

    def _parse_response(self, response: str, token_candidates: list[dict]) -> list[list[str]]:
        result = []
        for part in response.split(","):
            syllables = [s.strip() for s in part.strip().split() if s.strip()]
            result.append(syllables if syllables else ["?"])
        while len(result) < len(token_candidates):
            idx = len(result)
            result.append(token_candidates[idx]["candidates"][0])
        return result[:len(token_candidates)]

    def release(self) -> None:
        pass
