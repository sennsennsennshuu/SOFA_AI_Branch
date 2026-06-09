"""LLM Provider: Qwen3-Swallow 本地推理 (ja)"""

from pipeline.llm.base import BaseLLMProvider
from pathlib import Path


class QwenSwallowProvider(BaseLLMProvider):
    """
    本地 Qwen3-Swallow LLM (日语消歧专用)

    GPU 模式: gptqmodel.GPTQModel (需要 CUDA torch)
    CPU 模式: llama_cpp.Llama (GGUF 文件)
    """

    def load(self, language: str, config: dict) -> None:
        self.language = language
        self.device = config.get("device", "cpu")
        self.model_path = Path(config.get("model_path", "modules/llm/qwen3-swallow"))

        if not self.model_path.exists():
            raise FileNotFoundError(f"Qwen3-Swallow 模型目录不存在: {self.model_path}")

        import torch

        if self.device == "cuda" and torch.cuda.is_available():
            try:
                self._load_gpu()
                print(f"[Qwen3-Swallow] GPU 模式加载成功 ({torch.cuda.get_device_name(0)})")
                return
            except Exception as e:
                print(f"[Qwen3-Swallow] GPU 加载失败 ({e})，回退 CPU")
                self.device = "cpu"

        self.device = "cpu"
        self._load_cpu()
        print(f"[Qwen3-Swallow] CPU 模式加载成功")

    def _load_gpu(self):
        try:
            from gptqmodel import GPTQModel
            from transformers import AutoTokenizer
        except ImportError as e:
            raise RuntimeError(
                f"GPU 模式需要 gptqmodel + transformers ({e})。\n"
                "请确保已从 conda env qwen3_swallow 复制依赖。"
            )

        self.model = GPTQModel.load(
            str(self.model_path),
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))

    def _load_cpu(self):
        try:
            from llama_cpp import Llama
            import psutil
        except ImportError as e:
            print(f"[Qwen3-Swallow] llama-cpp-python 未安装 ({e})，CPU 模式不可用")
            raise RuntimeError(
                "CPU 模式下需要 llama-cpp-python。\n"
                "请尝试: pip install llama-cpp-python\n"
                "或在 Web 界面选择 GPU 模式。"
            )

        gguf_path = list(self.model_path.glob("*.gguf"))
        if not gguf_path:
            raise FileNotFoundError(f"找不到 GGUF 文件: {self.model_path}")

        n_threads = psutil.cpu_count(logical=False) or 4
        self.llm = Llama(
            model_path=str(gguf_path[0]),
            n_ctx=4096,
            n_threads=n_threads,
            n_batch=512,
            verbose=False,
        )

    def disambiguate(
        self,
        lyrics: str,
        token_candidates: list[dict],
        ambiguity_text: str,
        usual_words_text: str,
        language: str,
    ) -> list[list[str]]:
        from pipeline.prompts import PROMPTS
        import torch

        # 构建候选字符串
        cand_parts = []
        for tc in token_candidates:
            surface = tc["surface"]
            cands = tc["candidates"]
            if len(cands) == 1:
                cand_parts.append(f"{surface}[{' '.join(cands[0])}]")
            else:
                opts = " / ".join(" ".join(c) for c in cands)
                cand_parts.append(f"{surface}[{opts}]")

        prompt = PROMPTS["ja"].format(
            ambiguity_text=ambiguity_text,
            usual_words_text=usual_words_text,
            lyrics=lyrics,
            candidates=" ".join(cand_parts),
        )

        if self.device == "cuda":
            msgs = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.model.device)
            with torch.no_grad():
                out = self.model.model.generate(**inputs, max_new_tokens=512, temperature=0.2, do_sample=True)
            response = self.tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
        else:
            chat_prompt = (
                "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
            )
            output = self.llm(chat_prompt, max_tokens=512, temperature=0.2)
            response = output["choices"][0]["text"].strip()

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
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "llm"):
            del self.llm
