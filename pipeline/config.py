"""流水线配置数据类"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ASRConfig:
    """ASR 配置"""
    mode: str = "local"          # "local" | "cloud"
    language: str = "zh"         # "zh" | "ja" | "en" | "zh-yue"
    vad_enabled: bool = True
    # 云端模式
    api_key: Optional[str] = None
    api_model: Optional[str] = None
    # 本地模式：自动根据 language 选择模型


@dataclass
class LLMConfig:
    """LLM 消歧配置"""
    enabled: bool = False
    device: str = "cpu"          # "cpu" | "cuda"
    # 云端模式的 API Key（复用 ASR 的或单独提供）
    api_key: Optional[str] = None
    api_model: Optional[str] = None


@dataclass
class SOFAConfig:
    """SOFA 配置"""
    ckpt_path: Optional[Path] = None
    dictionary_path: Optional[Path] = None
    device: str = "cpu"          # "cpu" | "cuda"
    out_formats: list[str] = field(default_factory=lambda: ["TextGrid"])


@dataclass
class PipelineConfig:
    """完整流水线配置"""
    input_dir: Path
    output_dir: Path           # opt/{name}/
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    sofa: SOFAConfig = field(default_factory=SOFAConfig)
