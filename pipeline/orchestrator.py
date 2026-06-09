"""主编排器：组装 Provider 并串联 ASR → LLM → SOFA 流水线"""

import re
import sys
from pathlib import Path
from typing import Callable, Optional

from pipeline.config import PipelineConfig, ASRConfig, SOFAConfig
from pipeline.dictionary.loader import DictionaryLoader
from pipeline.sofa.aligner import SOFAAligner
from pipeline.output.lab_generator import generate_lab
from pipeline.output.textgrid_builder import TextGridBuilder


class PipelineOrchestrator:
    """
    主编排器。ASR 和 SOFA 是两个独立触发的方法。

    用法:
        orch = PipelineOrchestrator(config)
        orch.run_asr(progress_callback=...)
        orch.run_sofa(progress_callback=...)
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.dict_loader = DictionaryLoader(Path("dictionary"))
        self.sofa_aligner = SOFAAligner()
        self.tg_builder = TextGridBuilder()

        self._asr_provider = None
        self._llm_provider = None
        self._asr_results: dict = {}  # {wav_stem: [segments]}

    # ─── ASR 入口 ────────────────────────────────

    def run_asr(self, progress_callback: Optional[Callable] = None) -> dict:
        """
        执行 ASR 流水线

        返回: {wav_stem: [{"text": str, "start_s": float, "end_s": float, ...}, ...]}
        """
        asr_cfg = self.config.asr
        input_dir = self.config.input_dir

        # 1. 初始化 ASR Provider
        print(f"[ASR] 模式={asr_cfg.mode} 语言={asr_cfg.language}")
        segments_dir = self.config.output_dir / "segments"
        segments_dir.mkdir(parents=True, exist_ok=True)
        self._init_asr_provider(asr_cfg, segments_dir)

        # 2. 扫描 wav 文件
        wav_files = list(
            p for p in input_dir.glob("**/*")
            if p.suffix.lower() in (".wav", ".flac", ".mp3")
        )
        if not wav_files:
            raise FileNotFoundError(f"输入目录无音频文件: {input_dir}")

        total = len(wav_files)
        print(f"[ASR] 共 {total} 个音频文件")

        # 3. 逐文件处理
        for idx, wav_path in enumerate(wav_files):
            stem = wav_path.stem
            print(f"[ASR] ({idx+1}/{total}) {stem}")

            # ASR 识别
            segments = self._asr_provider.transcribe(wav_path)
            seg_count = len(segments)
            print(f"  ASR → {seg_count} 个片段")

            # 保存切片 wav 到 segments/ (本地模式已由 provider 处理；云端模式在此补齐)
            self._ensure_segment_wavs(wav_path, segments, segments_dir)

            # 4-6. 逐片段：分词 → 字典查词 → LLM 消歧 → 生成 .lab
            for si, seg in enumerate(segments):
                seg_idx = seg.get("index", 0)
                text = seg.get("text", "")
                if not text:
                    continue

                # Flat filename: {stem}_seg_{index:04d}
                flat_name = f"{stem}_seg_{seg_idx:04d}"

                # Omni 端到端：跳过字典+LLM，直接使用直出 phoneme
                if self.config.asr.mode == "omni":
                    direct_ph = seg.get("_direct_phonemes", [["?"]])
                    lab_path = segments_dir / f"{flat_name}.lab"
                    # SOFA expects single-line space-separated phonemes
                    all_ph = [p for ph_list in direct_ph for p in ph_list]
                    lab_path.write_text(" ".join(all_ph) if all_ph else text, encoding="utf-8")
                    seg["_phonemes"] = direct_ph
                    seg["_tokens"] = [{"surface": text, "reading": "", "candidates": direct_ph}]
                    print(f"  seg {si+1}/{seg_count}: \"{text[:20]}\" → omni直出")
                    continue

                # 分词
                tokens = self._tokenize(text, asr_cfg.language)

                # 字典查词 → 候选
                dictionary = self.dict_loader.load_dictionary(asr_cfg.language)
                token_candidates = []
                for tok in tokens:
                    surface = tok["surface"]
                    reading = tok.get("reading", "")
                    reading_nt = re.sub(r'\d+', '', reading)  # strip tones for dict lookup
                    cands_raw = dictionary.get(surface) or dictionary.get(reading_nt) or dictionary.get(reading)
                    if cands_raw:
                        # Dict stores "y e"; split into ['y','e'] for SOFA vocab
                        cands = [r.split() for r in cands_raw]
                    else:
                        # 字典无此词 → 用 tokenizer 注音作为单候选 (去声调)
                        if reading_nt:
                            cands = [reading_nt.split()]
                        elif surface:
                            cands = [[surface]]
                        else:
                            cands = [["?"]]
                    token_candidates.append({**tok, "candidates": cands})

                # LLM 消歧
                n_tokens = len(token_candidates)
                n_ambig = sum(1 for t in token_candidates if len(t["candidates"]) > 1)
                print(f"  seg {si+1}/{seg_count}: \"{text[:20]}\" → {n_tokens}词 ({n_ambig}歧义) LLM消歧...", end=" ")
                final_phonemes = self._disambiguate(text, token_candidates, asr_cfg.language)
                print(f"OK")

                # 生成 .lab (flat)
                lab_path = segments_dir / f"{flat_name}.lab"
                generate_lab(token_candidates, final_phonemes, lab_path)

                # 保存消歧结果供 SOFA 阶段使用
                seg["_tokens"] = token_candidates
                seg["_phonemes"] = final_phonemes

            self._asr_results[stem] = segments

            if progress_callback:
                progress_callback(idx + 1, len(wav_files), f"ASR: {stem}")

        # 释放 ASR 模型
        self._asr_provider.release()

        print(f"[ASR] 完成 √ {total} 个文件")
        return self._asr_results

    # ─── SOFA 入口 ───────────────────────────────

    def run_sofa(self, progress_callback: Optional[Callable] = None) -> dict:
        """
        执行 SOFA 强制对齐

        前提: run_asr() 已完成
        """
        sofa_cfg = self.config.sofa
        segments_dir = self.config.output_dir / "segments"
        # SOFA writes to segments/TextGrid/ directly — use that as output
        sofa_tg_dir = segments_dir / "TextGrid"

        total_stems = len(self._asr_results)
        print(f"[SOFA] 对齐 {total_stems} 个 stem, device={sofa_cfg.device}")

        # Run SOFA once on the full flat segments folder
        try:
            self.sofa_aligner.align(
                segments_dir, sofa_cfg.ckpt_path, sofa_cfg.dictionary_path,
                sofa_cfg.device, ",".join(sofa_cfg.out_formats),
            )
        except Exception as e:
            if "SOFA" in str(e):
                raise
            print(f"  [SOFA 警告] {e}")
            return {"textgrid_dir": sofa_tg_dir, "lab_dir": segments_dir}

        for idx, (stem, segments) in enumerate(self._asr_results.items()):
            print(f"[SOFA] ({idx+1}/{total_stems}) {stem}")

            # 构建 3-tier TextGrid
            for seg in segments:
                seg_idx = seg.get("index", 0)
                flat_name = f"{stem}_seg_{seg_idx:04d}"

                sofa_tg = sofa_tg_dir / f"{flat_name}.TextGrid"
                if not sofa_tg.exists():
                    sofa_tg = segments_dir / f"{flat_name}.TextGrid"
                if not sofa_tg.exists():
                    continue

                # 复制原歌词 tokens 到此
                lyrics_tokens = [
                    {"surface": t["surface"]}
                    for t in seg.get("_tokens", [])
                ]
                word_phoneme_map = [
                    {
                        "surface": t["surface"],
                        "lyrics": t["surface"],
                        "phonemes": ph,
                    }
                    for t, ph in zip(
                        seg.get("_tokens", []),
                        seg.get("_phonemes", [[]]),
                    )
                ]

                out_tg = sofa_tg_dir / f"{flat_name}.TextGrid"
                try:
                    self.tg_builder.build(sofa_tg, lyrics_tokens, word_phoneme_map, out_tg)
                except Exception as e:
                    print(f"  [TextGrid 警告] {flat_name}: {e}")

            if progress_callback:
                progress_callback(idx + 1, total_stems, f"SOFA: {stem}")

        print(f"[SOFA] 完成 √")
        return {"textgrid_dir": sofa_tg_dir, "lab_dir": segments_dir}

    # ─── 内部方法 ────────────────────────────────

    def _init_asr_provider(self, cfg: ASRConfig, segments_dir: Path):
        if cfg.mode == "local":
            from pipeline.asr.funasr_local import FunASRLocalProvider
            self._asr_provider = FunASRLocalProvider()
            self._asr_provider.load(cfg.language, {"segments_dir": str(segments_dir)})
        elif cfg.mode == "cloud":
            print(f"  [ASR] 云端 fun-asr")
            from pipeline.asr.aliyun_api import AliyunASRProvider
            self._asr_provider = AliyunASRProvider()
            self._asr_provider.load(cfg.language, {
                "api_key": cfg.api_key,
                "model": cfg.api_model or "fun-asr",
            })
        elif cfg.mode == "omni":
            print(f"  [ASR] 一步到胃 qwen3.5-omni-plus")
            from pipeline.asr.omni_end2end import OmniEnd2EndProvider
            self._asr_provider = OmniEnd2EndProvider()
            self._asr_provider.load(cfg.language, {
                "api_key": cfg.api_key,
                "model": cfg.api_model or "qwen3.5-omni-plus",
            })
        else:
            raise ValueError(f"未知 ASR 模式: {cfg.mode}")

        self._init_llm_provider(cfg)

    def _init_llm_provider(self, cfg: ASRConfig):
        llm_cfg = self.config.llm
        if not llm_cfg.enabled:
            print(f"  [LLM] 已禁用，使用字典回退")
            from pipeline.llm.dictionary_fallback import DictionaryFallbackProvider
            self._llm_provider = DictionaryFallbackProvider()
            self._llm_provider.load(cfg.language, {})
            return

        # 日语 → 本地 Qwen3-Swallow（不需要 API Key）
        if cfg.language == "ja":
            print(f"  [LLM] 日语 → Qwen3-Swallow (本地 {llm_cfg.device.upper()})")
            from pipeline.llm.qwen_swallow import QwenSwallowProvider
            self._llm_provider = QwenSwallowProvider()
            self._llm_provider.load(cfg.language, {
                "device": llm_cfg.device,
                "model_path": "modules/llm/qwen3-swallow",
            })
            return

        # 非日语 → 云端 qwen3.5-omni-plus（需要 API Key）
        api_key = llm_cfg.api_key or cfg.api_key
        if not api_key:
            print(f"  [LLM] 无 API Key，使用字典回退")
            from pipeline.llm.dictionary_fallback import DictionaryFallbackProvider
            self._llm_provider = DictionaryFallbackProvider()
            self._llm_provider.load(cfg.language, {})
            return

        print(f"  [LLM] 非日语 → qwen3.5-omni-plus (云端)")
        from pipeline.llm.aliyun_api import AliyunLLMProvider
        self._llm_provider = AliyunLLMProvider()
        self._llm_provider.load(cfg.language, {
            "api_key": api_key,
            "model": "qwen3.5-omni-plus",
        })

    def _ensure_segment_wavs(self, wav_path: Path, segments: list[dict], segments_dir: Path):
        """Ensure each ASR segment has a .wav file in segments_dir.

        Local FunASR provider already writes wavs; cloud providers return
        timestamps only, so we slice from the original file here.
        If a segment has no timestamps, copy the full wav.
        """
        import shutil

        for seg in segments:
            seg_idx = seg.get("index", 0)
            flat_name = f"{wav_path.stem}_seg_{seg_idx:04d}"
            seg_wav = segments_dir / f"{flat_name}.wav"

            if seg_wav.exists():
                seg["seg_wav"] = str(seg_wav)
                continue

            start_s = seg.get("start_s", 0)
            end_s = seg.get("end_s", 0)

            if end_s > start_s:
                self._slice_wav(wav_path, seg_wav, start_s, end_s)
            else:
                # No timestamp → copy full wav
                shutil.copy2(str(wav_path), str(seg_wav))

            seg["seg_wav"] = str(seg_wav)
            print(f"    → {flat_name}.wav ({end_s - start_s:.1f}s)" if end_s > start_s else f"    → {flat_name}.wav (copy)")

    def _slice_wav(self, src: Path, dst: Path, start_s: float, end_s: float):
        """Slice a wav segment using soundfile and write to dst."""
        import soundfile as sf
        audio, sr = sf.read(str(src))
        start_sample = int(start_s * sr)
        end_sample = int(end_s * sr)
        if end_sample > len(audio):
            end_sample = len(audio)
        sf.write(str(dst), audio[start_sample:end_sample], sr)

    def _tokenize(self, text: str, language: str) -> list[dict]:
        if language == "zh":
            from pipeline.tokenizer.cn_tokenizer import tokenize
        elif language == "ja":
            from pipeline.tokenizer.ja_tokenizer import tokenize
        elif language == "en":
            from pipeline.tokenizer.en_tokenizer import tokenize
        elif language == "zh-yue":
            from pipeline.tokenizer.zh_yue_tokenizer import tokenize
        else:
            raise ValueError(f"不支持的语言: {language}")
        return tokenize(text)

    def _disambiguate(self, text: str, token_candidates: list[dict], language: str) -> list[list[str]]:
        ambiguity = self.dict_loader.load_ambiguity(language)
        usual_words = self.dict_loader.load_usual_words(language)
        return self._llm_provider.disambiguate(
            text, token_candidates, ambiguity, usual_words, language,
        )
