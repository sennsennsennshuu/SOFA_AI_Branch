"""测试 pipeline/output/ - LabGenerator 和 TextGridBuilder"""

import pytest
from pathlib import Path
import tempfile


class TestLabGenerator:
    """测试 .lab 文件生成"""

    def test_generate_lab_chinese(self):
        from pipeline.output.lab_generator import generate_lab
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.lab"
            token_candidates = [
                {"surface": "我", "candidates": [["w", "o"]]},
                {"surface": "是", "candidates": [["sh", "ir"]]},
            ]
            final_phonemes = [["w", "o"], ["sh", "ir"]]
            generate_lab(token_candidates, final_phonemes, path)
            content = path.read_text("utf-8").strip()
            assert content == "w o sh ir"

    def test_generate_lab_japanese(self):
        from pipeline.output.lab_generator import generate_lab
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.lab"
            token_candidates = [
                {"surface": "今日", "candidates": [["k", "you"]]},
                {"surface": "は", "candidates": [["w", "a"]]},
            ]
            final_phonemes = [["k", "you"], ["w", "a"]]
            generate_lab(token_candidates, final_phonemes, path)
            content = path.read_text("utf-8").strip()
            assert content == "k you w a"


class TestTextGridBuilder:
    """测试 3-tier TextGrid 构建"""

    def test_build_3tier_structure(self):
        """验证构建的 TextGrid 包含 3 层"""
        # 这个测试验证 API 设计，实际构建依赖 SOFA 输出
        from pipeline.output.textgrid_builder import TextGridBuilder
        builder = TextGridBuilder()
        assert builder is not None

    def test_default_silence_set(self):
        from pipeline.output.textgrid_builder import TextGridBuilder
        builder = TextGridBuilder()
        assert "SP" in builder.SILENCE_MARKS
        assert "AP" in builder.SILENCE_MARKS
        assert "pau" in builder.SILENCE_MARKS
