"""测试 pipeline/dictionary/loader.py - DictionaryLoader"""

import pytest
from pathlib import Path
import tempfile
import os


class TestDictionaryLoader:
    """测试从 dictionary/{lang}/ 文件夹加载字典和歧义文件"""

    @pytest.fixture
    def dict_base_dir(self):
        """创建临时字典目录结构"""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 中文
            (base / "zh").mkdir()
            (base / "zh" / "opencpop-extension.txt").write_text(
                "wo\tw o\nni\tn i\nta\tt a\n", encoding="utf-8"
            )
            (base / "zh" / "zh_ambiguity.txt").write_text(
                "长可以读chang也可以读zhang\n", encoding="utf-8"
            )
            (base / "zh" / "zh_usual_words.txt").write_text(
                "我们\n你们\n", encoding="utf-8"
            )
            # 日语
            (base / "ja").mkdir()
            (base / "ja" / "japanese-dictionary.txt").write_text(
                "今日\tk you\n晴れ\th a r e\nは\tw a\n", encoding="utf-8"
            )
            (base / "ja" / "ja_ambiguity.txt").write_text(
                "今日可以读k you也可以读kon nichi\n", encoding="utf-8"
            )
            # 英语
            (base / "en").mkdir()
            (base / "en" / "ARPAbetPlus.txt").write_text(
                "hello\tHH AH0 L OW1\nworld\tW ER1 L D\n", encoding="utf-8"
            )
            # 粤语
            (base / "zh-yue").mkdir()
            (base / "zh-yue" / "jyutping_dict.txt").write_text(
                "我\tn go5\n你\tn ei5\n", encoding="utf-8"
            )
            (base / "zh-yue" / "zh-yue_ambiguity.txt").write_text(
                "", encoding="utf-8"
            )
            yield base

    def test_load_zh_dictionary(self, dict_base_dir):
        """加载中文词典"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        d = loader.load_dictionary("zh")
        assert d == {"wo": ["w o"], "ni": ["n i"], "ta": ["t a"]}

    def test_load_ja_dictionary(self, dict_base_dir):
        """加载日语词典"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        d = loader.load_dictionary("ja")
        assert d == {
            "今日": ["k you"],
            "晴れ": ["h a r e"],
            "は": ["w a"],
        }

    def test_load_en_dictionary(self, dict_base_dir):
        """加载英语词典"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        d = loader.load_dictionary("en")
        assert d == {
            "hello": ["HH AH0 L OW1"],
            "world": ["W ER1 L D"],
        }

    def test_load_zh_yue_dictionary(self, dict_base_dir):
        """加载粤语词典"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        d = loader.load_dictionary("zh-yue")
        assert d == {"我": ["n go5"], "你": ["n ei5"]}

    def test_dictionary_strips_spaces(self, dict_base_dir):
        """词典值去除多余空格"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        d = loader.load_dictionary("ja")
        # 晴れ → "h a r e" 应该被解析为 ["h", "a", "r", "e"]
        assert d["晴れ"] == ["h a r e"]

    def test_load_ambiguity_zh(self, dict_base_dir):
        """加载中文歧义文件"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        text = loader.load_ambiguity("zh")
        assert "长可以读chang也可以读zhang" in text

    def test_load_ambiguity_missing_returns_empty(self, dict_base_dir):
        """歧义文件不存在时返回空字符串"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        text = loader.load_ambiguity("en")  # en目录有但无en_ambiguity.txt
        assert text == ""

    def test_load_usual_words(self, dict_base_dir):
        """加载常见词参考文件"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        text = loader.load_usual_words("zh")
        assert "我们" in text

    def test_load_usual_words_missing_returns_empty(self, dict_base_dir):
        """常见词文件不存在时返回空字符串"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        text = loader.load_usual_words("ja")
        assert text == ""

    def test_invalid_language_raises(self, dict_base_dir):
        """不存在的语言抛出异常"""
        from pipeline.dictionary.loader import DictionaryLoader
        loader = DictionaryLoader(dict_base_dir)
        with pytest.raises(ValueError):
            loader.load_dictionary("fr")
