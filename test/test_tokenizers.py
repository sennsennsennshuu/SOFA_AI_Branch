"""测试 pipeline/tokenizer/ - 中/日/英/粤 分词器"""

import pytest


class TestCnTokenizer:
    """中文逐字分词"""

    def test_simple_chinese(self):
        from pipeline.tokenizer.cn_tokenizer import tokenize as cn_tokenize
        tokens = cn_tokenize("你好世界")
        assert tokens == [
            {"surface": "你", "reading": ""},
            {"surface": "好", "reading": ""},
            {"surface": "世", "reading": ""},
            {"surface": "界", "reading": ""},
        ]

    def test_chinese_with_spaces(self):
        from pipeline.tokenizer.cn_tokenizer import tokenize as cn_tokenize
        tokens = cn_tokenize("我 爱 你")
        assert len(tokens) == 3
        assert tokens[0]["surface"] == "我"

    def test_chinese_with_punctuation(self):
        from pipeline.tokenizer.cn_tokenizer import tokenize as cn_tokenize
        tokens = cn_tokenize("今天，天气真好！")
        surfaces = [t["surface"] for t in tokens]
        assert "今" in surfaces
        assert "，" not in surfaces  # 标点被过滤
        assert "！" not in surfaces

    def test_chinese_mixed_english_keeps_chinese_only(self):
        from pipeline.tokenizer.cn_tokenizer import tokenize as cn_tokenize
        tokens = cn_tokenize("你好world世界")
        surfaces = [t["surface"] for t in tokens]
        assert surfaces == ["你", "好", "世", "界"]


class TestEnTokenizer:
    """英文空格分词"""

    def test_simple_english(self):
        from pipeline.tokenizer.en_tokenizer import tokenize as en_tokenize
        tokens = en_tokenize("hello world")
        assert tokens == [
            {"surface": "hello", "reading": ""},
            {"surface": "world", "reading": ""},
        ]

    def test_english_with_apostrophe(self):
        from pipeline.tokenizer.en_tokenizer import tokenize as en_tokenize
        tokens = en_tokenize("don't stop believin'")
        surfaces = [t["surface"] for t in tokens]
        assert "don't" in surfaces or "dont" in surfaces

    def test_english_with_punctuation(self):
        from pipeline.tokenizer.en_tokenizer import tokenize as en_tokenize
        tokens = en_tokenize("Hello, world!")
        surfaces = [t["surface"] for t in tokens]
        assert "hello" in surfaces or "Hello" in surfaces
        assert "," not in " ".join(surfaces)


class TestJaTokenizer:
    """日语 MeCab 分词"""

    def test_simple_japanese(self):
        from pipeline.tokenizer.ja_tokenizer import tokenize as ja_tokenize
        tokens = ja_tokenize("今日は晴れです")
        surfaces = [t["surface"] for t in tokens]
        # MeCab 可能将"今日"作为一个词或拆分为"今""日"，取决于词典
        all_text = "".join(surfaces)
        assert "今日" in all_text or ("今" in surfaces and "日" in surfaces)
        assert "晴" in all_text

    def test_japanese_returns_reading(self):
        from pipeline.tokenizer.ja_tokenizer import tokenize as ja_tokenize
        tokens = ja_tokenize("東京")
        # 至少有一个词有 reading
        assert any(t.get("reading") for t in tokens)


class TestZhYueTokenizer:
    """粤语逐字分词（与中文相同策略）"""

    def test_cantonese_character_split(self):
        from pipeline.tokenizer.zh_yue_tokenizer import tokenize as zh_yue_tokenize
        tokens = zh_yue_tokenize("我哋今日去行街")
        surfaces = [t["surface"] for t in tokens]
        assert "我" in surfaces
        assert "哋" in surfaces
        assert "今" in surfaces
        assert "日" in surfaces

    def test_cantonese_excludes_ascii(self):
        from pipeline.tokenizer.zh_yue_tokenizer import tokenize as zh_yue_tokenize
        tokens = zh_yue_tokenize("hello你好")
        surfaces = [t["surface"] for t in tokens]
        assert "hello" not in surfaces
        assert "你" in surfaces
        assert "好" in surfaces
