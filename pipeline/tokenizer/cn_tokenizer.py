"""中文逐字分词器 (含 pinyin 注音)"""

import re
from functools import lru_cache


@lru_cache(maxsize=1)
def _get_pinyin_fn():
    """Lazy-load pypinyin; return a function char→reading."""
    try:
        from pypinyin import pinyin, Style
        def _fn(ch):
            res = pinyin(ch, style=Style.TONE3, errors='ignore')
            return res[0][0] if res else ""
        return _fn
    except ImportError:
        return lambda ch: ""


def tokenize(text: str) -> list[dict]:
    """
    中文逐字分词（只保留汉字字符）
    返回: [{"surface": "字", "reading": "zi3"}, ...]
    """
    pinyin_fn = _get_pinyin_fn()
    tokens = []
    for ch in text:
        if '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf':
            tokens.append({"surface": ch, "reading": pinyin_fn(ch)})
    return tokens
