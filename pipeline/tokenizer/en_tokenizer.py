"""英文空格分词器"""

import re


def tokenize(text: str) -> list[dict]:
    """
    英文按空格/标点分词
    返回: [{"surface": "word", "reading": ""}, ...]
    """
    # 按非字母数字+撇号字符分割
    words = re.findall(r"[a-zA-Z0-9'']+", text)
    tokens = []
    for w in words:
        w_clean = w.strip("'").lower()
        if w_clean:
            tokens.append({"surface": w_clean, "reading": ""})
    return tokens
